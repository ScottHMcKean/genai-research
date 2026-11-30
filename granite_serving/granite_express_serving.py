# Databricks notebook source
# MAGIC %md
# MAGIC # IBM Granite 4.2 (3B / 8B / 30B) on A100 with custom LLM serving + express deployment
# MAGIC
# MAGIC This notebook takes the three dense **IBM Granite 4.2** models from Hugging Face to production
# MAGIC endpoints, documents them, and load-tests them:
# MAGIC
# MAGIC | Section | What it does |
# MAGIC |---|---|
# MAGIC | **A. Deploy** | Download each model, smoke-test the vLLM command in the notebook, log it with that command as its entrypoint, register it to Unity Catalog with **express deployment** (`env_pack`), and serve it on **1x A100 80 GB** (`GPU_LARGE`). |
# MAGIC | **B. Model card** | Write a `MODEL_CARD.md` **inside the versioned model artifact**, mirror it to the Unity Catalog model / version **descriptions**, and add structured **tags**. |
# MAGIC | **C. Load test** | Async, streaming load test (TTFT, inter-token latency, end-to-end latency, tokens/s) over a concurrency sweep, saved to Delta and linked back to each model version. |
# MAGIC
# MAGIC | Model | Hugging Face | Params | Layers / KV heads | bf16 weights |
# MAGIC |---|---|---|---|---|
# MAGIC | Granite 4.2 3B | [`ibm-granite/granite-4.2-3b`](https://huggingface.co/ibm-granite/granite-4.2-3b) | 3B (3.7B on the Hub) | 40 / 8 | ~7 GB |
# MAGIC | Granite 4.2 8B | [`ibm-granite/granite-4.2-8b`](https://huggingface.co/ibm-granite/granite-4.2-8b) | 8B (9B on the Hub) | 40 / 8 | ~18 GB |
# MAGIC | Granite 4.2 30B | [`ibm-granite/granite-4.2-30b`](https://huggingface.co/ibm-granite/granite-4.2-30b) | 30B | 64 / 8 | ~58 GB |
# MAGIC
# MAGIC All three are dense decoder-only transformers (`GraniteForCausalLM`), Apache 2.0, with a 128K native context.
# MAGIC
# MAGIC ### Requirements
# MAGIC - **Azure Databricks** in a region with serverless GPU. A100 (`GPU_LARGE`) is the Azure GPU for
# MAGIC   [custom LLM serving](https://learn.microsoft.com/en-us/azure/databricks/machine-learning/model-serving/serve-custom-llms#choose-a-gpu).
# MAGIC   On AWS, set `WORKLOAD_TYPE` to `GPU_XLARGE` (H100) instead.
# MAGIC - The **Custom LLM Serving for Databricks Model Serving** preview is enabled (workspace **Previews** page).
# MAGIC - Run this notebook on **AI Runtime** (serverless GPU) with the **AI v6** environment (vLLM 0.24, MLflow 3.13,
# MAGIC   databricks-sdk 0.122). Models must be logged from AI Runtime; a CPU-logged model fails to start on a GPU endpoint.
# MAGIC - An **H100** notebook can smoke-test all three models locally. An **A10** (24 GB) notebook can only test the 3B,
# MAGIC   so the notebook skips the local test for models that don't fit (it still logs and deploys them).
# MAGIC - `CREATE MODEL` on the target Unity Catalog schema.
# MAGIC
# MAGIC > **Cost:** each endpoint holds a dedicated A100 while it runs. Custom LLM endpoints don't autoscale, and this
# MAGIC > notebook turns scale-to-zero off. Run the **Clean up** cell when you're done.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Configuration

# COMMAND ----------

dbutils.widgets.text("catalog", "main", "UC catalog")
dbutils.widgets.text("schema", "granite", "UC schema")
dbutils.widgets.multiselect("models", "3b", ["3b", "8b", "30b"], "Models to deploy")
dbutils.widgets.dropdown("run_deploy", "true", ["true", "false"], "A+B: deploy + model card")
dbutils.widgets.dropdown("run_load_test", "true", ["true", "false"], "C: load test")
dbutils.widgets.text("endpoint_prefix", "granite-4-2", "Endpoint name prefix")

CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
SELECTED = [m for m in dbutils.widgets.get("models").split(",") if m]
RUN_DEPLOY = dbutils.widgets.get("run_deploy") == "true"
RUN_LOAD_TEST = dbutils.widgets.get("run_load_test") == "true"
ENDPOINT_PREFIX = dbutils.widgets.get("endpoint_prefix")
print(CATALOG, SCHEMA, SELECTED, RUN_DEPLOY, RUN_LOAD_TEST)

# COMMAND ----------

from dataclasses import dataclass, field

from databricks.sdk.service.serving import ServingModelWorkloadType

# 1x A100 80 GB on Azure. On AWS use ServingModelWorkloadType.GPU_XLARGE (1x H100).
WORKLOAD_TYPE = ServingModelWorkloadType.GPU_LARGE
GPU_LABEL = "1x A100 80GB"
WORKLOAD_SIZE = "Small"          # Number of replicas. Custom LLM endpoints don't autoscale; size for peak.
SCALE_TO_ZERO = False            # Recommended off for production; a cold start reloads the weights.

LOCAL_PORT = 3080                # AI Runtime notebooks allow ports 3000-3999 for local servers.
SERVING_PORT = 8080              # The endpoint runs the entrypoint on 8080.


@dataclass
class GraniteSpec:
    key: str
    repo_id: str
    params_b: float
    n_layers: int
    n_kv_heads: int
    head_dim: int
    # vLLM settings tuned for one A100 80 GB. KV cache per token (bf16) =
    #   layers * kv_heads * head_dim * 2 (K and V) * 2 bytes.
    max_model_len: int
    max_num_seqs: int
    gpu_memory_utilization: float
    benchmarks: dict = field(default_factory=dict)

    @property
    def weights_gb(self) -> float:
        return self.params_b * 2  # bf16 = 2 bytes / parameter (approximate)

    @property
    def kv_bytes_per_token(self) -> int:
        return self.n_layers * self.n_kv_heads * self.head_dim * 2 * 2

    @property
    def name(self) -> str:
        return f"granite-4.2-{self.key}"

    @property
    def uc_name(self) -> str:
        return f"{CATALOG}.{SCHEMA}.granite_4_2_{self.key}"

    @property
    def endpoint(self) -> str:
        return f"{ENDPOINT_PREFIX}-{self.key}"


# Benchmarks are copied from IBM's Granite 4.2 model card (retrieved 2026-11-30), not measured here.
MODELS = {
    "3b": GraniteSpec("3b", "ibm-granite/granite-4.2-3b", 3.7, 40, 8, 64,
                      max_model_len=32768, max_num_seqs=256, gpu_memory_utilization=0.90,
                      benchmarks={"MMLU-Pro": 67.84, "GPQA": 54.80, "BFCL v4": 52.41,
                                  "IFBench (prompt)": 74.33, "RULER 128K": 55.30}),
    "8b": GraniteSpec("8b", "ibm-granite/granite-4.2-8b", 9.0, 40, 8, 128,
                      max_model_len=32768, max_num_seqs=128, gpu_memory_utilization=0.90,
                      benchmarks={"MMLU-Pro": 74.04, "GPQA": 64.14, "BFCL v4": 52.39,
                                  "IFBench (prompt)": 79.33, "RULER 128K": 71.41}),
    # ~58 GB of weights leaves ~15 GB for KV cache on 80 GB (~57K tokens at 256 KB/token),
    # so cap the context at 16K and the batch at 32 sequences.
    "30b": GraniteSpec("30b", "ibm-granite/granite-4.2-30b", 29.0, 64, 8, 128,
                       max_model_len=16384, max_num_seqs=32, gpu_memory_utilization=0.92,
                       benchmarks={"MMLU-Pro": 77.60, "GPQA": 66.41, "BFCL v4": 61.39,
                                   "IFBench (prompt)": 77.17, "RULER 128K": 81.38}),
}

for k in SELECTED:
    s = MODELS[k]
    print(f"{s.name:16s} weights≈{s.weights_gb:5.1f} GB  KV≈{s.kv_bytes_per_token/1024:5.0f} KB/token  "
          f"max_model_len={s.max_model_len}  -> {s.uc_name}  @ {s.endpoint}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## A. Deploy
# MAGIC
# MAGIC ### A1. The vLLM command
# MAGIC
# MAGIC The same command runs in the notebook (port 3080) and on the endpoint (port 8080). Granite 4.2 thinks by
# MAGIC default; IBM ships a `granite_thinking_parser.py` reasoning-parser plugin in each repo, which needs vLLM ≥ 0.20.
# MAGIC If the file is missing, the command falls back to vLLM's built-in `nemotron_v3` parser, which IBM also lists.
# MAGIC Tool calls use the `qwen3_coder` parser, per the model card.

# COMMAND ----------

import os


def vllm_command(spec: GraniteSpec, model_dir: str, port: int) -> str:
    plugin = os.path.join(model_dir, "granite_thinking_parser.py")
    if os.path.exists(plugin):
        reasoning = f"--reasoning-parser granite_thinking_parser --reasoning-parser-plugin {plugin}"
    else:
        reasoning = "--reasoning-parser nemotron_v3"
    return " ".join([
        "python -u -m vllm.entrypoints.openai.api_server",
        f"--model {model_dir}",
        f"--served-model-name {spec.name}",
        "--host 0.0.0.0",
        f"--port {port}",
        "--dtype bfloat16",
        f"--max-model-len {spec.max_model_len}",
        f"--max-num-seqs {spec.max_num_seqs}",
        f"--gpu-memory-utilization {spec.gpu_memory_utilization}",
        "--enable-prefix-caching",
        reasoning,
        "--tool-call-parser qwen3_coder --enable-auto-tool-choice",
    ])

# COMMAND ----------

# MAGIC %md
# MAGIC ### A2. Helpers: download, local smoke test, log, register, serve

# COMMAND ----------

import hashlib
import shutil
import subprocess
import tempfile
import time
from datetime import timedelta

import mlflow
import requests
import torch
from huggingface_hub import HfApi, snapshot_download
from mlflow.pyfunc.model import ChatCompletionResponse, ChatModel

mlflow.set_registry_uri("databricks-uc")

# /Workspace doesn't accept multi-GB files, so work on local disk.
WORKDIR = tempfile.mkdtemp(prefix="granite_")
os.chdir(WORKDIR)
print("workdir:", WORKDIR)


def download(spec: GraniteSpec) -> tuple[str, str]:
    """Download the weights and return (local folder, Hugging Face commit SHA)."""
    revision = HfApi().model_info(spec.repo_id).sha
    local_dir = spec.name  # The folder name is what --model names on the endpoint.
    snapshot_download(repo_id=spec.repo_id, revision=revision, local_dir=local_dir)
    return local_dir, revision


def fits_locally(spec: GraniteSpec) -> bool:
    """Only smoke-test models whose weights + one full-length sequence of KV cache fit on this GPU.

    vLLM refuses to start if a single max_model_len sequence can't fit in the KV cache.
    """
    if not torch.cuda.is_available():
        return False
    total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    kv_gb = spec.kv_bytes_per_token * spec.max_model_len / 1e9
    overhead_gb = 3.0  # activations, CUDA graphs, allocator slack
    return spec.weights_gb + kv_gb + overhead_gb < total_gb * spec.gpu_memory_utilization


def local_smoke_test(spec: GraniteSpec, model_dir: str, timeout_s: int = 1200) -> str:
    """Start vLLM locally with the exact entrypoint flags and send one non-thinking chat request."""
    log_path = f"{spec.name}-vllm.log"
    proc = subprocess.Popen(
        ["bash", "-lc", vllm_command(spec, model_dir, LOCAL_PORT)],
        stdout=open(log_path, "w"), stderr=subprocess.STDOUT, start_new_session=True,
    )
    try:
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            if proc.poll() is not None:
                raise RuntimeError(f"vLLM exited early:\n{open(log_path).read()[-4000:]}")
            try:
                if requests.get(f"http://localhost:{LOCAL_PORT}/health", timeout=2).ok:
                    break
            except requests.ConnectionError:
                pass
            time.sleep(5)
        else:
            raise TimeoutError(open(log_path).read()[-4000:])
        r = requests.post(
            f"http://localhost:{LOCAL_PORT}/v1/chat/completions",
            json={
                "model": spec.name,
                "messages": [{"role": "user", "content": "In one sentence, what is a model card?"}],
                "max_tokens": 64,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout=120,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]
    finally:
        os.killpg(os.getpgid(proc.pid), 15)
        proc.wait(timeout=60)


class Placeholder(ChatModel):
    """The endpoint runs the entrypoint and never calls predict; MLflow needs a class with a chat signature."""

    def predict(self, context, messages, params):
        return ChatCompletionResponse.from_dict({"choices": []})


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

# COMMAND ----------

# MAGIC %md
# MAGIC ## B. Model card: where it lives
# MAGIC
# MAGIC Unity Catalog has no dedicated "model card" object, so the card lives in three places, each for a different reader:
# MAGIC
# MAGIC | Where | Mutable? | Why |
# MAGIC |---|---|---|
# MAGIC | **`MODEL_CARD.md` inside the logged model's artifacts** (next to IBM's upstream `README.md` in the weights folder) | No, versioned with the weights | The card is the record of *this* version: the weights SHA, vLLM command, GPU, and limits that were actually deployed. It can't drift from what's serving, and it moves with the model through `copy_model_version` / Delta Sharing. |
# MAGIC | **UC registered-model and model-version descriptions** | Yes | What people see in Catalog Explorer and through the API (`MlflowClient.get_model_version`). The registered model describes the family; each version description carries the card summary plus the latest load-test results. |
# MAGIC | **UC tags** on the model and version | Yes | Structured, filterable facts (`license`, `base_model`, `hf_revision`, `gpu`, `max_model_len`, `loadtest.*`) for governance queries and automation. |
# MAGIC
# MAGIC Load-test results arrive *after* the version exists, so they go into the mutable layers (description, tags) and
# MAGIC are logged as metrics on the version's MLflow **LoggedModel**. They are never written into the immutable artifact.

# COMMAND ----------

def model_card(spec: GraniteSpec, revision: str, command: str, upstream_readme_sha: str) -> str:
    bench_rows = "\n".join(f"| {k} | {v} |" for k, v in spec.benchmarks.items())
    return f"""---
license: apache-2.0
base_model: {spec.repo_id}
base_model_revision: {revision}
pipeline_tag: text-generation
library_name: vllm
tags: [granite, ibm, databricks, custom-llm-serving, express-deployment]
---

# {spec.name} on Databricks Model Serving

## Model details
- **Developer:** IBM (Granite team). Upstream card: https://huggingface.co/{spec.repo_id}
  (shipped unmodified as `{spec.name}/README.md`, sha256 `{upstream_readme_sha[:16]}…`).
- **Weights:** `{spec.repo_id}` at revision `{revision}`, bf16, ~{spec.params_b:g}B parameters, unmodified.
- **Architecture:** dense decoder-only transformer (`GraniteForCausalLM`), {spec.n_layers} layers, GQA with {spec.n_kv_heads} KV heads.
- **License:** Apache 2.0.
- **Languages (tested by IBM):** English, German, Spanish, French, Japanese, Portuguese, Arabic, Czech, Italian, Korean, Dutch, Chinese.

## Intended use
Reasoning, code generation, tool calling, agentic workflows, and multilingual dialog, served as an
OpenAI-compatible chat endpoint (`llm/v1/chat`).

**Out of scope:** decisions about people (credit, hiring, medical) without human review; use
as a source of facts without retrieval or grounding; contexts longer than the deployed `max_model_len`.

## Deployment
| Setting | Value |
|---|---|
| Serving | Databricks custom LLM serving, express deployment (`env_pack="databricks_model_serving"`) |
| GPU | {GPU_LABEL} (`{WORKLOAD_TYPE.value}`), workload size `{WORKLOAD_SIZE}`, scale-to-zero `{SCALE_TO_ZERO}` |
| Context | `max_model_len={spec.max_model_len}` (model supports 128K natively; capped to fit KV cache on one GPU) |
| Batch | `max_num_seqs={spec.max_num_seqs}`, `gpu_memory_utilization={spec.gpu_memory_utilization}` |
| Entrypoint | `{command}` |

### Usage notes
- Thinking is **on by default**. Pass `extra_body={{"chat_template_kwargs": {{"enable_thinking": False}}}}` for direct answers.
- IBM recommends `temperature=1.0`, `top_p=0.95`; `max_tokens` 8192 with thinking, 2048 without.
- Reasoning text is returned separately from the answer by the reasoning parser.

## Evaluation (from IBM's model card, not re-measured here)
| Benchmark | Score |
|---|---|
{bench_rows}

## Serving performance
Measured after deployment. See the model version **description** and `loadtest.*` **tags** in Unity Catalog, and the
metrics on this version's MLflow LoggedModel.

## Risks and limitations
- Can produce incorrect or fabricated content, including in reasoning traces; validate outputs for high-stakes use.
- Safety tuning is the upstream model's. Consider screening prompts and responses with a guardrail model such as
  `ibm-granite/granite-guardian-4.1-8b` or Unity Gateway guardrails.
- Throughput and context are bounded by one 80 GB GPU per replica.

## Governance
- Registered in Unity Catalog as `{spec.uc_name}`; access, lineage, and audit follow UC permissions.
- Upstream weights are pinned by revision SHA. IBM's `model.sig` signature file ships in the weights folder.
"""


def log_and_register(spec: GraniteSpec, model_dir: str, revision: str):
    command = vllm_command(spec, model_dir, SERVING_PORT)
    readme = os.path.join(model_dir, "README.md")
    card = model_card(spec, revision, command, sha256(readme) if os.path.exists(readme) else "n/a")
    with open("MODEL_CARD.md", "w") as f:
        f.write(card)

    with mlflow.start_run(run_name=f"log-{spec.name}"):
        model_info = mlflow.pyfunc.log_model(
            name=spec.name.replace(".", "-"),
            python_model=Placeholder(),
            artifacts={
                "model_dir": model_dir,        # weights + IBM's README.md, model.sig, parser plugin
                "model_card": "MODEL_CARD.md", # our deployment card, versioned with the weights
            },
            metadata={"task": "llm/v1/chat", "entrypoint": command},
            params={"hf_repo": spec.repo_id, "hf_revision": revision,
                    "max_model_len": spec.max_model_len, "max_num_seqs": spec.max_num_seqs},
        )
    # env_pack packages this AI Runtime environment for the endpoint (express deployment).
    mv = mlflow.register_model(model_info.model_uri, spec.uc_name, env_pack="databricks_model_serving")
    return mv, card


def document_in_uc(spec: GraniteSpec, version: str, card: str, revision: str):
    client = mlflow.MlflowClient()
    client.update_registered_model(
        spec.uc_name,
        description=(
            f"IBM Granite 4.2 {spec.key.upper()} ({spec.repo_id}), Apache 2.0, served with vLLM on "
            f"Databricks custom LLM serving. Each version's artifacts include MODEL_CARD.md; the version "
            f"description carries the card summary and latest load-test results."
        ),
    )
    # Version description = card body without the YAML front matter.
    client.update_model_version(spec.uc_name, version, description=card.split("---", 2)[-1].strip())
    for k, v in {"family": "granite-4.2", "vendor": "ibm", "license": "apache-2.0", "task": "llm/v1/chat"}.items():
        client.set_registered_model_tag(spec.uc_name, k, v)
    for k, v in {
        "base_model": spec.repo_id, "hf_revision": revision, "gpu": GPU_LABEL,
        "workload_type": WORKLOAD_TYPE.value, "max_model_len": str(spec.max_model_len),
        "model_card": "artifacts/MODEL_CARD.md", "validation_status": "pending_load_test",
    }.items():
        client.set_model_version_tag(spec.uc_name, version, k, v)
    client.set_registered_model_alias(spec.uc_name, "latest_deployed", version)


def serve(spec: GraniteSpec, version: str):
    from databricks.sdk import WorkspaceClient
    from databricks.sdk.service.serving import EndpointCoreConfigInput, EndpointTag, ServedEntityInput

    w = WorkspaceClient()
    entity = ServedEntityInput(
        entity_name=spec.uc_name, entity_version=str(version),
        workload_type=WORKLOAD_TYPE, workload_size=WORKLOAD_SIZE, scale_to_zero_enabled=SCALE_TO_ZERO,
    )
    existing = {e.name for e in w.serving_endpoints.list()}
    if spec.endpoint in existing:
        w.serving_endpoints.update_config_and_wait(
            name=spec.endpoint, served_entities=[entity], timeout=timedelta(minutes=60))
    else:
        w.serving_endpoints.create_and_wait(
            name=spec.endpoint,
            config=EndpointCoreConfigInput(name=spec.endpoint, served_entities=[entity]),
            tags=[EndpointTag(key="model", value=spec.name), EndpointTag(key="demo", value="granite-express")],
            timeout=timedelta(minutes=60),
        )
    return w.serving_endpoints.get(spec.endpoint).state

# COMMAND ----------

# MAGIC %md
# MAGIC ### A3. Run it for each selected model
# MAGIC
# MAGIC Registration uploads the weights and the packaged environment, so the 30B takes a while. The local weights
# MAGIC are deleted after each model to keep disk use to one model at a time.

# COMMAND ----------

deployed = {}
if RUN_DEPLOY:
    for key in SELECTED:
        spec = MODELS[key]
        print(f"\n=== {spec.name} ===")
        model_dir, revision = download(spec)
        print("revision:", revision)

        if fits_locally(spec):
            print("local smoke test:", local_smoke_test(spec, model_dir))
        else:
            print("skipping local smoke test: weights don't fit on this notebook's GPU")

        mv, card = log_and_register(spec, model_dir, revision)
        print(f"registered {spec.uc_name} v{mv.version}")
        document_in_uc(spec, mv.version, card, revision)

        print("endpoint state:", serve(spec, mv.version))
        deployed[key] = mv.version
        shutil.rmtree(model_dir, ignore_errors=True)
print(deployed)

# COMMAND ----------

# MAGIC %md
# MAGIC ### A4. Query an endpoint
# MAGIC
# MAGIC Endpoints speak the OpenAI chat API. They also appear in AI Playground and work with `ai_query`.

# COMMAND ----------

from openai import AsyncOpenAI, OpenAI

ctx = dbutils.notebook.entry_point.getDbutils().notebook().getContext()
HOST = ctx.apiUrl().get()
TOKEN = ctx.apiToken().get()
client = OpenAI(api_key=TOKEN, base_url=f"{HOST}/serving-endpoints")

for key in SELECTED:
    spec = MODELS[key]
    r = client.chat.completions.create(
        model=spec.endpoint,
        messages=[{"role": "user", "content": "Name three uses of a model card. One line each."}],
        max_tokens=128, temperature=1.0, top_p=0.95,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    print(f"--- {spec.endpoint}\n{r.choices[0].message.content}\n")

# COMMAND ----------

# MAGIC %md
# MAGIC ### B2. Read the card back from the versioned artifact
# MAGIC
# MAGIC Download only `MODEL_CARD.md` from the version's storage location rather than the whole model.

# COMMAND ----------

uc = mlflow.MlflowClient()
for key in SELECTED:
    spec = MODELS[key]
    version = uc.get_model_version_by_alias(spec.uc_name, "latest_deployed").version
    root = uc.get_model_version_download_uri(spec.uc_name, version)
    path = mlflow.artifacts.download_artifacts(artifact_uri=f"{root}/artifacts/MODEL_CARD.md")
    print(f"=== {spec.uc_name} v{version}\n{open(path).read()[:1200]}…\n")

# COMMAND ----------

# MAGIC %md
# MAGIC ## C. Load test
# MAGIC
# MAGIC An async client streams every request and records, per request:
# MAGIC - **TTFT**: time to the first streamed token (prefill + queueing).
# MAGIC - **ITL**: mean gap between later tokens (decode speed one user feels).
# MAGIC - **End-to-end latency** and **output tokens**.
# MAGIC
# MAGIC Each run fires `requests_per_level` requests at a fixed number of in-flight requests (closed loop), for a sweep of
# MAGIC concurrency levels and two prompt shapes. Thinking is off so output lengths stay comparable across models.
# MAGIC Output tokens are counted from the stream (vLLM sends about one token per chunk); the endpoint's **Metrics** tab
# MAGIC and the export-metrics API give the server-side view.

# COMMAND ----------

import asyncio

import numpy as np
import pandas as pd

CONCURRENCY = [1, 4, 16, 32, 64]
REQUESTS_PER_LEVEL = 64
MAX_TOKENS = 256

_PARAGRAPH = (
    "Model risk management asks every production model to carry documentation that explains what it is for, "
    "how it was built and tested, where it must not be used, and who owns it. For large language models this "
    "includes the upstream weights and their revision, the inference settings, the hardware, the context limit, "
    "and the measured latency and throughput under expected load. "
)
WORKLOADS = {
    # ~150 prompt tokens: interactive chat.
    "chat": "Explain in plain language why a deployed LLM needs a model card. " + _PARAGRAPH,
    # ~2K prompt tokens: retrieval-augmented summarization.
    "rag_2k": "Summarize the following notes in five bullet points.\n\n" + _PARAGRAPH * 24,
}


async def one_request(aclient: AsyncOpenAI, endpoint: str, prompt: str) -> dict:
    t0 = time.perf_counter()
    first, stamps, ok, err = None, [], True, None
    try:
        stream = await aclient.chat.completions.create(
            model=endpoint, messages=[{"role": "user", "content": prompt}],
            max_tokens=MAX_TOKENS, temperature=1.0, top_p=0.95, stream=True,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        async for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            extra = getattr(delta, "model_extra", None) or {}
            text = delta.content or extra.get("reasoning_content") or extra.get("reasoning")
            if text:
                now = time.perf_counter()
                first = first or now
                stamps.append(now)
    except Exception as e:  # noqa: BLE001 - record and keep the run going
        ok, err = False, str(e)[:200]
    end = time.perf_counter()
    n = len(stamps)
    return {
        "ok": ok, "error": err, "output_tokens": n,
        "ttft_s": (first - t0) if first else None,
        "itl_ms": (np.mean(np.diff(stamps)) * 1000) if n > 1 else None,
        "e2e_s": end - t0,
    }


async def run_level(endpoint: str, prompt: str, concurrency: int, n: int) -> tuple[list, float]:
    aclient = AsyncOpenAI(api_key=TOKEN, base_url=f"{HOST}/serving-endpoints", max_retries=0, timeout=300)
    sem = asyncio.Semaphore(concurrency)

    async def bounded():
        async with sem:
            return await one_request(aclient, endpoint, prompt)

    t0 = time.perf_counter()
    rows = await asyncio.gather(*[bounded() for _ in range(n)])
    wall = time.perf_counter() - t0
    await aclient.close()
    return rows, wall


def summarize(model: str, workload: str, concurrency: int, rows: list, wall: float) -> dict:
    df = pd.DataFrame(rows)
    good = df[df.ok]
    pct = lambda s, q: float(np.nanpercentile(s.dropna(), q)) if s.notna().any() else None  # noqa: E731
    return {
        "model": model, "workload": workload, "concurrency": concurrency,
        "requests": len(df), "errors": int((~df.ok).sum()),
        "req_per_s": len(good) / wall,
        "output_tok_per_s": good.output_tokens.sum() / wall,
        "ttft_p50_s": pct(good.ttft_s, 50), "ttft_p95_s": pct(good.ttft_s, 95),
        "itl_p50_ms": pct(good.itl_ms, 50),
        "e2e_p50_s": pct(good.e2e_s, 50), "e2e_p95_s": pct(good.e2e_s, 95),
        "mean_output_tokens": float(good.output_tokens.mean()) if len(good) else 0.0,
        "wall_s": wall,
    }

# COMMAND ----------

results = []
if RUN_LOAD_TEST:
    for key in SELECTED:
        spec = MODELS[key]
        # Warm up so the first level doesn't pay for cold caches.
        await run_level(spec.endpoint, WORKLOADS["chat"], 2, 4)
        for workload, prompt in WORKLOADS.items():
            for c in CONCURRENCY:
                rows, wall = await run_level(spec.endpoint, prompt, c, max(REQUESTS_PER_LEVEL, c))
                s = summarize(spec.name, workload, c, rows, wall)
                results.append(s)
                print(f"{spec.name:16s} {workload:7s} c={c:3d}  {s['output_tok_per_s']:8.1f} tok/s  "
                      f"TTFT p50 {s['ttft_p50_s'] or float('nan'):.2f}s  ITL p50 {s['itl_p50_ms'] or float('nan'):.1f}ms  "
                      f"errors {s['errors']}")

bench = pd.DataFrame(results)
display(bench)

# COMMAND ----------

# MAGIC %md
# MAGIC ### C2. Throughput vs latency

# COMMAND ----------

import matplotlib.pyplot as plt

if len(bench):
    fig, axes = plt.subplots(1, len(WORKLOADS), figsize=(6 * len(WORKLOADS), 4.5), squeeze=False)
    for ax, workload in zip(axes[0], WORKLOADS):
        for model, g in bench[bench.workload == workload].groupby("model"):
            g = g.sort_values("concurrency")
            ax.plot(g.output_tok_per_s, g.e2e_p50_s, marker="o", label=model)
            for _, r in g.iterrows():
                ax.annotate(int(r.concurrency), (r.output_tok_per_s, r.e2e_p50_s), fontsize=8,
                            xytext=(3, 3), textcoords="offset points")
        ax.set(title=f"{workload}: throughput vs latency ({GPU_LABEL})",
               xlabel="output tokens / s (all users)", ylabel="p50 end-to-end latency (s)")
        ax.grid(alpha=0.3)
        ax.legend()
    plt.tight_layout()
    fig.savefig("granite_load_test.png", dpi=120)
    plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ### C3. Save results and attach them to each model version
# MAGIC
# MAGIC - Append the raw summary to a Delta table for history.
# MAGIC - Log the metrics on each version's **LoggedModel** (MLflow 3), so they show on the model version.
# MAGIC - Update the **version description** and **`loadtest.*` tags**. The immutable `MODEL_CARD.md` is left alone.

# COMMAND ----------

from datetime import datetime, timezone

if len(bench):
    run_ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    table = f"{CATALOG}.{SCHEMA}.granite_load_test"
    (spark.createDataFrame(bench.assign(run_ts=run_ts, gpu=GPU_LABEL, max_tokens=MAX_TOKENS))
        .write.mode("append").option("mergeSchema", "true").saveAsTable(table))
    print("appended to", table)

    for key in SELECTED:
        spec = MODELS[key]
        mv = uc.get_model_version_by_alias(spec.uc_name, "latest_deployed")
        g = bench[bench.model == spec.name]
        chat = g[g.workload == "chat"]
        peak = g.loc[g.output_tok_per_s.idxmax()]
        single = chat[chat.concurrency == 1].iloc[0]

        metrics = {
            "loadtest_peak_output_tok_per_s": float(peak.output_tok_per_s),
            "loadtest_chat_c1_ttft_p50_s": float(single.ttft_p50_s or 0),
            "loadtest_chat_c1_itl_p50_ms": float(single.itl_p50_ms or 0),
            "loadtest_chat_c1_e2e_p50_s": float(single.e2e_p50_s or 0),
        }
        with mlflow.start_run(run_name=f"loadtest-{spec.name}"):
            # model_id links the metrics to the version's LoggedModel (MLflow 3).
            mlflow.log_metrics(metrics, model_id=getattr(mv, "model_id", None))
            mlflow.log_table(g.reset_index(drop=True), artifact_file=f"loadtest_{spec.key}.json")
            if os.path.exists("granite_load_test.png"):
                mlflow.log_artifact("granite_load_test.png")

        for k, v in {
            "loadtest.date": run_ts[:10],
            "loadtest.peak_output_tok_per_s": f"{peak.output_tok_per_s:.0f}",
            "loadtest.peak_at_concurrency": str(int(peak.concurrency)),
            "loadtest.chat_c1_ttft_p50_s": f"{metrics['loadtest_chat_c1_ttft_p50_s']:.2f}",
            "validation_status": "load_tested",
        }.items():
            uc.set_model_version_tag(spec.uc_name, mv.version, k, v)

        cols = ["workload", "concurrency", "output_tok_per_s", "ttft_p50_s", "itl_p50_ms", "e2e_p95_s", "errors"]
        table_md = g[cols].round(2).to_markdown(index=False)
        base = (mv.description or "").split("## Serving performance (measured)")[0].rstrip()
        uc.update_model_version(
            spec.uc_name, mv.version,
            description=(f"{base}\n\n## Serving performance (measured)\n"
                         f"{run_ts}, {GPU_LABEL}, `max_tokens={MAX_TOKENS}`, thinking off, "
                         f"{REQUESTS_PER_LEVEL} requests per level.\n\n{table_md}\n"),
        )
        print(f"updated {spec.uc_name} v{mv.version}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### C4. Server-side metrics
# MAGIC
# MAGIC The endpoint forwards vLLM's Prometheus metrics (TTFT, time per output token, queue time, KV-cache use). Pull the
# MAGIC current snapshot with the export-metrics API, or open the endpoint's **Metrics** tab.

# COMMAND ----------

from databricks.sdk import WorkspaceClient

w = WorkspaceClient()
for key in SELECTED:
    spec = MODELS[key]
    text = w.serving_endpoints.export_metrics(spec.endpoint).contents.read().decode()
    lines = [l for l in text.splitlines() if not l.startswith("#") and ("vllm" in l or "token" in l)]
    print(f"=== {spec.endpoint}: {len(lines)} series\n" + "\n".join(lines[:25]))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Clean up
# MAGIC
# MAGIC Each endpoint holds an A100 until deleted. The registered models and their model cards stay in Unity Catalog.

# COMMAND ----------

DELETE_ENDPOINTS = False  # Set to True to delete the endpoints this notebook created.

if DELETE_ENDPOINTS:
    for key in SELECTED:
        w.serving_endpoints.delete(MODELS[key].endpoint)
        print("deleted", MODELS[key].endpoint)
else:
    print("Endpoints still running:", [MODELS[k].endpoint for k in SELECTED])
