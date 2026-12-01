# Databricks notebook source
# MAGIC %md
# MAGIC # IBM Granite 4.2 (3B / 8B / 30B) on A100 with custom LLM serving + express deployment
# MAGIC
# MAGIC This notebook takes the dense **IBM Granite 4.2** models (3B, 8B, 30B, plus IBM's official FP8 checkpoints of the
# MAGIC 8B and 30B) from Hugging Face to production endpoints, documents them, and load-tests them:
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
# MAGIC FP8 options: [`granite-4.2-8b-fp8`](https://huggingface.co/ibm-granite/granite-4.2-8b-fp8) and
# MAGIC [`granite-4.2-30b-fp8`](https://huggingface.co/ibm-granite/granite-4.2-30b-fp8) (compressed-tensors, ~half the weight
# MAGIC memory). On A100, vLLM runs them as FP8 weights with bf16 compute.
# MAGIC
# MAGIC All of them are dense decoder-only transformers (`GraniteForCausalLM`), Apache 2.0, with a 128K native context.
# MAGIC
# MAGIC ### Requirements
# MAGIC - **Azure Databricks** in a region with serverless GPU. A100 (`GPU_LARGE`) is the Azure GPU for
# MAGIC   [custom LLM serving](https://learn.microsoft.com/en-us/azure/databricks/machine-learning/model-serving/serve-custom-llms#choose-a-gpu).
# MAGIC   On AWS, set `WORKLOAD_TYPE` to `GPU_XLARGE` (H100) instead.
# MAGIC - The **Serverless GPU compute** and **Custom LLM Serving for Databricks Model Serving** previews are enabled
# MAGIC   (workspace **Previews** page).
# MAGIC - Run this notebook on **AI Runtime** (serverless GPU) with the **Standard v6** environment. The next cell installs
# MAGIC   pinned vLLM, transformers, and MLflow versions (the same pins as Databricks' Standard v6 starter notebooks).
# MAGIC   Models must be logged from AI Runtime; a CPU-logged model fails to start on a GPU endpoint.
# MAGIC - An **H100** notebook can smoke-test every model locally. An **A10** (24 GB) notebook tests only the models that
# MAGIC   fit and skips the rest (they are still logged and deployed). Serverless A10s are virtual GPUs that don't expose
# MAGIC   NVML clocks, so vLLM's FP8 kernel can't start on them; the notebook skips the local test in that case too.
# MAGIC - `CREATE MODEL` on the target Unity Catalog schema.
# MAGIC
# MAGIC > **Cost:** each endpoint bills a dedicated A100 while it has a replica up. Custom LLM endpoints don't autoscale,
# MAGIC > so this notebook turns **scale-to-zero on**: an idle endpoint releases its GPU, and the next request waits one to
# MAGIC > several minutes while the weights reload (the 30B takes longest). For production latency, set `SCALE_TO_ZERO = False`.
# MAGIC > Every endpoint is tagged for cost attribution (see **Tags and usage policy** below), and
# MAGIC > `03_cost_and_usage.py` reports spend from the system tables.

# COMMAND ----------

# MAGIC %pip install -q vllm==0.28.0 transformers==5.17.0 mlflow==3.13.0 openai==2.37.0 hf_transfer==0.1.9 tabulate
# MAGIC %restart_python

# COMMAND ----------

# MAGIC %md
# MAGIC ## Configuration

# COMMAND ----------

import os

dbutils.widgets.text("catalog", "main", "UC catalog")
dbutils.widgets.text("schema", "granite", "UC schema")
dbutils.widgets.multiselect("models", "3b", ["3b", "8b", "8b-fp8", "30b", "30b-fp8"], "Models to deploy")
dbutils.widgets.dropdown("run_deploy", "true", ["true", "false"], "A+B: deploy + model card")
dbutils.widgets.dropdown("run_load_test", "true", ["true", "false"], "C: load test")
dbutils.widgets.text("endpoint_prefix", "granite-4-2", "Endpoint name prefix")
dbutils.widgets.text("usage_policy_id", "", "Serverless usage policy ID (optional)")
dbutils.widgets.text("cost_center", "", "cost_center tag (optional)")
dbutils.widgets.text("env", "dev", "env tag")
# Optional: a Hugging Face mirror, e.g. an Artifactory "huggingface" remote repository URL.
dbutils.widgets.text("hf_endpoint", "", "Hugging Face mirror URL (optional)")

CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
SELECTED = [m for m in dbutils.widgets.get("models").split(",") if m]
RUN_DEPLOY = dbutils.widgets.get("run_deploy") == "true"
RUN_LOAD_TEST = dbutils.widgets.get("run_load_test") == "true"
ENDPOINT_PREFIX = dbutils.widgets.get("endpoint_prefix")
USAGE_POLICY_ID = dbutils.widgets.get("usage_policy_id").strip() or None
COST_CENTER = dbutils.widgets.get("cost_center").strip()
ENV = dbutils.widgets.get("env").strip() or "dev"
HF_ENDPOINT = dbutils.widgets.get("hf_endpoint").strip()
if HF_ENDPOINT:
    # huggingface_hub reads HF_ENDPOINT when it is imported, so set it before the helpers import it.
    os.environ["HF_ENDPOINT"] = HF_ENDPOINT
print(CATALOG, SCHEMA, SELECTED, RUN_DEPLOY, RUN_LOAD_TEST)

# COMMAND ----------

from dataclasses import dataclass, field

from databricks.sdk.service.serving import ServingModelWorkloadType

# 1x A100 80 GB on Azure. On AWS use ServingModelWorkloadType.GPU_XLARGE (1x H100).
WORKLOAD_TYPE = ServingModelWorkloadType.GPU_LARGE
GPU_LABEL = "1x A100 80GB"
WORKLOAD_SIZE = "Small"          # Number of replicas. Custom LLM endpoints don't autoscale; size for peak.
SCALE_TO_ZERO = True             # Idle endpoints release the GPU. Turn off for production latency (cold start reloads weights).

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
    precision: str = "bf16"          # "bf16" or "fp8" (IBM's compressed-tensors FP8 checkpoint)
    benchmarks_source: str = "IBM's Granite 4.2 model card"

    @property
    def weights_gb(self) -> float:
        bytes_per_param = 1 if self.precision == "fp8" else 2  # approximate; FP8 keeps lm_head in bf16
        return self.params_b * bytes_per_param

    @property
    def kv_bytes_per_token(self) -> int:
        return self.n_layers * self.n_kv_heads * self.head_dim * 2 * 2

    @property
    def name(self) -> str:
        return f"granite-4.2-{self.key}"

    @property
    def uc_name(self) -> str:
        return f"{CATALOG}.{SCHEMA}.granite_4_2_{self.key.replace('-', '_')}"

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
    # IBM's official FP8 checkpoint of the 8B (same format as the 30B FP8 below).
    "8b-fp8": GraniteSpec("8b-fp8", "ibm-granite/granite-4.2-8b-fp8", 9.0, 40, 8, 128,
                          max_model_len=32768, max_num_seqs=128, gpu_memory_utilization=0.90,
                          precision="fp8",
                          benchmarks={"MMLU-Pro": 74.04, "GPQA": 64.14, "BFCL v4": 52.39,
                                      "IFBench (prompt)": 79.33, "RULER 128K": 71.41},
                          benchmarks_source="IBM's bf16 Granite 4.2 8B model card (FP8 not evaluated by IBM)"),
    # ~58 GB of weights leaves ~15 GB for KV cache on 80 GB (~57K tokens at 256 KB/token),
    # so cap the context at 16K and the batch at 32 sequences.
    "30b": GraniteSpec("30b", "ibm-granite/granite-4.2-30b", 29.0, 64, 8, 128,
                       max_model_len=16384, max_num_seqs=32, gpu_memory_utilization=0.92,
                       benchmarks={"MMLU-Pro": 77.60, "GPQA": 66.41, "BFCL v4": 61.39,
                                   "IFBench (prompt)": 77.17, "RULER 128K": 81.38}),
    # IBM's official FP8 checkpoint (compressed-tensors: per-channel FP8 weights, dynamic per-token FP8
    # activations, lm_head in bf16), ~30 GB. A100 has no FP8 tensor cores, so vLLM runs it as FP8 weights
    # with 16-bit compute (Marlin W8A16): half the weight memory, ~40 GiB left for KV cache.
    # IBM publishes no FP8 benchmarks; the bf16 scores are shown for reference only.
    "30b-fp8": GraniteSpec("30b-fp8", "ibm-granite/granite-4.2-30b-fp8", 29.0, 64, 8, 128,
                           max_model_len=32768, max_num_seqs=64, gpu_memory_utilization=0.92,
                           precision="fp8",
                           benchmarks={"MMLU-Pro": 77.60, "GPQA": 66.41, "BFCL v4": 61.39,
                                       "IFBench (prompt)": 77.17, "RULER 128K": 81.38},
                           benchmarks_source="IBM's bf16 Granite 4.2 30B model card (FP8 not evaluated by IBM)"),
}

# Fail fast on Unity Catalog permissions, before installing models or downloading weights.
from databricks.sdk import WorkspaceClient as _WC
from databricks.sdk.errors import AlreadyExists, ResourceAlreadyExists

for k in SELECTED:
    try:
        _WC().registered_models.create(catalog_name=CATALOG, schema_name=SCHEMA, name=MODELS[k].uc_name.split(".")[-1])
    except (AlreadyExists, ResourceAlreadyExists):
        pass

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
# MAGIC The same command runs in the notebook (port 3080) and on the endpoint (port 8080).
# MAGIC
# MAGIC - `VLLM_USE_FLASHINFER_SAMPLER=0`: FlashInfer's sampler fails at startup on serverless GPU, so use PyTorch's.
# MAGIC - Granite 4.2 thinks by default. Requests turn it off with `chat_template_kwargs: {"enable_thinking": false}`.
# MAGIC   Don't set `--default-chat-template-kwargs` to change the default: it changes the prompt but not the reasoning
# MAGIC   parser, so a plain request comes back with the answer in `reasoning_content` and an empty `content`.
# MAGIC - IBM ships a `granite_thinking_parser.py` reasoning-parser plugin in each repo, which needs vLLM ≥ 0.20.
# MAGIC - `--exclude-tools-when-tool-choice-none`: otherwise vLLM keeps the tools in the prompt for `tool_choice="none"`
# MAGIC   and Granite writes `<tool_call>` markup into `content`.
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
        "VLLM_USE_FLASHINFER_SAMPLER=0",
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
        # With tool_choice="none", drop the tools from the prompt so the model answers in prose
        # instead of writing tool-call markup into content.
        "--exclude-tools-when-tool-choice-none",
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


def _log_errors(log_path: str, limit: int = 40) -> str:
    """The root cause of a vLLM startup failure is usually far above the final traceback; pull it out."""
    keys = ("error", "exception", "out of memory", "not supported", "unsupported", "insufficient", "assert")
    seen, out = set(), []
    for line in open(log_path, errors="ignore"):
        low = line.lower()
        if any(k in low for k in keys) and "site-packages" not in line and line.strip() not in seen:
            seen.add(line.strip())
            out.append(line.rstrip()[:300])
    return "\n".join(out[-limit:]) or open(log_path).read()[-4000:]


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
                raise RuntimeError(f"vLLM exited early. Error lines from {log_path}:\n{_log_errors(log_path)}")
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
        # Show what vLLM chose: quantization kernel, weight memory, KV-cache size, max concurrency.
        keep = ("marlin", "fp8", "quantiz", "kv cache", "concurrency", "model loading took", "cuda graph")
        for line in open(log_path):
            if any(k in line.lower() for k in keep):
                print("  vllm:", line.strip()[:200])
        return r.json()["choices"][0]["message"]["content"]
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), 15)
        except ProcessLookupError:
            pass  # vLLM already exited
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
# MAGIC | **UC tags** on the model and version | Yes | Structured, filterable facts (`license`, `base_model`, `hf_revision`, `gpu`, `max_model_len`, `loadtest_*`) for governance queries and automation. |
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
- **Weights:** `{spec.repo_id}` at revision `{revision}`, {spec.precision}, ~{spec.params_b:g}B parameters, unmodified.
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
- Thinking is **on by default**; reasoning comes back in `reasoning_content`, the answer in `content`. Pass `extra_body={{"chat_template_kwargs": {{"enable_thinking": False}}}}` for direct answers.
- IBM recommends `temperature=1.0`, `top_p=0.95`; `max_tokens` 8192 with thinking, 2048 without.
- Reasoning text is returned separately from the answer by the reasoning parser.

## Evaluation (from {spec.benchmarks_source}; not re-measured here)
| Benchmark | Score |
|---|---|
{bench_rows}

## Serving performance
Measured after deployment. See the model version **description** and `loadtest_*` **tags** in Unity Catalog, and the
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


def endpoint_tags(spec: GraniteSpec, version: str) -> dict:
    """Tags propagate to system.billing.usage.custom_tags, so keep them stable and low-cardinality."""
    from databricks.sdk import WorkspaceClient

    tags = {
        "project": "granite-express-serving",
        "model_family": "granite-4.2",
        "model_size": spec.key.split("-")[0],
        "precision": spec.precision,
        "uc_model": spec.uc_name,
        "uc_model_version": str(version),
        "gpu": GPU_LABEL.replace(" ", "-").lower(),
        "workload_type": WORKLOAD_TYPE.value,
        "serving_stack": "vllm-custom-llm",
        "env": ENV,
        "owner": WorkspaceClient().current_user.me().user_name,
    }
    if COST_CENTER:
        tags["cost_center"] = COST_CENTER
    return tags


def serve(spec: GraniteSpec, version: str):
    from databricks.sdk import WorkspaceClient
    from databricks.sdk.service.serving import EndpointCoreConfigInput, EndpointTag, ServedEntityInput

    w = WorkspaceClient()
    tags = [EndpointTag(key=k, value=v) for k, v in endpoint_tags(spec, version).items()]
    entity = ServedEntityInput(
        entity_name=spec.uc_name, entity_version=str(version),
        workload_type=WORKLOAD_TYPE, workload_size=WORKLOAD_SIZE, scale_to_zero_enabled=SCALE_TO_ZERO,
    )
    existing = {e.name for e in w.serving_endpoints.list()}
    if spec.endpoint in existing:
        # A config update fails with ResourceConflict while another update is in progress, so wait it out first.
        w.serving_endpoints.wait_get_serving_endpoint_not_updating(spec.endpoint, timeout=timedelta(minutes=60))
        w.serving_endpoints.update_config_and_wait(
            name=spec.endpoint, served_entities=[entity], timeout=timedelta(minutes=60))
        w.serving_endpoints.patch(spec.endpoint, add_tags=tags)  # keep tags current (e.g. uc_model_version)
    else:
        w.serving_endpoints.create_and_wait(
            name=spec.endpoint,
            config=EndpointCoreConfigInput(name=spec.endpoint, served_entities=[entity]),
            tags=tags,
            # Serverless usage policy: its custom tags also land in system.billing.usage.custom_tags.
            budget_policy_id=USAGE_POLICY_ID,
            timeout=timedelta(minutes=60),
        )
    return w.serving_endpoints.get(spec.endpoint).state

# COMMAND ----------

# MAGIC %md
# MAGIC ### Tags and usage policy
# MAGIC
# MAGIC Two mechanisms put attribution into `system.billing.usage.custom_tags`:
# MAGIC
# MAGIC | Mechanism | Set by | Scope | Use for |
# MAGIC |---|---|---|---|
# MAGIC | **Endpoint tags** (`endpoint_tags()` above) | this notebook, on create and on every update | one endpoint | what is running: `model_family`, `model_size`, `precision`, `uc_model_version`, `gpu`, `env`, `owner` |
# MAGIC | **Serverless usage policy** (`usage_policy_id` widget → `budget_policy_id`) | an admin, under **Settings → Compute → Serverless usage policies** | all serverless usage by a user or group that uses the policy | who pays: business unit, cost centre, budget line |
# MAGIC
# MAGIC Keep tag values low-cardinality. Use one key per dimension you want to group by in a dashboard, and no
# MAGIC request IDs or timestamps. Usage policies aren't retroactive. To add one to an existing endpoint, open the
# MAGIC endpoint's **Endpoint details** page (needs `CAN MANAGE`).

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
            try:
                print("local smoke test:", local_smoke_test(spec, model_dir))
            except RuntimeError as e:
                # Serverless notebook GPUs can be virtual (e.g. "A10-24Q") and don't report clocks through NVML.
                # vLLM's FP8 weight-only kernel queries them while tuning, so it can't start here, but it runs on
                # the endpoint's full GPU. Any other failure is real: stop.
                if "NVMLError" not in str(e):
                    raise
                print("skipping local smoke test: this notebook's virtual GPU doesn't expose NVML clocks "
                      "(needed by vLLM's FP8 kernel); the endpoint's A100 does")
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

from openai import OpenAI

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
# MAGIC A `models:/<name>/<version>/<path>` URI downloads just `MODEL_CARD.md` (a few KB), not the weights. MLflow gets
# MAGIC temporary Unity Catalog credentials for it, so no cloud storage credentials are needed.

# COMMAND ----------

uc = mlflow.MlflowClient()
for key in SELECTED:
    spec = MODELS[key]
    version = uc.get_model_version_by_alias(spec.uc_name, "latest_deployed").version
    path = mlflow.artifacts.download_artifacts(
        artifact_uri=f"models:/{spec.uc_name}/{version}/artifacts/MODEL_CARD.md", dst_path=tempfile.mkdtemp())
    print(f"=== {spec.uc_name} v{version}\n{open(path).read()[:1200]}…\n")

# COMMAND ----------

# MAGIC %md
# MAGIC ## C. Load test
# MAGIC
# MAGIC `loadtest.py` (next to this notebook) streams every request and records, per request:
# MAGIC - **TTFT**: time to the first streamed token (prefill + queueing).
# MAGIC - **ITL**: mean gap between later tokens (decode speed one user feels).
# MAGIC - **End-to-end latency** and **output tokens**.
# MAGIC
# MAGIC Each run fires `requests_per_level` requests at a fixed number of in-flight requests (closed loop), for a sweep of
# MAGIC concurrency levels and two prompt shapes. Thinking is off so output lengths stay comparable across models.
# MAGIC Output tokens are counted from the stream (vLLM sends about one token per chunk); the endpoint's **Metrics** tab
# MAGIC and the export-metrics API give the server-side view.

# COMMAND ----------

import sys

import pandas as pd

sys.path.append(os.getcwd())  # loadtest.py sits next to this notebook
import loadtest

CONCURRENCY = [1, 4, 16, 32, 64]
REQUESTS_PER_LEVEL = 64
MAX_TOKENS = 256

frames = []
if RUN_LOAD_TEST:
    for key in SELECTED:
        spec = MODELS[key]
        frames.append(await loadtest.run_sweep(HOST, TOKEN, spec.endpoint, spec.name, CONCURRENCY,
                                               REQUESTS_PER_LEVEL, max_tokens=MAX_TOKENS))
bench = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
display(bench)

# COMMAND ----------

# MAGIC %md
# MAGIC ### C2. Throughput vs latency

# COMMAND ----------

if len(bench):
    loadtest.plot(bench, title_suffix=f"({GPU_LABEL})", path="granite_load_test.png")

# COMMAND ----------

# MAGIC %md
# MAGIC ### C3. Save results and attach them to each model version
# MAGIC
# MAGIC - Append the raw summary to a Delta table for history.
# MAGIC - Log the metrics on each version's **LoggedModel** (MLflow 3), so they show on the model version.
# MAGIC - Update the **version description** and **`loadtest_*` tags**. The immutable `MODEL_CARD.md` is left alone.

# COMMAND ----------

from datetime import datetime, timezone

if len(bench):
    run_ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    table = f"{CATALOG}.{SCHEMA}.granite_load_test"
    (spark.createDataFrame(loadtest.for_spark(bench).assign(run_ts=run_ts, gpu=GPU_LABEL, max_tokens=MAX_TOKENS))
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
            "loadtest_date": run_ts[:10],
            "loadtest_peak_output_tok_per_s": f"{peak.output_tok_per_s:.0f}",
            "loadtest_peak_at_concurrency": str(int(peak.concurrency)),
            "loadtest_chat_c1_ttft_p50_s": f"{metrics['loadtest_chat_c1_ttft_p50_s']:.2f}",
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
