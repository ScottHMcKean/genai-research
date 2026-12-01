# IBM Granite 4.2 on A100 with custom LLM serving

[`granite_express_serving.py`](granite_express_serving.py) takes IBM's dense
**Granite 4.2 3B, 8B, and 30B** models (plus IBM's FP8 8B and 30B) from Hugging Face to Databricks Model Serving endpoints on
**1x A100 80 GB**. It documents each model with a versioned model card and load-tests the endpoints.

| Section | What it does |
|---|---|
| **A. Deploy** | Download the weights pinned to a revision SHA. Smoke-test the vLLM command in the notebook. Log the model with that command as its entrypoint, register it to Unity Catalog with express deployment (`env_pack`), and serve it on `GPU_LARGE`. |
| **B. Model card** | Write `MODEL_CARD.md` into the versioned model artifact, then mirror it to the UC model and version descriptions and tags. |
| **C. Load test** | Run an async streaming client over a concurrency sweep (1 to 64) on two prompt shapes. It records TTFT, inter-token latency, end-to-end latency, and output tokens/s, saves them to Delta, and attaches them to each model version. |

[`02_validate_endpoint.py`](02_validate_endpoint.py) load-tests any chat endpoint and runs 25 OpenAI
compatibility checks covering schemas, streaming, parameters, JSON mode and schema, tool calling, reasoning, errors, and
`ai_query`. It tags the served UC model version with the result. Both notebooks share [`loadtest.py`](loadtest.py).

## Run it

1. Use **Azure Databricks** in a US region with serverless GPU. A100 (`GPU_LARGE`) is the Azure GPU for
   [custom LLM serving](https://learn.microsoft.com/en-us/azure/databricks/machine-learning/model-serving/serve-custom-llms).
   On AWS, change `WORKLOAD_TYPE` to `GPU_XLARGE` (H100).
2. Turn on the **Serverless GPU compute** and **Custom LLM Serving for Databricks Model Serving** previews.
3. Open the notebook on **AI Runtime** with the **Standard v6** environment. The first cell installs pinned
   `vllm==0.28.0`, `transformers==5.17.0`, and `mlflow==3.13.0`. An **H100** notebook can smoke-test every model
   locally. An A10 notebook tests only the models that fit. Serverless A10s are virtual GPUs without NVML clocks, which vLLM's FP8 kernel needs, so FP8 models are also skipped there.
   To run it as a job, use `environment_version: "6"` with task `compute.hardware_accelerator: GPU_1xA10`.
4. Set the widgets: `catalog`, `schema`, `models` (any of `3b,8b,8b-fp8,30b,30b-fp8`), then **Run all**.
5. Optionally, run `02_validate_endpoint.py` on each endpoint. It needs no GPU.
6. Run the **Clean up** cell when you're done. Each endpoint holds an A100, and scale-to-zero is off.

## Serving settings

| Model | Weights (bf16) | KV cache / token | `max_model_len` | `max_num_seqs` |
|---|---|---|---|---|
| 3B | ~7 GB | 80 KB | 32,768 | 256 |
| 8B | ~18 GB | 160 KB | 32,768 | 128 |
| 30B | ~58 GB | 256 KB | 16,384 | 32 |
| 8B FP8 | ~9 GB | 160 KB | 32,768 | 128 |
| 30B FP8 | ~30 GB | 256 KB | 32,768 | 64 |

The 30B leaves about 15 GB of the 80 GB for KV cache, so its context and batch are capped. All the models
support 128K natively. Raise `max_model_len` only if you can give up concurrency. Reasoning uses IBM's
`granite_thinking_parser.py` plugin from the model repo, and tool calls use the `qwen3_coder` parser.

## Cost and governance

- **Scale-to-zero is on by default.** Idle endpoints release the A100. Turn it off for production latency.
- **Every endpoint is tagged** (`project`, `model_size`, `precision`, `uc_model_version`, `gpu`, `env`, `owner`,
  plus an optional `cost_center`). An optional serverless usage policy can be attached through the `usage_policy_id`
  widget.
- [`03_cost_and_usage.py`](03_cost_and_usage.py) reports daily spend per endpoint, spend by tag, untagged spend,
  cold-start share, tokens, and $/1M output tokens from the system tables.
- [`dashboards/serverless_ai_spend.lvdash.json`](dashboards/serverless_ai_spend.lvdash.json) is a general serverless
  and AI spend dashboard on system tables, sliced by usage policy, billed identity, tags, endpoint, and requester.
  Import it with **Dashboards → Import**, or regenerate it with `dashboards/build_dashboard.py`.
- [`COST_AND_GOVERNANCE.md`](COST_AND_GOVERNANCE.md) has the tagging standard, usage-policy samples (Terraform and
  SDK), and dashboard guidance.

Measured on Azure `eastus2`: each 1x A100 endpoint bills **$5.14/hour at list price** (73.4 DBU/h). At that rate:

| | $/1M output tokens, 1 user | $/1M output tokens, peak |
|---|---|---|
| 3B bf16 | $10.13 | $0.24 |
| 30B FP8 | $32.45 | $1.07 |
| 30B bf16 | $55.62 | $2.15 |

## Where the model card lives

Unity Catalog has no dedicated model card object, so the card is split by who needs it:

- **`artifacts/MODEL_CARD.md` in the model version.** This copy can't change and is stored with the weights. It
  records the revision SHA, vLLM command, GPU, limits, and IBM's published benchmarks. IBM's own `README.md`
  and `model.sig` ship unchanged in the weights folder next to it.
- **UC descriptions.** The registered model describes the family. Each version description holds the card
  summary plus the latest load-test table. This is what Catalog Explorer and `MlflowClient` show.
- **UC tags.** Structured fields you can filter on: `base_model`, `hf_revision`, `license`, `gpu`,
  `max_model_len`, `validation_status`, and `loadtest_*`.

Load-test results arrive after registration, so they only go into the descriptions and tags. They are
also logged as metrics on the version's MLflow LoggedModel.

## Load-test method

The test is closed loop: each concurrency level keeps N requests in flight for 64 requests. It streams with
`max_tokens=256` and IBM's recommended sampling (`temperature=1.0`, `top_p=0.95`). Thinking is turned off with
`chat_template_kwargs` so output lengths are comparable. Output tokens are counted from streamed chunks, and
vLLM sends about one token per chunk. The endpoint's **Metrics** tab and the export-metrics API (section C4)
show the server-side view.

## Tested results

**Full report: [`REPORT.md`](REPORT.md)**, covering all five variants, OpenAI-compatibility results, findings and
fixes, cost, and the attribution test.

| Variant (1x A100 80 GB) | Out tok/s, 1 user | Out tok/s, chat peak | $/1M out tokens, peak |
|---|---|---|---|
| 3B bf16 | 141 | 5,974 | $0.24 |
| 8B bf16 | 77 | 3,384 | $0.42 |
| 8B FP8 | 119 | 3,787 | $0.38 |
| 30B bf16 | 26 | 665 | $2.15 |
| 30B FP8 | 44 | 1,331 | $1.07 |

On A100, use IBM's FP8 checkpoints for the 30B (and the 8B), which keep FP8 weights and compute in bf16.
Long-prompt (RAG) throughput is prefill-bound in either precision.

## Gotchas found while testing

- **Don't set `--default-chat-template-kwargs '{"enable_thinking": false}'`.** It changes the prompt but not
  vLLM's reasoning parser, so plain requests return an empty `content` with the answer in `reasoning_content`.
  Turn thinking off per request instead.
- **Add `--exclude-tools-when-tool-choice-none`.** Without it, `tool_choice="none"` returns `<tool_call>` markup
  in `content`.
- **`VLLM_USE_FLASHINFER_SAMPLER=0`** is needed on serverless GPU (FlashInfer's sampler fails at startup).
- **Grant UC privileges directly to the user running the job.** Group-inherited catalog ownership on FEVM
  workspaces wasn't enough inside the job.
- **UC tag keys can't contain `.`**, so the tags use `loadtest_*` and `openai_compat_*`.
- **Read the model card with `models:/<name>/<version>/artifacts/MODEL_CARD.md`.** The raw `abfss://` storage path
  needs cloud credentials.

## Caveats

- Benchmark tables in the model cards are IBM's published numbers, not re-measured. For FP8, the bf16 scores are
  shown as reference only.
- Custom LLM serving is in Public Preview. GPU capacity at scale-up isn't guaranteed (an H100 notebook never got
  capacity in this test).
