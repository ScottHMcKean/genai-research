# IBM Granite 4.2 on A100 with custom LLM serving

[`granite_express_serving.py`](granite_express_serving.py) takes IBM's dense
**Granite 4.2 3B, 8B, and 30B** models (plus IBM's FP8 30B) from Hugging Face to Databricks Model Serving endpoints on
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
   locally. An A10 notebook tests only the 3B and 8B; the notebook skips the local test for models that don't fit.
   To run it as a job, use `environment_version: "6"` with task `compute.hardware_accelerator: GPU_1xA10`.
4. Set the widgets: `catalog`, `schema`, `models` (any of `3b,8b,30b,30b-fp8`), then **Run all**.
5. Optionally, run `02_validate_endpoint.py` on each endpoint. It needs no GPU.
6. Run the **Clean up** cell when you're done. Each endpoint holds an A100, and scale-to-zero is off.

## Serving settings

| Model | Weights (bf16) | KV cache / token | `max_model_len` | `max_num_seqs` |
|---|---|---|---|---|
| 3B | ~7 GB | 80 KB | 32,768 | 256 |
| 8B | ~18 GB | 160 KB | 32,768 | 128 |
| 30B | ~58 GB | 256 KB | 16,384 | 32 |
| 30B FP8 | ~30 GB | 256 KB | 32,768 | 64 |

The 30B leaves about 15 GB of the 80 GB for KV cache, so its context and batch are capped. All three models
support 128K natively. Raise `max_model_len` only if you can give up concurrency. Reasoning uses IBM's
`granite_thinking_parser.py` plugin from the model repo, and tool calls use the `qwen3_coder` parser.

## Cost and governance

- **Scale-to-zero is on by default.** Idle endpoints release the A100. Turn it off for production latency.
- **Every endpoint is tagged** (`project`, `model_size`, `precision`, `uc_model_version`, `gpu`, `env`, `owner`,
  plus an optional `cost_center`). An optional serverless usage policy can be attached through the `usage_policy_id`
  widget.
- [`03_cost_and_usage.py`](03_cost_and_usage.py) reports daily spend per endpoint, spend by tag, untagged spend,
  cold-start share, tokens, and $/1M output tokens from the system tables.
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

Run end to end on Azure Databricks (`eastus2`) on 2026-11-30. Endpoints ran on 1x A100 80 GB (`GPU_LARGE`),
and models were logged from an A10 serverless GPU notebook. Every request streamed 256 output tokens with
thinking off and a unique prompt prefix (no prefix-cache hits). Zero errors at every level.

| | 3B bf16 | 30B FP8 | 30B bf16 |
|---|---|---|---|
| Inter-token latency, 1 user (p50) | 6.9 ms | 22.2 ms | 38.6 ms |
| Output tok/s, 1 user | 141 | 44 | 26 |
| Output tok/s, chat, 64 users | 5,974 | 1,331 | 665 (plateaus at 32) |
| e2e p95, chat, 64 users | 2.7 s | 12.3 s | 24.6 s |
| Output tok/s, 2K-token prompts, 64 users | 1,861 | 333 | 276 |
| TTFT p50, 2K-token prompts, 64 users | 2.6 s | 17.9 s | 22.7 s |
| OpenAI compatibility (`02_validate_endpoint.py`) | 18/18 core, 6/7 optional | 18/18 core, 7/7 optional | 18/18 core, 7/7 optional |

- **The 30B fits on one A100 in bf16, with little to spare.** About 55 GiB of weights leaves ~15 GiB of KV cache.
  The endpoint log showed 91% KV-cache use at 32 running requests, and requests beyond that queue.
- **IBM's FP8 checkpoint (`granite-4.2-30b-fp8`) is the better 30B option on A100.** The A100 has no FP8 tensor
  cores, so vLLM keeps the weights in FP8 and computes in 16-bit. That halves the bytes read per token: decode
  is ~1.7x faster, chat throughput ~2x higher, and context is 32K instead of 16K. IBM publishes no FP8 accuracy
  numbers, and this test checks behaviour, not accuracy.
- **Long prompts are prefill-bound for the 30B.** At 2K-token prompts, both 30B variants stay near 300 tok/s
  however many users there are. For RAG-heavy traffic, add replicas or use an H100 rather than quantizing.
- The 3B's one optional miss is parallel tool calls: it made one call (or none) when asked for two cities.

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
