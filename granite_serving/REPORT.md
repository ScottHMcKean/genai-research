# Report: IBM Granite 4.2 on Databricks custom LLM serving (A100)

**Date:** 2026-11-30 to 2026-12-01 · **Cloud:** Azure Databricks, `eastus2` · **Serving GPU:** 1x A100 80 GB
(`GPU_LARGE`) per endpoint · **Stack:** vLLM 0.28.0, express deployment (`env_pack`), MLflow 3.13, Unity Catalog

## Summary

- **All five variants deploy and serve on a single A100**, from 3B up to the 30B in bf16, with zero errors at
  every concurrency level tested (1 to 64).
- **The 30B fits on one A100 in bf16, with little to spare.** ~55 GiB of weights leaves ~15 GiB of KV cache. Its
  throughput stops growing at 32 concurrent requests, and context is capped at 16K.
- **IBM's official FP8 checkpoints are the better choice on A100 for the larger models.** The A100 has no FP8
  tensor cores, so vLLM uses a weight-only FP8 kernel (FP8 weights, bf16 compute). That halves weight memory and
  the bytes read per decoded token. Gains measured against bf16:

  | Model | Single-user decode | Chat throughput at peak | Context |
  |---|---|---|---|
  | 30B | ~1.7× faster | 2× higher | 32K instead of 16K |
  | 8B | ~1.55× faster | +12% | unchanged |

  IBM publishes no FP8 accuracy numbers, and this test checks behaviour, not accuracy.
- **Long prompts are limited by prefill compute, which FP8 doesn't speed up.** At ~2K-token prompts and 64 users,
  the 8B runs at ~960 tok/s in either precision and the 30B at ~300 tok/s. For RAG-heavy traffic, add replicas or
  use a faster GPU rather than quantizing.
- **All five variants are OpenAI-compatible.** Every one passes all 18 core checks in `02_validate_endpoint.py`:
  schemas, streaming, parameters, JSON mode and schema, and tool calling (auto, required, named, none, multi-turn,
  streamed). Only the 30B handles parallel tool calls. The 3B and 8B make one call or none when asked for two.
- **Cost is $5.14 per endpoint-hour at list price** (73.4 DBU/h on Azure), whatever the traffic. Cost per token
  therefore depends on utilization:

  | Model | $ / 1M output tokens, fully batched | $ / 1M output tokens, one user |
  |---|---|---|
  | 3B | $0.24 | $10 |
  | 30B FP8 | $1.07 | $32 |

## Results

Load test: `loadtest.py`, closed loop, 64 requests per level, 256 streamed output tokens, thinking off, and a unique
prompt prefix per request (no prefix-cache hits). `chat` ≈ 150 prompt tokens; `rag_2k` ≈ 2K prompt tokens. $/1M
output tokens = $5.14/h ÷ (output tok/s × 3600) × 10⁶.

| Variant | ITL p50, 1 user | Out tok/s, 1 user | Out tok/s, chat peak | Chat e2e p95 @64 | Out tok/s, RAG peak | RAG TTFT p50 @64 | $/1M out, 1 user | $/1M out, peak |
|---|---|---|---|---|---|---|---|---|
| 3B bf16 | 6.9 ms | 141 | 5,974 | 2.7 s | 1,861 | 2.6 s | $10.15 | $0.24 |
| 8B bf16 | 12.6 ms | 77 | 3,384 | 4.8 s | 958 | 5.2 s | $18.43 | $0.42 |
| 8B FP8 | 8.1 ms | 119 | 3,787 | 4.3 s | 958 | 5.5 s | $11.98 | $0.38 |
| 30B bf16 | 38.6 ms | 26 | 665 | 24.6 s | 277 | 22.7 s | $55.62 | $2.15 |
| 30B FP8 | 22.2 ms | 44 | 1,331 | 12.3 s | 333 | 17.9 s | $32.16 | $1.07 |

### OpenAI compatibility (`02_validate_endpoint.py`)

| Variant | Core (18) | Optional (7) | Not passing |
|---|---|---|---|
| 3B bf16 | 18 / 18 | 6 / 7 | parallel tool calls (made 0–1 calls for two cities) |
| 8B bf16 | 18 / 18 | 6 / 7 | parallel tool calls (made 0 calls for two cities) |
| 8B FP8 | 18 / 18 | 6 / 7 | parallel tool calls (made 0 calls for two cities) |
| 30B bf16 | 18 / 18 | 7 / 7 | none |
| 30B FP8 | 18 / 18 | 7 / 7 | none |

Core checks: response schema, plain request returns content, usage counts, system prompt, multi-turn, streaming,
`max_tokens` → `length`, `stop`, JSON mode, JSON schema, tools (auto / not needed / required / named / none /
round trip / streamed), and HTTP 4xx on invalid input. Optional checks: streamed usage, `temperature=0`
determinism, `n>1`, logprobs, parallel tool calls, reasoning toggle, and `ai_query` from SQL.

### Serving settings (1x A100 80 GB)

| Variant | Weights | KV cache / token | `max_model_len` | `max_num_seqs` |
|---|---|---|---|---|
| 3B bf16 | ~7 GB | 80 KB | 32,768 | 256 |
| 8B bf16 | ~18 GB | 160 KB | 32,768 | 128 |
| 8B FP8 | ~9 GB | 160 KB | 32,768 | 128 |
| 30B bf16 | ~58 GB | 256 KB | 16,384 | 32 |
| 30B FP8 | ~30 GB | 256 KB | 32,768 | 64 |

The vLLM flags common to every variant:

- `--reasoning-parser granite_thinking_parser` with IBM's plugin
- `--tool-call-parser qwen3_coder --enable-auto-tool-choice`
- `--exclude-tools-when-tool-choice-none`
- `--enable-prefix-caching`
- `VLLM_USE_FLASHINFER_SAMPLER=0`

## Findings and fixes

| # | Finding | Fix (in this repo) |
|---|---|---|
| 1 | `--default-chat-template-kwargs '{"enable_thinking": false}'` changes the prompt but not the reasoning parser. Plain requests returned an empty `content`, with the answer in `reasoning_content` (5/17 core checks). | Removed. Thinking stays on by default; requests turn it off with `chat_template_kwargs`. |
| 2 | With `tool_choice="none"`, Granite still wrote `<tool_call>` markup into `content`, because vLLM keeps the tools in the prompt. | `--exclude-tools-when-tool-choice-none`; the validation check now fails on markup. |
| 3 | Load tests that repeat the same prompt hit the prefix cache, so a 2K-token prompt showed 0.06 s TTFT. | A unique prefix per request. Measured TTFT at 64 users rose to 2.6 s (3B). |
| 4 | vLLM's FP8 weight-only kernel reads the GPU's max memory clock through NVML. Serverless notebook A10s are virtual GPUs (`A10-24Q`) that don't expose it, so FP8 can't be smoke-tested there. | The local smoke test is skipped only on that NVML error. The A100 endpoints are unaffected. |
| 5 | FEVM catalog ownership through the workspace-admins group wasn't enough inside the job (`PERMISSION_DENIED` on `USE CATALOG`). | Grant the user directly. The notebook now checks permissions before downloading. |
| 6 | UC model tag keys reject `.`, and endpoint tag values must be non-empty. | `loadtest_*` / `openai_compat_*` keys; empty tags are omitted. |
| 7 | Reading `MODEL_CARD.md` from the version's `abfss://` path needs cloud credentials. | `models:/<name>/<version>/artifacts/MODEL_CARD.md` (4 KB, UC-issued credentials). |
| 8 | Serverless retried failed jobs automatically, and a second run raced the first on the same endpoint (`ResourceConflict`). | `max_retries: 0` for test jobs; `serve()` waits for in-progress updates. |
| 9 | H100 serverless notebook capacity never became available during the test. | Used an A10 notebook. Serving GPU capacity wasn't an issue. |
| 10 | `system.serving.served_entities` lagged new endpoints by hours, so joins from `endpoint_usage` to it dropped their traffic. | Dashboard `LEFT JOIN` + fallback to `served_entity:<id>`; the inference table logs `served_entity_id` for mapping. |
| 11 | `usage_context` is removed from inference-table request bodies. | Attribute apps from `system.serving.endpoint_usage.usage_context`. |

## Cost and usage attribution

- **Scale-to-zero** is on by default; cold-start DBUs are billed on `..._LAUNCH_...` SKUs.
- **Endpoint tags** (`project`, `model_size`, `precision`, `uc_model_version`, `gpu`, `env`, `owner`, optional
  `cost_center`) land in `system.billing.usage.custom_tags`. An optional serverless usage policy adds account-level
  attribution tags; see [`COST_AND_GOVERNANCE.md`](COST_AND_GOVERNANCE.md).
- **Who pays vs who calls.** For Model Serving, billing records only the endpoint creator
  (`identity_metadata.created_by`), not the caller. Unity Gateway can't front custom model endpoints: its
  destinations are pay-per-token, provisioned throughput, and external models. Per-caller attribution therefore
  comes from the legacy per-endpoint AI Gateway: **usage tracking** (`system.serving.endpoint_usage`:
  requester, tokens, and the caller-set `usage_context`) and **inference tables** (full payloads).
  The test on the 8B endpoints:
  - `put-ai-gateway` with usage tracking and inference tables was **accepted** on both custom LLM endpoints.
  - Both inference tables were created in UC.
  - Requests carrying `usage_context` were accepted.
  - **`system.serving.endpoint_usage` works for custom LLM endpoints.** It recorded every request (256 for the 8B
    FP8, 236 for the 8B bf16). Each row has the `requester`, the caller-set `usage_context` (all four test apps
    attributed), `request_streaming`, input and output tokens (streamed too), and the status code.
  - **Inference tables** (`<prefix>_payload`) logged the same requests with full request and response JSON and the
    `requester`. `usage_context` is **removed** from the logged request, so attribute apps from `endpoint_usage`.
    Streamed responses are logged as chunks, so take token counts from `endpoint_usage` too.
  - **Lag:** rows appeared in both tables within ~10 minutes of the requests. But **`system.serving.served_entities`
    (endpoint name ↔ served-entity ID) lagged by hours**: its latest snapshot predated the 8B endpoints. A query
    that inner-joins to it silently drops a new endpoint's traffic. The dashboard falls back to the served-entity ID.
  - **The gap that remains:** billing (dollars) is per endpoint, and usage (tokens, requester, app) is per request.
    Per-caller dollars for a dedicated endpoint are an **allocation**: the endpoint's hourly cost split by each
    caller's share of tokens. They aren't billed directly.
- **Dashboard.** [`dashboards/serverless_ai_spend.lvdash.json`](dashboards/serverless_ai_spend.lvdash.json) is a
  general serverless and AI spend dashboard built on system tables. It filters by date, workspace, domain,
  category, usage policy, billed identity, `project` / `env` / `cost_center` tags, endpoint, and requester, and has
  three pages: spend, tokens and users, and dedicated-endpoint unit economics.

## Full load-test tables

#### 3B bf16

| workload | users | out tok/s | TTFT p50 / p95 | ITL p50 | e2e p50 / p95 | errors |
|---|---|---|---|---|---|---|
| chat | 1 | 141 | 0.06 / 0.13 s | 6.9 ms | 1.79 / 1.87 s | 0 |
| chat | 4 | 505 | 0.06 / 0.09 s | 7.7 ms | 2.01 / 2.03 s | 0 |
| chat | 16 | 1,439 | 0.11 / 2.81 s | 8.1 ms | 2.16 / 4.85 s | 0 |
| chat | 32 | 3,658 | 0.22 / 0.28 s | 7.9 ms | 2.21 / 2.25 s | 0 |
| chat | 64 | 5,974 | 0.40 / 0.48 s | 9.1 ms | 2.71 / 2.72 s | 0 |
| rag_2k | 1 | 134 | 0.12 / 0.13 s | 7.0 ms | 1.89 / 1.91 s | 0 |
| rag_2k | 4 | 436 | 0.22 / 0.30 s | 8.3 ms | 2.33 / 2.35 s | 0 |
| rag_2k | 16 | 1,178 | 0.60 / 0.99 s | 11.2 ms | 3.43 / 3.78 s | 0 |
| rag_2k | 32 | 1,581 | 0.86 / 2.15 s | 16.6 ms | 5.05 / 6.34 s | 0 |
| rag_2k | 64 | 1,861 | 2.56 / 4.95 s | 23.3 ms | 8.50 / 8.72 s | 0 |

#### 8B bf16

| workload | users | out tok/s | TTFT p50 / p95 | ITL p50 | e2e p50 / p95 | errors |
|---|---|---|---|---|---|---|
| chat | 1 | 77 | 0.07 / 0.10 s | 12.6 ms | 3.29 / 3.32 s | 0 |
| chat | 4 | 300 | 0.08 / 0.12 s | 13.0 ms | 3.40 / 3.44 s | 0 |
| chat | 16 | 950 | 0.18 / 1.50 s | 13.8 ms | 3.63 / 6.27 s | 0 |
| chat | 32 | 2,007 | 0.38 / 0.43 s | 14.5 ms | 4.05 / 4.09 s | 0 |
| chat | 64 | 3,384 | 0.57 / 0.83 s | 16.5 ms | 4.79 / 4.81 s | 0 |
| rag_2k | 1 | 73 | 0.20 / 0.24 s | 12.9 ms | 3.49 / 3.52 s | 0 |
| rag_2k | 4 | 249 | 0.44 / 0.61 s | 14.4 ms | 4.10 / 4.13 s | 0 |
| rag_2k | 16 | 639 | 1.19 / 2.07 s | 20.4 ms | 6.37 / 7.26 s | 0 |
| rag_2k | 32 | 810 | 1.10 / 4.45 s | 34.8 ms | 9.95 / 13.38 s | 0 |
| rag_2k | 64 | 958 | 5.17 / 9.94 s | 44.9 ms | 16.64 / 17.04 s | 0 |

#### 8B FP8

| workload | users | out tok/s | TTFT p50 / p95 | ITL p50 | e2e p50 / p95 | errors |
|---|---|---|---|---|---|---|
| chat | 1 | 119 | 0.07 / 0.13 s | 8.1 ms | 2.13 / 2.19 s | 0 |
| chat | 4 | 447 | 0.08 / 0.12 s | 8.7 ms | 2.28 / 2.31 s | 0 |
| chat | 16 | 1,286 | 0.22 / 1.53 s | 9.3 ms | 2.51 / 5.17 s | 0 |
| chat | 32 | 2,659 | 0.37 / 0.47 s | 10.6 ms | 3.05 / 3.10 s | 0 |
| chat | 64 | 3,787 | 0.63 / 0.88 s | 14.3 ms | 4.29 / 4.30 s | 0 |
| rag_2k | 1 | 110 | 0.21 / 0.24 s | 8.3 ms | 2.33 / 2.36 s | 0 |
| rag_2k | 4 | 338 | 0.46 / 0.67 s | 10.1 ms | 3.02 / 3.05 s | 0 |
| rag_2k | 16 | 747 | 1.38 / 2.21 s | 16.0 ms | 5.46 / 6.19 s | 0 |
| rag_2k | 32 | 864 | 1.28 / 4.78 s | 31.8 ms | 9.34 / 12.96 s | 0 |
| rag_2k | 64 | 958 | 5.53 / 10.66 s | 44.0 ms | 16.74 / 17.05 s | 0 |

#### 30B bf16

| workload | users | out tok/s | TTFT p50 / p95 | ITL p50 | e2e p50 / p95 | errors |
|---|---|---|---|---|---|---|
| chat | 1 | 26 | 0.12 / 0.17 s | 38.6 ms | 9.96 / 10.02 s | 0 |
| chat | 4 | 98 | 0.21 / 0.24 s | 40.3 ms | 10.48 / 10.51 s | 0 |
| chat | 16 | 340 | 0.63 / 2.88 s | 42.6 ms | 11.49 / 13.71 s | 0 |
| chat | 32 | 665 | 0.73 / 1.26 s | 45.3 ms | 12.27 / 12.34 s | 0 |
| chat | 64 | 665 | 6.85 / 13.50 s | 44.9 ms | 18.49 / 24.58 s | 0 |
| rag_2k | 1 | 24 | 0.57 / 0.64 s | 39.0 ms | 10.51 / 10.58 s | 0 |
| rag_2k | 4 | 81 | 1.38 / 2.02 s | 44.0 ms | 12.58 / 12.62 s | 0 |
| rag_2k | 16 | 208 | 2.31 / 6.80 s | 67.7 ms | 19.55 / 23.91 s | 0 |
| rag_2k | 32 | 277 | 2.99 / 14.48 s | 101.9 ms | 28.94 / 40.64 s | 0 |
| rag_2k | 64 | 276 | 22.68 / 43.87 s | 107.2 ms | 50.89 / 59.06 s | 0 |

#### 30B FP8

| workload | users | out tok/s | TTFT p50 / p95 | ITL p50 | e2e p50 / p95 | errors |
|---|---|---|---|---|---|---|
| chat | 1 | 44 | 0.11 / 0.16 s | 22.2 ms | 5.76 / 5.81 s | 0 |
| chat | 4 | 169 | 0.18 / 0.23 s | 23.1 ms | 6.05 / 6.09 s | 0 |
| chat | 16 | 554 | 0.62 / 2.93 s | 24.3 ms | 6.81 / 9.08 s | 0 |
| chat | 32 | 945 | 0.99 / 1.36 s | 30.2 ms | 8.63 / 8.72 s | 0 |
| chat | 64 | 1,331 | 1.83 / 2.58 s | 40.8 ms | 12.24 / 12.29 s | 0 |
| rag_2k | 1 | 40 | 0.60 / 0.64 s | 22.5 ms | 6.34 / 6.38 s | 0 |
| rag_2k | 4 | 123 | 1.47 / 2.16 s | 26.7 ms | 8.25 / 8.29 s | 0 |
| rag_2k | 16 | 262 | 3.06 / 7.26 s | 49.5 ms | 15.52 / 19.73 s | 0 |
| rag_2k | 32 | 303 | 3.17 / 15.49 s | 93.9 ms | 26.55 / 39.49 s | 0 |
| rag_2k | 64 | 333 | 17.86 / 33.84 s | 119.2 ms | 48.14 / 48.91 s | 0 |

## Not covered

- **Accuracy.** Benchmark scores in the model cards are IBM's. FP8 accuracy wasn't measured.
- **Speculative decoding, FP8 KV cache, and `--max-num-batched-tokens` tuning** weren't tried.
- **Multiple replicas.** All endpoints ran one replica (`workload_size=Small`).
- **H100 (AWS `GPU_XLARGE`)** wasn't tested.
