# Report: IBM Granite 4.2 on Databricks custom LLM serving (A100)

> Writing standard: the text in this report follows ASD-STE100 Simplified Technical English.

| Item | Value |
|---|---|
| Date | 2026-11-30 to 2026-12-01 |
| Cloud and region | Azure Databricks, `eastus2` |
| Serving GPU | 1x A100 80 GB (`GPU_LARGE`) for each endpoint |
| Software | vLLM 0.28.0, express deployment (`env_pack`), MLflow 3.13, Unity Catalog |

## Summary

1. All five model variants operate on one A100. This includes the 30B in bf16.
   There were zero errors at 1 to 64 concurrent users.
2. The 30B in bf16 fits on one A100, but the free memory is small.
   The weights use approximately 55 GiB. This leaves approximately 15 GiB for the KV cache.
   Throughput does not increase above 32 concurrent requests. The context limit is 16K tokens.
3. On the A100, use IBM's FP8 checkpoints for the larger models.
   The A100 has no FP8 tensor cores. vLLM keeps the weights in FP8 and calculates in bf16.
   This decreases the weight memory and the data that the GPU reads for each token by 50%.

   | Model | Speed for one user | Chat throughput at peak | Context |
   |---|---|---|---|
   | 30B FP8 compared to bf16 | 1.7 times faster | 2 times higher | 32K, not 16K |
   | 8B FP8 compared to bf16 | 1.55 times faster | 12% higher | No change |

   IBM does not publish accuracy scores for FP8. This test did not measure accuracy.
4. FP8 does not make long prompts faster. The prefill calculation limits the speed.
   At 2K-token prompts and 64 users, the 8B gives approximately 960 tokens/s in each precision.
   The 30B gives approximately 300 tokens/s.
   For traffic with long prompts, add replicas or use a faster GPU.
5. All five variants pass the 18 core checks in `02_validate_endpoint.py`.
   The checks include schemas, streaming, parameters, JSON output, and tool calls.
   Only the 30B makes parallel tool calls. The 3B and 8B make zero or one call when the prompt asks for two.
6. Each endpoint costs $5.14 per hour at list price (73.4 DBU per hour on Azure).
   The cost does not change with traffic. Thus, the cost per token changes with use:

   | Model | $ per 1M output tokens, full batches | $ per 1M output tokens, one user |
   |---|---|---|
   | 3B | $0.24 | $10 |
   | 30B FP8 | $1.07 | $32 |

## Results

The load test used `loadtest.py` with these settings:

- Closed loop, 64 requests for each concurrency level.
- 256 streamed output tokens for each request. Thinking off.
- A unique prompt prefix for each request. Thus, no prefix-cache hits.
- `chat`: approximately 150 prompt tokens. `rag_2k`: approximately 2K prompt tokens.
- $ per 1M output tokens = $5.14 per hour ÷ (output tokens per second × 3600) × 10⁶.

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

All variants use these vLLM settings:

- `--reasoning-parser granite_thinking_parser` with IBM's plugin
- `--tool-call-parser qwen3_coder --enable-auto-tool-choice`
- `--exclude-tools-when-tool-choice-none`
- `--enable-prefix-caching`
- `VLLM_USE_FLASHINFER_SAMPLER=0`

## Findings and fixes

| # | Finding | Fix in this folder |
|---|---|---|
| 1 | `--default-chat-template-kwargs '{"enable_thinking": false}'` changes the prompt, but not the reasoning parser. Plain requests gave an empty `content`. The answer was in `reasoning_content`. Only 5 of 17 core checks passed. | Do not use this flag. Thinking stays on by default. Each request turns it off with `chat_template_kwargs`. |
| 2 | With `tool_choice="none"`, Granite wrote `<tool_call>` text into `content`. vLLM keeps the tools in the prompt. | Add `--exclude-tools-when-tool-choice-none`. The check fails if `content` has tool-call text. |
| 3 | The load test sent the same prompt each time. The prefix cache answered, so a 2K-token prompt showed 0.06 s TTFT. | Add a unique prefix to each prompt. The 3B TTFT at 64 users then increased to 2.6 s. |
| 4 | vLLM's FP8 kernel reads the GPU memory clock through NVML. Serverless notebook A10s are virtual GPUs (`A10-24Q`). They do not supply this value. | Skip the local test only for this NVML error. The A100 endpoints are not affected. |
| 5 | The job could not use the catalog through workspace-admins group ownership (`PERMISSION_DENIED` on `USE CATALOG`). | Grant the privileges directly to the user. The notebook checks permissions before the download. |
| 6 | UC model tag keys do not accept `.`. Endpoint tag values must not be empty. | Use `loadtest_*` and `openai_compat_*` keys. Do not send empty tags. |
| 7 | The `abfss://` path of the model version needs cloud credentials. | Read `models:/<name>/<version>/artifacts/MODEL_CARD.md`. UC supplies the credentials. |
| 8 | Serverless jobs did automatic retries. A second run then tried to update the same endpoint (`ResourceConflict`). | Set `max_retries` to 0 for test jobs. `serve()` waits for the current update to stop. |
| 9 | No H100 serverless notebook capacity was available during the test. | Use an A10 notebook. The serving GPUs had no capacity problem. |
| 10 | `system.serving.served_entities` showed new endpoints hours late. An inner join from `endpoint_usage` removed their traffic. | Use a `LEFT JOIN`. Show `served_entity:<id>` when the name is not available. |
| 11 | Inference tables remove `usage_context` from the request body. | Get the application name from `system.serving.endpoint_usage.usage_context`. |

## Cost and usage attribution

- Scale-to-zero is on by default. Cold-start DBUs use the `..._LAUNCH_...` SKUs.
- Endpoint tags go into `system.billing.usage.custom_tags`. A serverless usage policy can add more tags.
  Refer to [`COST_AND_GOVERNANCE.md`](COST_AND_GOVERNANCE.md).
- Model Serving billing shows the endpoint creator (`identity_metadata.created_by`). It does not show the caller.
- Unity Gateway does not support custom model endpoints as destinations.
  Its destinations are pay-per-token models, provisioned throughput models, and external models.
- For custom endpoints, the AI Gateway settings on the endpoint give data for each caller.
  The test on the 8B endpoints gave these results:
  1. `put-ai-gateway` with usage tracking and inference tables worked on both custom LLM endpoints.
  2. `system.serving.endpoint_usage` recorded all requests: 256 for the 8B FP8 and 236 for the 8B bf16.
     Each row has the requester, the `usage_context` from the caller, the streaming flag, the tokens, and the status code.
     All four test application names were recorded.
  3. The inference tables (`<prefix>_payload`) recorded the same requests with the full request and response JSON.
     They do not keep `usage_context`. They store streamed responses as chunks.
     Thus, get application names and token counts from `endpoint_usage`.
  4. Rows arrived in both tables in approximately 10 minutes.
     `system.serving.served_entities` was hours late. The dashboard shows the served entity ID until the name is available.
  5. Billing gives the cost for each endpoint. Usage tracking gives the tokens for each request.
     To get the cost for each caller, divide the endpoint cost by the token share of each caller.
- [`dashboards/serverless_ai_spend.lvdash.json`](dashboards/serverless_ai_spend.lvdash.json) shows all serverless and AI spend.
  It filters by date, workspace, domain, category, usage policy, billed identity, tags, endpoint, and requester.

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

- Accuracy. The model card scores come from IBM. This test did not measure FP8 accuracy.
- Speculative decoding, FP8 KV cache, and `--max-num-batched-tokens` tuning.
- More than one replica. All endpoints used one replica (`workload_size=Small`).
- H100 serving on AWS (`GPU_XLARGE`).
- A Hugging Face mirror (for example, Artifactory) with the `hf_endpoint` widget.
