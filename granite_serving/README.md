# IBM Granite 4.2 on Databricks custom LLM serving (A100)

This folder shows how to serve IBM Granite 4.2 models on Databricks Model Serving.
Each endpoint uses one NVIDIA A100 80 GB GPU.
The example uses vLLM, express deployment, and Unity Catalog (UC).

This folder is self-contained. You do not need other files from this repository.

> Writing standard: this documentation follows ASD-STE100 Simplified Technical English.

## 1. Contents

| File | Purpose |
|---|---|
| [`granite_express_serving.py`](granite_express_serving.py) | Notebook. Deploys the models, writes the model cards, and does a load test. |
| [`02_validate_endpoint.py`](02_validate_endpoint.py) | Notebook. Does a load test and 25 OpenAI compatibility checks on one endpoint. |
| [`03_cost_and_usage.py`](03_cost_and_usage.py) | Notebook. Shows endpoint cost and use from the system tables. |
| [`loadtest.py`](loadtest.py) | Python module. The two notebooks use it for the load test. |
| [`dashboards/`](dashboards/) | AI/BI dashboard for serverless and AI spend, with its SQL and a generator script. |
| [`COST_AND_GOVERNANCE.md`](COST_AND_GOVERNANCE.md) | Scale-to-zero, tags, usage policies, and dashboard guidance. |
| [`REPORT.md`](REPORT.md) | Test results, findings, and fixes. |

## 2. Models

| Key | Hugging Face model | Weights | Precision |
|---|---|---|---|
| `3b` | [`ibm-granite/granite-4.2-3b`](https://huggingface.co/ibm-granite/granite-4.2-3b) | ~7 GB | bf16 |
| `8b` | [`ibm-granite/granite-4.2-8b`](https://huggingface.co/ibm-granite/granite-4.2-8b) | ~18 GB | bf16 |
| `8b-fp8` | [`ibm-granite/granite-4.2-8b-fp8`](https://huggingface.co/ibm-granite/granite-4.2-8b-fp8) | ~9 GB | FP8 weights |
| `30b` | [`ibm-granite/granite-4.2-30b`](https://huggingface.co/ibm-granite/granite-4.2-30b) | ~58 GB | bf16 |
| `30b-fp8` | [`ibm-granite/granite-4.2-30b-fp8`](https://huggingface.co/ibm-granite/granite-4.2-30b-fp8) | ~30 GB | FP8 weights |

All models are dense decoder-only transformers with an Apache 2.0 license.
The A100 has no FP8 tensor cores.
On the A100, vLLM keeps the FP8 weights and does the calculations in bf16.

## 3. Requirements

- An Azure Databricks workspace in a US region with serverless GPU.
  The serving GPU for `GPU_LARGE` on Azure is the A100.
- The **Serverless GPU compute** preview. Turn it on in **Settings > Previews**.
- The **Custom LLM Serving for Databricks Model Serving** preview. Turn it on in **Settings > Previews**.
- The `CREATE MODEL` privilege on the target UC schema.
  Grant this privilege directly to the user that runs the notebook.
- Internet access to Hugging Face, or a Hugging Face mirror. Refer to step 4.6.

NOTE: On AWS, set `WORKLOAD_TYPE` to `GPU_XLARGE` (H100). The test did not use AWS.

NOTE: In the test, a `canadacentral` workspace did not have serverless GPU.
Custom LLM serving needs serverless GPU to log the model.

## 4. Procedure: deploy the models

1. Open `granite_express_serving.py` in the workspace.
2. Attach the notebook to **Serverless GPU** (AI Runtime).
3. In the **Environment** panel, select **Standard**, version **6**.
4. Set these widgets:
   1. Set `catalog` and `schema` to a UC schema that you can write to.
   2. Set `models` to one or more keys from section 2.
   3. Set `env` to `dev` or `prod`.
   4. Optional: set `cost_center` to your cost center code.
   5. Optional: set `usage_policy_id` to a serverless usage policy ID.
   6. Optional: set `hf_endpoint` to the URL of your Hugging Face mirror (for example, an Artifactory remote).
5. Click **Run all**.
6. Make sure that each endpoint shows **Ready** on the **Serving** page.

The first cell installs `vllm==0.28.0`, `transformers==5.17.0`, and `mlflow==3.13.0`.
For each model, the notebook does these steps:

1. It downloads the weights at a fixed Hugging Face revision.
2. It starts vLLM in the notebook and sends one test request, if the model fits on the notebook GPU.
3. It logs the model with the vLLM command as the entrypoint.
4. It registers the model in UC with `env_pack="databricks_model_serving"` (express deployment).
5. It writes the model card and the UC tags.
6. It creates or updates the endpoint.
7. It deletes the local weights.

NOTE: An A10 notebook cannot do the local test for the larger models.
The notebook skips the local test for these models. It still deploys them.

NOTE: Serverless A10 GPUs are virtual GPUs. vLLM's FP8 kernel cannot read the GPU clock on them.
The notebook skips the local test for FP8 models on an A10. The A100 endpoints are not affected.

NOTE: To run the notebook as a job, use `environment_version: "6"` and `compute.hardware_accelerator: GPU_1xA10`.
Set `max_retries` to 0.

NOTE: The `hf_endpoint` widget was not tested with Artifactory.
For Python packages, use the workspace setting **Default package repositories**.
The endpoint does not download packages or weights at run time. Express deployment packages them at registration.

## 5. Procedure: validate an endpoint

1. Open `02_validate_endpoint.py`. Serverless CPU compute is sufficient.
2. Set `endpoint` to the endpoint name.
3. Set `results_table` to a UC table name, or leave it blank.
4. Click **Run all**.
5. Read the result table. All **core** checks must show `PASS`.

The notebook does a load test and 25 checks with the official `openai` Python client.
It writes the result to Delta and to tags on the served UC model version.
The `extra_body` widget turns off thinking for Granite. For other endpoints, set `extra_body` to `{}`.

## 6. Procedure: clean up

CAUTION: Each endpoint bills one A100 while a replica runs.

1. In `granite_express_serving.py`, set `DELETE_ENDPOINTS = True` in the **Clean up** cell.
2. Run the **Clean up** cell.
3. Make sure that the endpoints do not show on the **Serving** page.

The models and their model cards stay in UC.

## 7. Serving settings

| Key | KV cache per token | `max_model_len` | `max_num_seqs` |
|---|---|---|---|
| `3b` | 80 KB | 32,768 | 256 |
| `8b` | 160 KB | 32,768 | 128 |
| `8b-fp8` | 160 KB | 32,768 | 128 |
| `30b` | 256 KB | 16,384 | 32 |
| `30b-fp8` | 256 KB | 32,768 | 64 |

The vLLM command uses these settings for all models:

- `--reasoning-parser granite_thinking_parser`, with IBM's plugin file from the model repository.
- `--tool-call-parser qwen3_coder --enable-auto-tool-choice`.
- `--exclude-tools-when-tool-choice-none`.
- `--enable-prefix-caching`.
- `VLLM_USE_FLASHINFER_SAMPLER=0`.

The 30B in bf16 leaves approximately 15 GB of GPU memory for the KV cache.
For this reason, its context and batch size are smaller.

CAUTION: Do not set `--default-chat-template-kwargs '{"enable_thinking": false}'`.
This flag changes the prompt but not the reasoning parser. The answer then goes into `reasoning_content`, and `content` is empty.
Turn off thinking in each request: `extra_body={"chat_template_kwargs": {"enable_thinking": False}}`.

## 8. Model card

UC has no model card object. The notebook puts the model card in three locations:

| Location | Can change? | Contents |
|---|---|---|
| `artifacts/MODEL_CARD.md` in the model version | No | Revision SHA, vLLM command, GPU, limits, and IBM benchmark scores. |
| UC model and model version descriptions | Yes | Model card summary and the latest load-test table. |
| UC tags on the model and model version | Yes | `base_model`, `hf_revision`, `license`, `gpu`, `max_model_len`, `validation_status`, `loadtest_*`. |

IBM's `README.md` and `model.sig` files stay unchanged in the weights folder.
To read the model card, use `models:/<name>/<version>/artifacts/MODEL_CARD.md`.
Do not use the `abfss://` storage path. That path needs cloud credentials.

## 9. Cost and governance

- Scale-to-zero is on by default. An idle endpoint releases its GPU.
  The next request then waits one or more minutes while the endpoint starts.
- The notebook adds tags to each endpoint. The tags go into `system.billing.usage.custom_tags`.
- Use `03_cost_and_usage.py` to see cost per endpoint, cost per tag, cold-start cost, and cost per 1M tokens.
- Import `dashboards/serverless_ai_spend.lvdash.json` to see all serverless and AI spend.
- Refer to [`COST_AND_GOVERNANCE.md`](COST_AND_GOVERNANCE.md) for the tag standard, usage policies, and the dashboard.

## 10. Results

Each endpoint cost $5.14 per hour at list price on Azure `eastus2`.
All models had zero errors at 1 to 64 concurrent users.

| Key | Output tokens/s, 1 user | Output tokens/s, chat peak | $ per 1M output tokens, peak | Core checks |
|---|---|---|---|---|
| `3b` | 141 | 5,974 | $0.24 | 18 / 18 |
| `8b` | 77 | 3,384 | $0.42 | 18 / 18 |
| `8b-fp8` | 119 | 3,787 | $0.38 | 18 / 18 |
| `30b` | 26 | 665 | $2.15 | 18 / 18 |
| `30b-fp8` | 44 | 1,331 | $1.07 | 18 / 18 |

For the 30B on an A100, use the FP8 checkpoint. It is 1.7 times faster for one user and has 2 times the peak throughput.
For long prompts, FP8 gives no increase in throughput. The prefill step limits the speed.

Refer to [`REPORT.md`](REPORT.md) for all results, the 11 findings, and the fixes.

## 11. Limits

- The benchmark scores in the model cards come from IBM. This test did not measure accuracy.
- IBM does not publish accuracy scores for the FP8 checkpoints.
- Custom LLM serving is in Public Preview.
- GPU capacity is not guaranteed when an endpoint starts or scales up.
