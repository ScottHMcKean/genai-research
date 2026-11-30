# IBM Granite 4.2 on A100 with custom LLM serving

One notebook, [`granite_express_serving.py`](granite_express_serving.py), takes IBM's dense
**Granite 4.2 3B, 8B, and 30B** models from Hugging Face to Databricks Model Serving endpoints on
**1x A100 80 GB**. It documents each model with a versioned model card and load-tests the endpoints.

| Section | What it does |
|---|---|
| **A. Deploy** | Download the weights pinned to a revision SHA. Smoke-test the vLLM command in the notebook. Log the model with that command as its entrypoint, register it to Unity Catalog with express deployment (`env_pack`), and serve it on `GPU_LARGE`. |
| **B. Model card** | Write `MODEL_CARD.md` into the versioned model artifact, then mirror it to the UC model and version descriptions and tags. |
| **C. Load test** | Run an async streaming client over a concurrency sweep (1 to 64) on two prompt shapes. It records TTFT, inter-token latency, end-to-end latency, and output tokens/s, saves them to Delta, and attaches them to each model version. |

## Run it

1. Use **Azure Databricks** in a US region with serverless GPU. A100 (`GPU_LARGE`) is the Azure GPU for
   [custom LLM serving](https://learn.microsoft.com/en-us/azure/databricks/machine-learning/model-serving/serve-custom-llms).
   On AWS, change `WORKLOAD_TYPE` to `GPU_XLARGE` (H100).
2. Turn on the **Custom LLM Serving for Databricks Model Serving** preview.
3. Open the notebook on **AI Runtime** with the **AI v6** environment. That environment ships vLLM 0.24 and
   MLflow 3.13. Use an **H100** notebook to smoke-test all three models. An A10 notebook tests only the
   3B, and the notebook skips the local test for models that don't fit.
4. Set the widgets: `catalog`, `schema`, `models` (pick any of `3b,8b,30b`), then **Run all**.
5. Run the **Clean up** cell when you're done. Each endpoint holds an A100, and scale-to-zero is off.

## Serving settings

| Model | Weights (bf16) | KV cache / token | `max_model_len` | `max_num_seqs` |
|---|---|---|---|---|
| 3B | ~7 GB | 80 KB | 32,768 | 256 |
| 8B | ~18 GB | 160 KB | 32,768 | 128 |
| 30B | ~58 GB | 256 KB | 16,384 | 32 |

The 30B leaves about 15 GB of the 80 GB for KV cache, so its context and batch are capped. All three models
support 128K natively. Raise `max_model_len` only if you can give up concurrency. Reasoning uses IBM's
`granite_thinking_parser.py` plugin from the model repo, and tool calls use the `qwen3_coder` parser.

## Where the model card lives

Unity Catalog has no dedicated model card object, so the card is split by who needs it:

- **`artifacts/MODEL_CARD.md` in the model version.** This copy can't change and is stored with the weights. It
  records the revision SHA, vLLM command, GPU, limits, and IBM's published benchmarks. IBM's own `README.md`
  and `model.sig` ship unchanged in the weights folder next to it.
- **UC descriptions.** The registered model describes the family. Each version description holds the card
  summary plus the latest load-test table. This is what Catalog Explorer and `MlflowClient` show.
- **UC tags.** Structured fields you can filter on: `base_model`, `hf_revision`, `license`, `gpu`,
  `max_model_len`, `validation_status`, and `loadtest.*`.

Load-test results arrive after registration, so they only go into the descriptions and tags. They are
also logged as metrics on the version's MLflow LoggedModel.

## Load-test method

The test is closed loop: each concurrency level keeps N requests in flight for 64 requests. It streams with
`max_tokens=256` and IBM's recommended sampling (`temperature=1.0`, `top_p=0.95`). Thinking is turned off with
`chat_template_kwargs` so output lengths are comparable. Output tokens are counted from streamed chunks, and
vLLM sends about one token per chunk. The endpoint's **Metrics** tab and the export-metrics API (section C4)
show the server-side view.

## Caveats

- Not yet run end to end. The benchmark tables in the model card are copied from IBM, not measured here.
- `chat_template_kwargs` is assumed to pass through the serving proxy to vLLM. If it doesn't, the models
  think by default. The load test still counts reasoning tokens, but the outputs will be longer.
- Custom LLM serving is in Public Preview, and GPU capacity at scale-up isn't guaranteed.
