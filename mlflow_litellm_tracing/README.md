# LiteLLM traces → MLflow experiment

Loads the trace table LiteLLM writes through Zerobus (`litellm_traces`, 41 columns) into an
**MLflow experiment backed by Unity Catalog**, so LiteLLM gateway traffic shows up in the MLflow
Traces UI, search, user and session views, and evaluation. Every call is priced **as of its start
time** from a Type 2 slowly changing dimension (SCD2) price table.

Built for an enterprise LiteLLM gateway on Azure Databricks. Tested on the shm-shed workspace
with real LiteLLM Zerobus rows from mocked calls.

## Two paths to get LiteLLM traces into Databricks

| | Path 1: Zerobus → Delta table | Path 2: OTEL → MLflow traces in UC |
|---|---|---|
| How it works | The LiteLLM Zerobus callback pushes each call into one flat `litellm_traces` Delta table | LiteLLM exports OTEL spans; MLflow stores them in UC tables linked to one MLflow experiment (Zerobus still does the transport) |
| What you get | Tokens, cost, model, team, user and request/response per call, ready for SQL | Everything in Path 1, plus the MLflow trace UI, token and cost views, and evaluation datasets |
| Best for | FinOps reporting and chargeback | Troubleshooting agents and running evaluations |
| Docs | [LiteLLM Zerobus](https://docs.litellm.ai/docs/observability/zerobus) | [Store OpenTelemetry traces in Unity Catalog](https://learn.microsoft.com/en-us/azure/databricks/mlflow3/genai/tracing/trace-unity-catalog) (third-party OTEL client) |

**Where this repo fits.** It builds Path 2's MLflow experiment *from* Path 1's table, so one
LiteLLM callback (Zerobus) feeds both. That avoids a problem with LiteLLM's own OTEL spans: they
store prompts and completions under flattened `gen_ai.prompt.N.*` / `gen_ai.completion.N.*` keys
that MLflow does not read, so request and response come out empty in MLflow (with prompts off there
is no content at all), and in proxy mode the root span carries only HTTP attributes. If LiteLLM's
OTEL export is used for Path 2 instead, check those fields in MLflow before relying on it.

### Proposed pattern for the move

1. **Land.** Keep Path 1 as the raw record. One service principal for LiteLLM, using
   [OAuth M2M](https://learn.microsoft.com/en-us/azure/databricks/dev-tools/auth/oauth-m2m) rather
   than a PAT, writes to the locked-down production catalog.
2. **Promote.** Add Path 2 for the central gateway: one MLflow experiment, with only a small group
   allowed to manage it. (This repo's jobs are one way to build it from the Path 1 table.)
3. **Scope.** Give each team access through views or
   [row filters](https://learn.microsoft.com/en-us/azure/databricks/tables/row-and-column-filters)
   on `team_alias` or `api_key_alias`. Do not grant access to the raw tables.
4. **Consume.** FinOps queries cost from the tables instead of the LiteLLM spend API. Teams open
   their own traces in MLflow for troubleshooting and evaluations.
5. **Move Dev → Prod.** Point the production LiteLLM at the same pattern. Ship the infrastructure
   as a [bundle (DAB)](https://learn.microsoft.com/en-us/azure/databricks/dev-tools/bundles/) and
   apply grants with the CLI.

```mermaid
flowchart LR
  apps["Apps / agents"] --> llm["LiteLLM<br/>(Azure VM)"]
  llm -- "Zerobus · service principal (OAuth M2M)" --> uc
  subgraph uc["Unity Catalog · production catalog (locked down)"]
    raw[("raw litellm_traces")]
    mlt[("MLflow trace tables")]
    raw -. "this repo's load job" .-> mlt
  end
  uc --> views["Team-scoped views / row filters<br/>(team_alias, api_key_alias)"]
  views -- "Entra ID: FinOps group" --> fin["FinOps dashboards"]
  views -- "Entra ID: team groups" --> ui["MLflow experiment UI"]
  views -- "Entra ID: team groups" --> ev["Eval datasets"]
```

Reference docs (Azure Databricks):
[Zerobus Ingest overview](https://learn.microsoft.com/en-us/azure/databricks/ingestion/zerobus-overview) ·
[Use Zerobus Ingest](https://learn.microsoft.com/en-us/azure/databricks/ingestion/lakeflow-connect/zerobus-ingest) ·
[Configure OTLP clients to send data to UC](https://learn.microsoft.com/en-us/azure/databricks/ingestion/opentelemetry/configure) ·
[Store OpenTelemetry traces in UC](https://learn.microsoft.com/en-us/azure/databricks/mlflow3/genai/tracing/trace-unity-catalog) ·
[Build MLflow evaluation datasets](https://learn.microsoft.com/en-us/azure/databricks/mlflow3/genai/eval-monitor/build-eval-dataset) ·
[OAuth M2M for service principals](https://learn.microsoft.com/en-us/azure/databricks/dev-tools/auth/oauth-m2m) ·
[Row filters and column masks](https://learn.microsoft.com/en-us/azure/databricks/tables/row-and-column-filters) ·
[Manage privileges in UC](https://learn.microsoft.com/en-us/azure/databricks/data-governance/unity-catalog/manage-privileges/) ·
[Groups](https://learn.microsoft.com/en-us/azure/databricks/admin/users-groups/groups) ·
[Bundles](https://learn.microsoft.com/en-us/azure/databricks/dev-tools/bundles/)

## What's here

```
databricks.yml               bundle: variables + targets (dev = shm-shed, prod = example)
resources/jobs.yml           two jobs: setup (run by hand) and load (scheduled)
notebooks/
  00_setup.py                bind experiment · create + seed price tables · create mapping views
  01_load_traces.py          insert-only load of new calls            ┐ the load job,
  02_validate.py             completeness, duplicates, search, prices ┘ every 15 min
  common.py                  job parameters + runner for the sql/ files
sql/
  model_prices.sql           append-only price log + SCD2 view
  mapping_views.sql          LiteLLM row → MLflow span, trace metadata and tags (priced AS OF)
  load_traces.sql            MERGE … WHEN NOT MATCHED INSERT into the experiment's tables
data/
  price_overrides.csv        contract and custom-model prices (rows in this repo are MOCKS)
```

The logic is plain SQL in `sql/`. The notebooks fill in the job parameters (`${catalog}`, …) and run
each file one statement at a time.

## How it works

```
LiteLLM gateway ──Zerobus──▶ litellm_traces  (one row per LLM call)
                                  │
   00_setup   ── binds experiment to <catalog>.<schema>.<prefix>  (MLflow creates <prefix>_otel_*)
              ── price log ─▶ SCD2 view                           (LiteLLM price map + overrides CSV)
              ── mapping views: call ─▶ span + annotations, price joined AS OF start_time
                                  │
   01_load    ── MERGE new rows into <prefix>_otel_spans / <prefix>_otel_annotations (insert-only)
   02_validate── fail on missing/duplicate traces; warn on unpriced models
                                  │
                                  ▼
                    MLflow Traces UI · search · sessions · evaluation
```

- **One LiteLLM call = one MLflow trace** with one `LLM` span, keyed on `litellm_call_id`.
- **Insert-only.** Each call is loaded and priced once. Reruns never duplicate (deterministic IDs)
  and never reprice; a new price applies only to calls loaded after it.
- **Materialized, not a view.** MLflow only binds to UC managed tables, so the load copies rows into
  the Delta tables MLflow creates. That also keeps SDK traces, assessments and evals working there.

## Run it

```bash
databricks bundle deploy -t dev --profile shm-shed
databricks bundle run litellm_mlflow_setup -t dev --profile shm-shed
databricks bundle run litellm_mlflow_load  -t dev --profile shm-shed --params lookback_days=3650  # first backfill
```

Then unpause the load job's schedule (`pause_status` in `resources/jobs.yml`, or the Jobs UI).
Rerun setup after editing `data/price_overrides.csv` or upgrading LiteLLM.

| Parameter | Meaning |
|---|---|
| `catalog`, `schema` | Where the trace tables, price tables and mapping views live |
| `source_table` | The LiteLLM Zerobus table |
| `trace_prefix` | Table prefix of the MLflow trace location (use one nothing else writes to) |
| `experiment_path` | MLflow experiment the traces appear in |
| `warehouse_id` | SQL warehouse MLflow uses to read UC traces |
| `lookback_days` | Days of source rows each load scans (3 by default) |

### For a production deployment

1. Uncomment the `prod` target in `databricks.yml`; set the host, warehouse, catalog, schema and
   `source_table` (the LiteLLM Zerobus table). Use a **new** `trace_prefix`, not one an OTel collector writes to.
2. Replace the mock rows in `data/price_overrides.csv` with contract rates.
3. Deploy, run setup, run the load once with a large `lookback_days`, check validate, unpause.
4. Set `litellm_settings.request_correlation_in_logs: true` in the proxy config; otherwise
   `session_id` stays empty and there are no MLflow sessions.

The job identity needs `USE CATALOG`, `USE SCHEMA`, `CREATE TABLE` and `CREATE VIEW` on the target
schema, `SELECT` on the source table, and `CAN_USE` on the warehouse.

## What an MLflow trace contains

| In MLflow | From the LiteLLM row |
|---|---|
| Request / response, chat messages, tools | `messages`, `response`, `model_parameters` (the shape LiteLLM's own MLflow callback writes) |
| Token usage, incl. cached tokens | token columns, `usage_object` cache fields |
| Cost (`trace.info.cost`, `mlflow.llm.cost`) | tokens × SCD2 price valid at `start_time`; falls back to LiteLLM's `response_cost` |
| User (UI user view) | `end_user` (the on-behalf-of `user` param), else the key owner; ignores `default_user_id` |
| Session (UI session view) | `session_id` |
| Status, error, stacktrace | `status`, `error_str`, `error_information` |
| Tags | request tags (`k:v`, `User-Agent`, `extra_spend_tag_headers`), `spend_logs_metadata` as `spend.<k>`, `litellm.{model_group, provider, team, key_alias, end_user, status, cost_source, error, retries}` |
| Trace metadata (searchable) | `litellm.*`: team, key, org, project, end user, email, route, user agent, client SDK, deployment, retries, cost and price source; client `requester_metadata` as `litellm.req.<k>` |
| Span attributes | the rest: hidden params, rate-limit headers, guardrails, MCP / prompt / vector-store metadata, latency, time to first token |

Search examples: `metadata.\`mlflow.trace.user\` = 'jane.doe@…'`, `tags.app = 'ops-copilot'`,
`tags.\`spend.ticket\` = 'INC-4821'`, `tags.\`litellm.cost_source\` = 'none'`, `trace.status = 'ERROR'`.

## Costs

`litellm_model_price_changes` is an append-only log (`delta.appendOnly`: no UPDATE or DELETE).
`litellm_model_prices_scd2` adds `valid_from` / `valid_to` / `is_current` per (provider, model,
source). Each call gets the price row valid at its `start_time`, highest priority first:

| Source | Priority | Matches on |
|---|---|---|
| `data/price_overrides.csv` (`contract`, …) | 100 | `provider` + `model`, or `provider = '*'` + `model_group` |
| LiteLLM's public price map (`litellm`) | 10 | `provider` + `model` (provider prefix stripped) |
| LiteLLM's logged `response_cost` | fallback | when no price row matches |

`litellm.cost_source` (`price_table`, `litellm`, `none`) and `litellm.price` on each trace show which
was used; LiteLLM's own figure is kept as `litellm.list_cost_usd`. To change a price, add a CSV row
with a new `effective_from` and rerun setup. Reconcile totals monthly against `system.billing.usage`.

## Tested

On shm-shed (LiteLLM 1.112.2, MLflow 3.18.1), with 14 real Zerobus rows from SDK and proxy calls:
chat, same-session follow-up, tools, streaming, rate-limit error with retries, prompts off, an
FMAPI-style `databricks/` route, and a custom model LiteLLM cannot price.

- Against MLflow's native LiteLLM trace of the same calls: 153 fields equal, 62 filled that native
  leaves empty, 8 differ (the 250-char truncated `traceInputs` / `traceOutputs` previews).
- 11/11 MLflow search filters return the expected counts (status, session, user, request /
  custom-header / spend-metadata tags, price source, unpriced, model group).
- AS OF pricing: a contract price starting between two calls priced the first at list and the
  second at contract; calls already loaded kept their price.

## Known limits

- The 250-char `mlflow.traceInputs` / `traceOutputs` previews sort JSON keys (VARIANT source).
- No streaming chunk events (the Zerobus row does not keep chunks).
- LiteLLM logs each retry as its own failed row, so one client request can be several error traces.
- With prompts off LiteLLM stores `redacted-by-litellm`, which is what the trace shows.
- `requester_metadata.headers` (raw request headers) is deliberately not copied into traces.
