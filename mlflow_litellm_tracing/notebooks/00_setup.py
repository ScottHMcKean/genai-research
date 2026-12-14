# Databricks notebook source
# MAGIC %md
# MAGIC # 00 · Setup
# MAGIC
# MAGIC Run once before the first load, and again whenever `data/price_overrides.csv` changes or you
# MAGIC upgrade LiteLLM. Every step is safe to rerun.
# MAGIC
# MAGIC | Step | Creates |
# MAGIC |---|---|
# MAGIC | 1 · Bind the experiment | MLflow experiment bound to `<catalog>.<schema>.<trace_prefix>`; MLflow creates `<prefix>_otel_spans`, `<prefix>_otel_annotations` (+ logs, metrics, views) |
# MAGIC | 2 · Model prices | `litellm_model_price_changes` (append-only log) and `litellm_model_prices_scd2` (view), seeded from LiteLLM's price map and `data/price_overrides.csv` |
# MAGIC | 3 · Mapping views | `litellm_source`, `litellm_mlflow_calls`, `litellm_mlflow_spans`, `litellm_mlflow_annotations` |
# MAGIC
# MAGIC Use a `trace_prefix` nothing else writes to (not the OTel collector's tables).

# COMMAND ----------

# MAGIC %pip install -q "mlflow[databricks]>=3.18" "litellm>=1.105"

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import os
from importlib.metadata import version

import litellm
import mlflow
import pandas as pd
from databricks.sdk import WorkspaceClient
from mlflow.entities.trace_location import UnityCatalog

from common import DATA_DIR, get_params, run_sql_file

p = get_params(dbutils)
FQ = f"{p['catalog']}.{p['schema']}"

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1 · Bind the MLflow experiment to Unity Catalog
# MAGIC
# MAGIC Binding makes MLflow create the trace tables the load writes to and the views the Traces UI
# MAGIC reads. An existing experiment and its tables are reused.

# COMMAND ----------

if p["warehouse_id"]:
    os.environ["MLFLOW_TRACING_SQL_WAREHOUSE_ID"] = p["warehouse_id"]
WorkspaceClient().workspace.mkdirs(p["experiment_path"].rsplit("/", 1)[0])  # set_experiment won't

mlflow.set_tracking_uri("databricks")
exp = mlflow.set_experiment(
    experiment_name=p["experiment_path"],
    trace_location=UnityCatalog(catalog_name=p["catalog"], schema_name=p["schema"],
                                table_prefix=p["trace_prefix"]),
)
print(f"experiment {exp.experiment_id}: {p['experiment_path']}")
for k, v in sorted(exp.tags.items()):
    if k.startswith("mlflow.experiment.databricksTrace"):
        print(f"  {k.removeprefix('mlflow.experiment.databricksTrace'):24} {v}")
for suffix in ("_otel_spans", "_otel_annotations"):
    assert spark.catalog.tableExists(f"{FQ}.{p['trace_prefix']}{suffix}"), f"missing {p['trace_prefix']}{suffix}"

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2 · Model prices (SCD Type 2, insert-only)
# MAGIC
# MAGIC The load prices each call **as of its `start_time`**. Prices only ever get inserted:
# MAGIC
# MAGIC - **LiteLLM's price map** (`litellm.model_cost`) as `source = 'litellm'`, priority 10. A row is
# MAGIC   added for a new model (valid for all history) or a changed price (valid from now).
# MAGIC - **`data/price_overrides.csv`** (contract and custom-model prices) with its own `effective_from`
# MAGIC   and priority (100 beats LiteLLM). Rows already in the log are skipped.
# MAGIC
# MAGIC To change a price, add a CSV row with a new `effective_from` and rerun this notebook. Calls
# MAGIC already loaded keep their price; calls loaded afterwards use the new one.

# COMMAND ----------

run_sql_file(spark, "model_prices.sql", p)

PRICE_SCHEMA = ("provider STRING, model STRING, input_cost_per_token DOUBLE, output_cost_per_token DOUBLE, "
                "cache_read_input_cost_per_token DOUBLE, cache_creation_input_cost_per_token DOUBLE, note STRING")
rows = []
for key, info in litellm.model_cost.items():
    provider = info.get("litellm_provider")
    if not provider or info.get("input_cost_per_token") is None:
        continue
    model = key[len(provider) + 1:] if key.lower().startswith(provider.lower() + "/") else key
    rows.append((provider, model, info.get("input_cost_per_token"), info.get("output_cost_per_token"),
                 info.get("cache_read_input_token_cost"), info.get("cache_creation_input_token_cost"),
                 f"litellm {version('litellm')} key {key}"))
spark.createDataFrame(rows, PRICE_SCHEMA).createOrReplaceTempView("litellm_price_map")

before = spark.table(f"{FQ}.litellm_model_price_changes").count()
spark.sql(f"""
INSERT INTO {FQ}.litellm_model_price_changes
SELECT n.provider, n.model, n.input_cost_per_token, n.output_cost_per_token,
       n.cache_read_input_cost_per_token, n.cache_creation_input_cost_per_token,
       'USD', 'litellm', 10,
       IF(cur.model IS NULL, TIMESTAMP '2000-01-01', current_timestamp()),   -- new model: all history
       current_timestamp(), n.note
FROM (SELECT * FROM litellm_price_map
      QUALIFY row_number() OVER (PARTITION BY lower(provider), lower(model) ORDER BY note) = 1) n
LEFT JOIN (SELECT * FROM {FQ}.litellm_model_prices_scd2 WHERE source = 'litellm' AND is_current) cur
  ON cur.provider = lower(n.provider) AND cur.model = lower(n.model)
WHERE cur.model IS NULL
   OR NOT (cur.input_cost_per_token <=> n.input_cost_per_token
       AND cur.output_cost_per_token <=> n.output_cost_per_token
       AND cur.cache_read_input_cost_per_token <=> n.cache_read_input_cost_per_token
       AND cur.cache_creation_input_cost_per_token <=> n.cache_creation_input_cost_per_token)
""")
print(f"LiteLLM {version('litellm')}: {len(rows)} priced models, "
      f"+{spark.table(f'{FQ}.litellm_model_price_changes').count() - before} new or changed")

ov = pd.read_csv(DATA_DIR / "price_overrides.csv", dtype=str, keep_default_na=False).replace({"": None})
spark.createDataFrame(ov.to_dict("records"),
                      "provider STRING, model STRING, input_cost_per_token STRING, output_cost_per_token STRING, "
                      "cache_read_input_cost_per_token STRING, cache_creation_input_cost_per_token STRING, "
                      "currency STRING, source STRING, priority STRING, effective_from STRING, note STRING"
                      ).createOrReplaceTempView("price_overrides")
before = spark.table(f"{FQ}.litellm_model_price_changes").count()
spark.sql(f"""
INSERT INTO {FQ}.litellm_model_price_changes
SELECT o.provider, o.model,
       CAST(o.input_cost_per_token AS DOUBLE), CAST(o.output_cost_per_token AS DOUBLE),
       CAST(o.cache_read_input_cost_per_token AS DOUBLE), CAST(o.cache_creation_input_cost_per_token AS DOUBLE),
       coalesce(o.currency, 'USD'), o.source, CAST(o.priority AS INT),
       CAST(o.effective_from AS TIMESTAMP), current_timestamp(), o.note
FROM price_overrides o
WHERE NOT EXISTS (
  SELECT 1 FROM {FQ}.litellm_model_price_changes c
  WHERE c.provider = o.provider AND c.model = o.model AND c.source = o.source
    AND c.effective_from = CAST(o.effective_from AS TIMESTAMP))
""")
print(f"price_overrides.csv: {len(ov)} rows, +{spark.table(f'{FQ}.litellm_model_price_changes').count() - before} new")

display(spark.sql(f"""
  SELECT source, priority, count(*) AS price_rows, count_if(is_current) AS current_rows, max(valid_from) AS latest_change
  FROM {FQ}.litellm_model_prices_scd2 GROUP BY ALL ORDER BY priority DESC"""))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3 · Mapping views
# MAGIC
# MAGIC Views only, nothing is copied here. The load reads `litellm_mlflow_spans` and
# MAGIC `litellm_mlflow_annotations`.
# MAGIC
# MAGIC | View | One row per | What |
# MAGIC |---|---|---|
# MAGIC | `litellm_source` | LiteLLM call | the `source_table` parameter |
# MAGIC | `litellm_mlflow_calls` | LiteLLM call | ids, user/session, price AS OF `start_time`, cost, tags |
# MAGIC | `litellm_mlflow_spans` | MLflow span | rows shaped like `<prefix>_otel_spans` |
# MAGIC | `litellm_mlflow_annotations` | trace metadata or tag | rows shaped like `<prefix>_otel_annotations` |

# COMMAND ----------

run_sql_file(spark, "mapping_views.sql", p)

display(spark.sql(f"""
  SELECT cost_source, p_source AS price_source, custom_llm_provider AS provider, model_group, model,
         count(*) AS calls, round(sum(total_cost), 6) AS cost_usd, round(sum(response_cost), 6) AS litellm_list_usd
  FROM {FQ}.litellm_mlflow_calls GROUP BY ALL ORDER BY calls DESC"""))
