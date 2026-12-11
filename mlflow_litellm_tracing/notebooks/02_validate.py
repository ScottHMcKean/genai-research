# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Validate
# MAGIC
# MAGIC Runs after every load (second task of the job), or on its own. Fails if a hard check fails.
# MAGIC
# MAGIC | Check | Fails the run? |
# MAGIC |---|---|
# MAGIC | Every source call in the lookback window has a span | yes |
# MAGIC | No duplicate spans or annotations | yes |
# MAGIC | Every loaded trace has its METADATA annotation | yes |
# MAGIC | MLflow search returns traces | yes |
# MAGIC | Calls with tokens but no price (add them to `data/price_overrides.csv`, rerun setup) | warning |

# COMMAND ----------

# MAGIC %pip install -q "mlflow[databricks]>=3.18"

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import os

import mlflow

from common import get_params

p = get_params(dbutils)
FQ = f"{p['catalog']}.{p['schema']}"
T = f"{FQ}.{p['trace_prefix']}"
days = int(p["lookback_days"])
failures = []


def one(sql: str):
    return spark.sql(sql).collect()[0][0]


checks = {
    "source calls without a span": f"""
        SELECT count(*) FROM {FQ}.litellm_mlflow_calls c
        LEFT ANTI JOIN {T}_otel_spans s ON s.trace_id = c.mlflow_trace_id
        WHERE c.start_time > current_timestamp() - INTERVAL {days} DAYS""",
    "duplicate spans": f"SELECT count(*) - count(DISTINCT trace_id, span_id) FROM {T}_otel_spans",
    "duplicate annotations": f"SELECT count(*) - count(DISTINCT annotation_id) FROM {T}_otel_annotations",
    "traces without METADATA": f"""
        SELECT count(DISTINCT s.trace_id) FROM {T}_otel_spans s
        LEFT ANTI JOIN (SELECT target_id FROM {T}_otel_annotations WHERE annotation_type = 'METADATA') a
          ON a.target_id = s.trace_id
        WHERE s.service_name = 'litellm'""",
}
for name, sql in checks.items():
    value = one(sql)
    print(f"{'OK  ' if value == 0 else 'FAIL'} {name}: {value}")
    if value:
        failures.append(name)

# COMMAND ----------

if p["warehouse_id"]:
    os.environ["MLFLOW_TRACING_SQL_WAREHOUSE_ID"] = p["warehouse_id"]
mlflow.set_tracking_uri("databricks")
exp = mlflow.get_experiment_by_name(p["experiment_path"])
traces = mlflow.search_traces(locations=[exp.experiment_id], max_results=5, return_type="list") if exp else []
print(f"{'OK  ' if traces else 'FAIL'} MLflow search returned {len(traces)} traces (max 5)")
if not traces:
    failures.append("MLflow search returned nothing")
for t in traces:
    md = t.info.trace_metadata
    print(f"     {t.info.trace_id[-12:]}  {str(t.info.state):5}  user={md.get('mlflow.trace.user')}  "
          f"cost={md.get('litellm.cost_usd')} ({md.get('litellm.cost_source')})  "
          f"request={str(t.info.request_preview)[:50]!r}")

# COMMAND ----------

unpriced = spark.sql(f"""
  SELECT custom_llm_provider AS provider, model, model_group, count(*) AS calls, sum(total_tokens) AS tokens
  FROM {FQ}.litellm_mlflow_calls
  WHERE cost_source = 'none' AND coalesce(total_tokens, 0) > 0
    AND start_time > current_timestamp() - INTERVAL {days} DAYS
  GROUP BY ALL ORDER BY tokens DESC""")
n = unpriced.count()
print(f"{'OK  ' if n == 0 else 'WARN'} models with tokens but no price: {n}"
      + ("  -> add rows to data/price_overrides.csv and rerun 00_setup" if n else ""))
if n:
    display(unpriced)

# COMMAND ----------

assert not failures, f"validation failed: {failures}"
print("all checks passed")
