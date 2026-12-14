# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Load traces (the scheduled job)
# MAGIC
# MAGIC Copies new LiteLLM calls into the MLflow experiment's trace tables. Needs `00_setup` first.
# MAGIC
# MAGIC Runs `sql/load_traces.sql`: two `MERGE ... WHEN NOT MATCHED THEN INSERT` statements from the
# MAGIC mapping views into `<prefix>_otel_spans` and `<prefix>_otel_annotations`.
# MAGIC
# MAGIC - **Insert-only.** Rows already loaded are never touched, so each call keeps the price it was
# MAGIC   loaded with (the price valid at its `start_time`).
# MAGIC - **Safe to rerun.** Span and annotation ids are deterministic, so nothing loads twice.
# MAGIC - **`lookback_days`** bounds the scan. For the first backfill run once with a large value (e.g. 3650).

# COMMAND ----------

from common import get_params, run_sql_file

p = get_params(dbutils)
spans, annotations = run_sql_file(spark, "load_traces.sql", p)
print(f"spans inserted:       {spans[0]['num_inserted_rows']}")
print(f"annotations inserted: {annotations[0]['num_inserted_rows']}")
