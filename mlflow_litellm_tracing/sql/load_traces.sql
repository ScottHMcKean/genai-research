-- Load new LiteLLM calls into the experiment's trace tables. Insert-only. Run by notebooks/01_load_traces.py.
--
-- Tokens ${catalog}, ${schema}, ${trace_prefix}, ${lookback_days}
-- are replaced from job parameters.
--
-- Each MERGE inserts rows that are not there yet and never updates existing ones, so a call is
-- priced once (AS OF its start_time) and re-running the job is safe. ${lookback_days} bounds the
-- scan; the target side looks one day further back so rows already loaded are always found.
-- For a first backfill, run the job once with a large lookback_days.

MERGE INTO ${catalog}.${schema}.${trace_prefix}_otel_spans AS t
USING (
  SELECT * FROM ${catalog}.${schema}.litellm_mlflow_spans
  WHERE time > current_timestamp() - INTERVAL ${lookback_days} DAYS
) AS s
ON  t.trace_id = s.trace_id AND t.span_id = s.span_id
AND t.time > current_timestamp() - INTERVAL ${lookback_days} DAYS - INTERVAL 1 DAY
WHEN NOT MATCHED THEN INSERT *;

MERGE INTO ${catalog}.${schema}.${trace_prefix}_otel_annotations AS t
USING (
  SELECT * FROM ${catalog}.${schema}.litellm_mlflow_annotations
  WHERE created_at > current_timestamp() - INTERVAL ${lookback_days} DAYS
) AS s
ON  t.annotation_id = s.annotation_id
AND t.updated_at > current_timestamp() - INTERVAL ${lookback_days} DAYS - INTERVAL 1 DAY
WHEN NOT MATCHED THEN INSERT *;
