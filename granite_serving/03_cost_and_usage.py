# Databricks notebook source
# MAGIC %md
# MAGIC # SLM serving cost and usage from system tables
# MAGIC
# MAGIC Cost attribution for the custom LLM serving endpoints from `granite_express_serving.py` (or any tagged
# MAGIC serving endpoint). Every query reads Unity Catalog system tables, so the numbers match the bill.
# MAGIC
# MAGIC | Section | Question it answers | Source |
# MAGIC |---|---|---|
# MAGIC | 1 | What did each endpoint cost per day (DBUs and list-price USD)? | `system.billing.usage` + `system.billing.list_prices` |
# MAGIC | 2 | How does spend split by tag (`model_size`, `precision`, `env`, `cost_center`, usage-policy tags)? | `custom_tags` |
# MAGIC | 3 | How much is scale-to-zero cold start (`..._LAUNCH_...` SKUs)? | `sku_name` |
# MAGIC | 4 | How many requests and tokens did each endpoint serve? | `system.serving.endpoint_usage` + `system.serving.served_entities` |
# MAGIC | 5 | What does a token cost: $/hour per GPU endpoint vs measured throughput → $/1M output tokens? | billing + load-test results |
# MAGIC
# MAGIC **Requirements:** `SELECT` on `system.billing` (enabled by default) and, for section 4, the `system.serving`
# MAGIC schema plus usage tracking on the endpoint. Billing rows arrive with a lag of a few hours.
# MAGIC Prices are **list** prices. Your contract discounts aren't in these tables.
# MAGIC
# MAGIC For a ready-made view, import Databricks' **Model Serving cost dashboard**
# MAGIC ([docs](https://docs.databricks.com/aws/en/admin/system-tables/model-serving-cost),
# MAGIC [JSON](https://github.com/databricks-demos/dbdemos-notebooks/blob/141d6f9addeae3a39898b0f810d50b7370d5090c/product_demos/Unity-Catalog/uc-04-system-tables/_resources/dashboards/model-serving-cost.lvdash.json)).
# MAGIC It has a tag-key filter, so the endpoint tags set by the deploy notebook work there unchanged.

# COMMAND ----------

from databricks.sdk import WorkspaceClient

dbutils.widgets.text("days", "30", "Look-back days")
# system.billing.usage is account-wide. Default to this workspace; set blank for every workspace you can see.
dbutils.widgets.text("workspace_id", str(WorkspaceClient().get_workspace_id()), "Workspace ID (blank = all)")
dbutils.widgets.text("tag_key", "project", "Tag key to filter on")
dbutils.widgets.text("tag_value", "granite-express-serving", "Tag value (blank = all serving)")
dbutils.widgets.text("load_test_table", "main.granite.granite_load_test", "Load-test results table (optional)")

DAYS = int(dbutils.widgets.get("days"))
WORKSPACE_ID = dbutils.widgets.get("workspace_id").strip()
TAG_KEY = dbutils.widgets.get("tag_key").strip()
TAG_VALUE = dbutils.widgets.get("tag_value").strip()
LOAD_TEST_TABLE = dbutils.widgets.get("load_test_table").strip()

TAG_FILTER = f"AND u.custom_tags['{TAG_KEY}'] = '{TAG_VALUE}'" if TAG_KEY and TAG_VALUE else ""
TAG_FILTER += f" AND u.workspace_id = '{WORKSPACE_ID}'" if WORKSPACE_ID else ""

# Model Serving usage priced at the list price in effect when it was used.
spark.sql(f"""
CREATE OR REPLACE TEMP VIEW serving_cost AS
SELECT
  u.usage_date,
  u.usage_start_time,
  u.usage_end_time,
  u.workspace_id,
  u.usage_metadata.endpoint_name AS endpoint_name,
  u.usage_metadata.endpoint_id AS endpoint_id,
  u.sku_name,
  u.sku_name LIKE '%LAUNCH%' AS is_cold_start,
  u.custom_tags,
  u.usage_quantity AS dbus,
  u.usage_quantity * CAST(lp.pricing.default AS DOUBLE) AS list_usd
FROM system.billing.usage u
LEFT JOIN system.billing.list_prices lp
  ON u.sku_name = lp.sku_name
 AND u.cloud = lp.cloud
 AND u.usage_unit = lp.usage_unit
 AND u.usage_start_time >= lp.price_start_time
 AND (lp.price_end_time IS NULL OR u.usage_start_time < lp.price_end_time)
WHERE u.billing_origin_product = 'MODEL_SERVING'
  AND u.usage_date >= date_sub(current_date(), {DAYS})
  {TAG_FILTER}
""")
print(spark.sql("SELECT count(*) AS rows, round(sum(list_usd), 2) AS list_usd FROM serving_cost").first())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Daily cost per endpoint

# COMMAND ----------

daily = spark.sql("""
SELECT usage_date, endpoint_name,
       round(sum(dbus), 2) AS dbus,
       round(sum(list_usd), 2) AS list_usd
FROM serving_cost
GROUP BY ALL
ORDER BY usage_date DESC, list_usd DESC
""")
display(daily)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Spend by tag
# MAGIC
# MAGIC `custom_tags` holds both endpoint tags and serverless usage-policy tags. Group on any key.

# COMMAND ----------

by_tag = spark.sql("""
SELECT custom_tags['model_size'] AS model_size,
       custom_tags['precision'] AS precision,
       custom_tags['env'] AS env,
       coalesce(custom_tags['cost_center'], '(none)') AS cost_center,
       round(sum(dbus), 2) AS dbus,
       round(sum(list_usd), 2) AS list_usd
FROM serving_cost
GROUP BY ALL
ORDER BY list_usd DESC
""")
display(by_tag)

# Untagged spend is the gap to close: serving usage with no attribution key at all.
display(spark.sql(f"""
SELECT u.usage_metadata.endpoint_name AS endpoint_name, round(sum(u.usage_quantity), 2) AS dbus
FROM system.billing.usage u
WHERE u.billing_origin_product = 'MODEL_SERVING'
  AND u.usage_date >= date_sub(current_date(), {DAYS})
  AND (u.custom_tags IS NULL OR cardinality(u.custom_tags) = 0)
  {f"AND u.workspace_id = '{WORKSPACE_ID}'" if WORKSPACE_ID else ""}
GROUP BY ALL ORDER BY dbus DESC
"""))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Scale-to-zero cold starts
# MAGIC
# MAGIC DBUs billed while an endpoint starts back up from zero use a `..._SERVERLESS_REAL_TIME_INFERENCE_LAUNCH_...`
# MAGIC SKU. A high share means the endpoint scales down and back up often. Either keep a replica warm or accept the
# MAGIC cold-start latency.

# COMMAND ----------

display(spark.sql("""
SELECT endpoint_name,
       round(sum(CASE WHEN is_cold_start THEN list_usd END), 2) AS cold_start_usd,
       round(sum(list_usd), 2) AS total_usd,
       round(100 * sum(CASE WHEN is_cold_start THEN list_usd END) / nullif(sum(list_usd), 0), 1) AS cold_start_pct
FROM serving_cost
GROUP BY ALL ORDER BY total_usd DESC
"""))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Requests and tokens
# MAGIC
# MAGIC `system.serving.endpoint_usage` is populated only for endpoints with **usage tracking** turned on (the
# MAGIC endpoint's AI Gateway settings). If the schema isn't enabled or there are no rows, this cell says so and moves on.

# COMMAND ----------

try:
    tokens = spark.sql(f"""
    SELECT se.endpoint_name,
           date(eu.request_time) AS day,
           count(*) AS requests,
           sum(eu.input_token_count) AS input_tokens,
           sum(eu.output_token_count) AS output_tokens,
           round(100 * avg(CASE WHEN eu.status_code >= 400 THEN 1 ELSE 0 END), 2) AS error_pct
    FROM system.serving.endpoint_usage eu
    JOIN system.serving.served_entities se ON eu.served_entity_id = se.served_entity_id
    WHERE eu.request_time >= date_sub(current_date(), {DAYS})
      AND se.endpoint_name IN (SELECT DISTINCT endpoint_name FROM serving_cost)
    GROUP BY ALL ORDER BY day DESC, requests DESC
    """)
    if tokens.isEmpty():
        print("No endpoint_usage rows. Turn on usage tracking on the endpoint to populate this section.")
    display(tokens)
except Exception as e:  # noqa: BLE001
    print(f"system.serving not available: {str(e)[:200]}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Unit economics: $/hour and $/1M output tokens
# MAGIC
# MAGIC A provisioned GPU endpoint bills by the hour, whatever its traffic. So the cost of a token depends on how
# MAGIC busy the endpoint is:
# MAGIC
# MAGIC `$ per 1M output tokens = ($ per endpoint-hour) / (output tokens per second × 3600) × 1,000,000`
# MAGIC
# MAGIC The cell below takes the observed $/hour per endpoint from billing, then prices the measured throughput
# MAGIC from the load test at two levels: one user (latency-bound, the worst case) and the peak (fully batched, the best
# MAGIC case). Real traffic lands in between. Compare the result with pay-per-token pricing for a hosted model of
# MAGIC similar quality before committing to a dedicated GPU.

# COMMAND ----------

hourly = spark.sql("""
SELECT endpoint_name,
       round(sum(list_usd) / nullif(sum((unix_timestamp(usage_end_time) - unix_timestamp(usage_start_time)) / 3600), 0), 2)
         AS list_usd_per_hour
FROM serving_cost
WHERE NOT is_cold_start
GROUP BY ALL
""")
hourly.createOrReplaceTempView("hourly")
display(hourly)

if LOAD_TEST_TABLE and spark.catalog.tableExists(LOAD_TEST_TABLE):
    display(spark.sql(f"""
    WITH lt AS (
      SELECT *, max(run_ts) OVER (PARTITION BY model) AS last_ts FROM {LOAD_TEST_TABLE}
    ),
    latest AS (  -- most recent load test per model
      SELECT model, workload,
             min_by(output_tok_per_s, concurrency) AS single_user_tok_s,
             max(output_tok_per_s) AS peak_tok_s
      FROM lt WHERE run_ts = last_ts GROUP BY ALL
    )
    SELECT l.model, l.workload, h.endpoint_name, h.list_usd_per_hour,
           round(l.single_user_tok_s, 0) AS single_user_tok_s,
           round(l.peak_tok_s, 0) AS peak_tok_s,
           round(h.list_usd_per_hour / (l.single_user_tok_s * 3600) * 1e6, 2) AS usd_per_1m_out_tokens_1_user,
           round(h.list_usd_per_hour / (l.peak_tok_s * 3600) * 1e6, 2) AS usd_per_1m_out_tokens_peak
    FROM latest l
    JOIN hourly h ON replace(h.endpoint_name, '-', '') = replace(replace(l.model, '.', ''), '-', '')
    ORDER BY l.model, l.workload
    """))
else:
    print("No load-test table; run granite_express_serving.py section C or 02_validate_endpoint.py first.")

# COMMAND ----------

import json

dbutils.notebook.exit(json.dumps({
    "rows": spark.sql("SELECT count(*) FROM serving_cost").first()[0],
    "daily": [r.asDict() for r in daily.limit(20).collect()],
    "by_tag": [r.asDict() for r in by_tag.limit(20).collect()],
    "hourly": [r.asDict() for r in hourly.collect()],
}, default=str))
