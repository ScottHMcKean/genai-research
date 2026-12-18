# Databricks notebook source
# MAGIC %md
# MAGIC # Unity Gateway traces → MLflow evaluation, by request tag
# MAGIC
# MAGIC Headless agents (CI runners, issue-triggered pipelines) call models through
# MAGIC **Unity Gateway**, which writes every request to the **unified trace table** as
# MAGIC OpenTelemetry spans. This notebook keeps that table as the system of record and
# MAGIC evaluates a **tagged subset** of it in MLflow:
# MAGIC
# MAGIC | Step | What | How |
# MAGIC |---|---|---|
# MAGIC | 1 | Tag each request at the client | `Databricks-Ai-Gateway-Request-Tags` header (JSON) |
# MAGIC | 2 | Pull the subset you care about | SQL on the trace table, filtered on `databricks.request_tags` |
# MAGIC | 3 | Evaluate it | `mlflow.genai.evaluate` with a code scorer + an LLM judge served by the Gateway |
# MAGIC
# MAGIC ### Requirements
# MAGIC - The unified trace table is configured (Unity Gateway → Observability → Traces → Configure tracing).
# MAGIC - `USE CATALOG`, `USE SCHEMA` and `SELECT` on the trace table, plus a SQL warehouse or cluster.
# MAGIC - `mlflow[databricks]>=3.16` (needed to route `databricks:/system.ai.*` judge URIs).

# COMMAND ----------

# MAGIC %pip install --quiet -U "mlflow[databricks]>=3.16" anthropic databricks-sdk
# MAGIC %restart_python

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: tag requests at the client
# MAGIC
# MAGIC Shown for reference; run it from your agent or runner, not here. Two headers matter:
# MAGIC
# MAGIC - `Databricks-Custom-Coding-Agent`: fills `databricks.client.coding_agent` in the trace
# MAGIC   table. Only known values are kept (e.g. `claude-code`, `codex`); custom names are dropped.
# MAGIC - `Databricks-Ai-Gateway-Request-Tags`: free-form JSON string tags, stored as
# MAGIC   `databricks.request_tags`. Use these for your own pipeline, agent and run identity.
# MAGIC
# MAGIC ```python
# MAGIC import json, anthropic
# MAGIC from databricks.sdk.core import Config
# MAGIC
# MAGIC cfg = Config()  # service principal: DATABRICKS_HOST / DATABRICKS_CLIENT_ID / DATABRICKS_CLIENT_SECRET
# MAGIC token = lambda: cfg.authenticate()["Authorization"].split(" ", 1)[1]  # SDK refreshes the 1h M2M token
# MAGIC
# MAGIC client = anthropic.Anthropic(
# MAGIC     base_url=f"{cfg.host}/ai-gateway/anthropic", auth_token=token(),
# MAGIC     default_headers={"Databricks-Custom-Coding-Agent": "claude-code"},
# MAGIC )
# MAGIC tags = {"pipeline": "ai-factory", "agent": "issue-implementer", "gh_issue": "123", "gh_run_id": "4242"}
# MAGIC client.with_options(auth_token=token()).messages.create(
# MAGIC     model="system.ai.claude-sonnet-5-5", max_tokens=400,
# MAGIC     messages=[{"role": "user", "content": "Implement issue #123 ..."}],
# MAGIC     extra_headers={"Databricks-Ai-Gateway-Request-Tags": json.dumps(tags)},
# MAGIC )
# MAGIC ```

# COMMAND ----------

dbutils.widgets.text("trace_table", "main.ai_gateway.unity_gateway_otel_spans", "Unified trace table")
dbutils.widgets.text("lookback_days", "7", "Lookback (days)")
dbutils.widgets.text("tag_key", "pipeline", "Tag key to filter on")
dbutils.widgets.text("tag_value", "ai-factory", "Tag value")
dbutils.widgets.text("agent", "", "Optional: agent tag value")
dbutils.widgets.text("judge_model", "databricks:/system.ai.claude-sonnet-5-5", "Judge model URI")
dbutils.widgets.text("experiment", "", "MLflow experiment path (blank = /Users/<me>/gateway-trace-eval)")

TRACE_TABLE = dbutils.widgets.get("trace_table")
LOOKBACK_DAYS = int(dbutils.widgets.get("lookback_days"))
TAG_KEY = dbutils.widgets.get("tag_key")
TAG_VALUE = dbutils.widgets.get("tag_value")
AGENT = dbutils.widgets.get("agent")
JUDGE = dbutils.widgets.get("judge_model")
EXPERIMENT = dbutils.widgets.get("experiment") or (
    f"/Users/{spark.sql('SELECT current_user()').first()[0]}/gateway-trace-eval"
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: pull the tagged subset
# MAGIC
# MAGIC `attributes` is a VARIANT, and its keys contain dots, so use `variant_get` with a
# MAGIC bracketed path. `service_name` is the model service the request hit. Only spans with
# MAGIC output messages (model calls) are kept. The table name and filters are bound as parameters.

# COMMAND ----------

TAGS = "variant_get(attributes, '$[\"databricks.request_tags\"]', 'string')"

subset = spark.sql(
    f"""
    SELECT
      trace_id,
      time,
      get_json_object({TAGS}, '$.agent')                                          AS agent,
      {TAGS}                                                                      AS request_tags,
      variant_get(attributes, '$["databricks.client.coding_agent"]', 'string')    AS coding_agent,
      variant_get(attributes, '$["databricks.requester_type"]', 'string')         AS requester_type,
      service_name                                                                AS model,
      variant_get(attributes, '$["gen_ai.input.messages"]', 'string')             AS input_messages,
      variant_get(attributes, '$["gen_ai.output.messages"]', 'string')            AS output_messages,
      variant_get(attributes, '$["gen_ai.usage.output_tokens"]', 'int')           AS output_tokens
    FROM IDENTIFIER(:trace_table)
    WHERE date >= current_date() - :lookback_days
      AND get_json_object({TAGS}, concat('$.', :tag_key)) = :tag_value
      AND (:agent = '' OR get_json_object({TAGS}, '$.agent') = :agent)
      AND variant_get(attributes, '$["gen_ai.output.messages"]', 'string') IS NOT NULL
    ORDER BY time
    """,
    args={
        "trace_table": TRACE_TABLE,
        "lookback_days": LOOKBACK_DAYS,
        "tag_key": TAG_KEY,
        "tag_value": TAG_VALUE,
        "agent": AGENT,
    },
).toPandas()

print(f"{len(subset)} spans matched {TAG_KEY}={TAG_VALUE}" + (f", agent={AGENT}" if AGENT else ""))
display(subset[["time", "agent", "coding_agent", "requester_type", "model", "output_tokens"]])

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: evaluate in MLflow
# MAGIC
# MAGIC Gateway messages are OTel GenAI format (`[{"role", "parts": [{"type": "text", "content"}]}]`).
# MAGIC Flatten them to text, keep the tags and the Gateway `trace_id` so every MLflow result
# MAGIC links back to its span. Swap in scorers that fit your agents.

# COMMAND ----------

import json

import mlflow
from mlflow.genai.scorers import Guidelines, scorer


def to_text(messages_json):
    if not messages_json:
        return ""
    return " ".join(
        part.get("content", "")
        for message in json.loads(messages_json)
        for part in message.get("parts", [])
        if part.get("type") == "text"
    )


data = [
    {
        "inputs": {"request": to_text(row.input_messages), "agent": row.agent or ""},
        "outputs": {"response": to_text(row.output_messages)},
        "tags": {"agent": row.agent or "", "gateway_trace_id": row.trace_id, "request_tags": row.request_tags},
    }
    for row in subset.itertuples()
]


@scorer
def returns_code_when_implementing(inputs, outputs) -> bool:
    """Code check, no LLM: implementer agents must return a code block; other agents must not."""
    has_code = "```" in outputs["response"]
    return has_code if "implement" in inputs["agent"] else not has_code


scorers = [
    returns_code_when_implementing,
    Guidelines(
        name="addresses_request",
        model=JUDGE,
        guidelines="The response must directly address the request, and be complete (not cut off mid-sentence).",
    ),
]

mlflow.set_experiment(EXPERIMENT)
with mlflow.start_run(run_name=f"gateway-{TAG_KEY}-{TAG_VALUE}"):
    results = mlflow.genai.evaluate(data=data, scorers=scorers)

print({name: round(value, 2) for name, value in results.metrics.items()})

# COMMAND ----------

# MAGIC %md
# MAGIC ## Notes from testing
# MAGIC
# MAGIC - An LLM judge alone won't reliably flag truncated outputs. Also check
# MAGIC   `output_tokens` against the request's `max_tokens`, or the response `stop_reason`.
# MAGIC - Plain SDK traffic has no `session.id`, so Unity Gateway Insights may report it as
# MAGIC   unclassified. Request tags plus this notebook give per-agent evaluation in the meantime.
# MAGIC - Delivery to the trace table is best-effort and usually takes seconds, but a new table
# MAGIC   can take up to an hour. Logs aren't guaranteed for 401, 403, 429 or 500 responses.
