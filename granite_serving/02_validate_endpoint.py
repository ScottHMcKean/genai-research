# Databricks notebook source
# MAGIC %md
# MAGIC # Validate a chat serving endpoint: load test + OpenAI compatibility
# MAGIC
# MAGIC Point this notebook at any `llm/v1/chat` endpoint (for example one of the Granite endpoints from
# MAGIC `granite_express_serving.py`) and it:
# MAGIC
# MAGIC | Section | What it checks |
# MAGIC |---|---|
# MAGIC | **A. Load test** | Async, streaming, closed-loop concurrency sweep: TTFT, inter-token latency, end-to-end latency, tokens/s, errors. |
# MAGIC | **B. OpenAI compatibility** | Response and stream schemas, usage, sampling and stop parameters, `n`, logprobs, JSON mode and JSON schema, tool calling (auto / required / named / none / parallel / multi-turn / streamed), reasoning toggle, error responses, and `ai_query`. |
# MAGIC | **C. Record** | Saves both results to Delta and, if the endpoint serves a Unity Catalog model, tags the model version with the outcome. |
# MAGIC
# MAGIC No GPU needed. Runs on serverless (CPU) or any cluster with network access to the workspace.
# MAGIC Checks are marked **core** (the chat contract most OpenAI clients and agent frameworks rely on) or **optional**
# MAGIC (features some clients use). An optional `FAIL` is reported but doesn't fail the endpoint.

# COMMAND ----------

# MAGIC %pip install -q openai==2.37.0 tabulate
# MAGIC %restart_python

# COMMAND ----------

import json

dbutils.widgets.text("endpoint", "granite-4-2-3b", "Serving endpoint")
dbutils.widgets.text("results_table", "main.granite.endpoint_validation", "Delta table for results (blank = skip)")
dbutils.widgets.text("concurrency", "1,4,16,32,64", "Load-test concurrency levels")
dbutils.widgets.text("requests_per_level", "64", "Requests per level")
dbutils.widgets.dropdown("run_load_test", "true", ["true", "false"], "A: load test")
dbutils.widgets.dropdown("tag_model_version", "true", ["true", "false"], "Tag the served UC model version")
# Extra request fields sent with every check and load-test request. The default turns off thinking for
# reasoning models served with vLLM (Granite 4.2, Qwen3). Set to {} for endpoints that reject unknown fields.
dbutils.widgets.text("extra_body", '{"chat_template_kwargs": {"enable_thinking": false}}', "extra_body JSON")

ENDPOINT = dbutils.widgets.get("endpoint")
RESULTS_TABLE = dbutils.widgets.get("results_table").strip()
CONCURRENCY = [int(c) for c in dbutils.widgets.get("concurrency").split(",") if c.strip()]
REQUESTS_PER_LEVEL = int(dbutils.widgets.get("requests_per_level"))
RUN_LOAD_TEST = dbutils.widgets.get("run_load_test") == "true"
TAG_MODEL_VERSION = dbutils.widgets.get("tag_model_version") == "true"
EXTRA_BODY = json.loads(dbutils.widgets.get("extra_body") or "{}")

from databricks.sdk import WorkspaceClient
from openai import OpenAI

ctx = dbutils.notebook.entry_point.getDbutils().notebook().getContext()
HOST = ctx.apiUrl().get()
TOKEN = ctx.apiToken().get()
client = OpenAI(api_key=TOKEN, base_url=f"{HOST}/serving-endpoints", max_retries=1, timeout=300)
w = WorkspaceClient()

ep = w.serving_endpoints.get(ENDPOINT)
entities = ep.config.served_entities if ep.config else []
served = entities[0] if entities else None
print(f"{ENDPOINT}: state={ep.state.ready.value if ep.state and ep.state.ready else None} task={ep.task}")
if served:
    print(f"serves {served.entity_name} v{served.entity_version} on {served.workload_type}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## A. Load test

# COMMAND ----------

import os
import sys

sys.path.append(os.getcwd())  # loadtest.py sits next to this notebook
import loadtest

bench = None
if RUN_LOAD_TEST:
    bench = await loadtest.run_sweep(HOST, TOKEN, ENDPOINT, ENDPOINT, CONCURRENCY, REQUESTS_PER_LEVEL,
                                     extra_body=EXTRA_BODY)
    display(bench)
    loadtest.plot(bench, title_suffix=f"({served.workload_type if served else ''})", path="load_test.png")

# COMMAND ----------

# MAGIC %md
# MAGIC ## B. OpenAI compatibility
# MAGIC
# MAGIC Each check calls the endpoint through the official `openai` Python client, exactly as an application would,
# MAGIC and inspects the typed response.

# COMMAND ----------

import time
import traceback

import openai
import pandas as pd

CHECKS = []


def check(name: str, level: str = "core"):
    """Register a check. The function returns a detail string (PASS) or raises AssertionError (FAIL)."""
    def deco(fn):
        CHECKS.append((name, level, fn))
        return fn
    return deco


def chat(**kw):
    kw.setdefault("model", ENDPOINT)
    kw.setdefault("max_tokens", 256)
    kw.setdefault("extra_body", EXTRA_BODY)  # a check can pass its own extra_body (or {}) to override
    return client.chat.completions.create(**kw)


def extra_field(obj, *names):
    extra = getattr(obj, "model_extra", None) or {}
    for n in names:
        if getattr(obj, n, None):
            return getattr(obj, n)
        if extra.get(n):
            return extra[n]
    return None


WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name, e.g. Toronto"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city"],
        },
    },
}
TIME_TOOL = {
    "type": "function",
    "function": {
        "name": "get_time",
        "description": "Get the current local time in a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}
TOOLS = [WEATHER_TOOL, TIME_TOOL]

# COMMAND ----------

# --- Response shape -------------------------------------------------------------------------------

@check("chat completion schema")
def _():
    r = chat(messages=[{"role": "user", "content": "Reply with the single word: pong"}], max_tokens=16)
    assert r.object == "chat.completion", f"object={r.object!r}"
    assert r.id, "missing id"
    assert r.choices and r.choices[0].message.role == "assistant", "no assistant choice"
    assert isinstance(r.choices[0].message.content, str) and r.choices[0].message.content.strip(), "empty content"
    assert r.choices[0].finish_reason in {"stop", "length"}, f"finish_reason={r.choices[0].finish_reason!r}"
    return f"content={r.choices[0].message.content.strip()[:40]!r}"


@check("plain request (no extra_body) returns content")
def _():
    # What an unmodified OpenAI client sees. Reasoning models may think first, so allow room for it.
    r = chat(messages=[{"role": "user", "content": "What is the capital of France? One word."}],
             max_tokens=2048, extra_body={})
    content = r.choices[0].message.content
    assert content and content.strip(), (
        f"empty content (finish_reason={r.choices[0].finish_reason!r}); "
        f"reasoning={str(extra_field(r.choices[0].message, 'reasoning_content', 'reasoning'))[:80]!r}")
    return content.strip()[:40]


@check("usage token counts")
def _():
    r = chat(messages=[{"role": "user", "content": "Count from 1 to 5."}], max_tokens=32)
    u = r.usage
    assert u and u.prompt_tokens > 0 and u.completion_tokens > 0, f"usage={u}"
    assert u.total_tokens == u.prompt_tokens + u.completion_tokens, f"total {u.total_tokens} != sum"
    return f"prompt={u.prompt_tokens} completion={u.completion_tokens}"


@check("system message is followed")
def _():
    r = chat(messages=[
        {"role": "system", "content": "Whatever the user says, reply with exactly the word BANANA and nothing else."},
        {"role": "user", "content": "What colour is the sky on a clear day?"},
    ], max_tokens=16)
    text = (r.choices[0].message.content or "").strip()
    assert "banana" in text.lower(), f"system prompt ignored: {text[:80]!r}"
    return text[:40]


@check("multi-turn context")
def _():
    r = chat(messages=[
        {"role": "user", "content": "My favourite number is 42. Remember it."},
        {"role": "assistant", "content": "Got it, your favourite number is 42."},
        {"role": "user", "content": "What is my favourite number? Answer with just the number."},
    ], max_tokens=16)
    assert "42" in r.choices[0].message.content, r.choices[0].message.content
    return "recalled 42"


# --- Streaming ------------------------------------------------------------------------------------

@check("streaming chunks")
def _():
    chunks = list(chat(messages=[{"role": "user", "content": "Write one sentence about the ocean."}],
                       max_tokens=64, stream=True))
    assert chunks, "no chunks"
    assert all(c.object == "chat.completion.chunk" for c in chunks), {c.object for c in chunks}
    text = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
    finishes = [c.choices[0].finish_reason for c in chunks if c.choices and c.choices[0].finish_reason]
    assert text.strip(), "no streamed content"
    assert finishes and finishes[-1] in {"stop", "length"}, f"finish_reason={finishes}"
    return f"{len(chunks)} chunks, finish={finishes[-1]}"


@check("streaming usage (stream_options.include_usage)", "optional")
def _():
    chunks = list(chat(messages=[{"role": "user", "content": "Say hello."}], max_tokens=16, stream=True,
                       stream_options={"include_usage": True}))
    usage = next((c.usage for c in reversed(chunks) if c.usage), None)
    assert usage and usage.completion_tokens > 0, "no usage chunk"
    return f"completion_tokens={usage.completion_tokens}"


# --- Parameters -----------------------------------------------------------------------------------

@check("max_tokens truncates with finish_reason=length")
def _():
    r = chat(messages=[{"role": "user", "content": "Write a 300-word essay about rivers."}], max_tokens=8)
    assert r.choices[0].finish_reason == "length", f"finish_reason={r.choices[0].finish_reason!r}"
    assert r.usage.completion_tokens <= 8, f"completion_tokens={r.usage.completion_tokens}"
    return "truncated at 8"


@check("stop sequences")
def _():
    r = chat(messages=[{"role": "user", "content": "List the numbers 1 to 10 separated by commas."}],
             max_tokens=64, stop=["5"], temperature=0)
    text = r.choices[0].message.content
    assert "5" not in text and "6" not in text, f"stop ignored: {text!r}"
    return f"stopped: {text.strip()!r}"


@check("temperature=0 is deterministic", "optional")
def _():
    msgs = [{"role": "user", "content": "Name three primary colours, comma separated."}]
    a = chat(messages=msgs, max_tokens=24, temperature=0).choices[0].message.content
    b = chat(messages=msgs, max_tokens=24, temperature=0).choices[0].message.content
    assert a == b, f"{a!r} != {b!r}"
    return a.strip()[:40]


@check("n > 1 choices", "optional")
def _():
    r = chat(messages=[{"role": "user", "content": "Give me a random animal name."}], max_tokens=8, n=2)
    assert len(r.choices) == 2, f"{len(r.choices)} choices"
    return [c.message.content.strip() for c in r.choices]


@check("logprobs / top_logprobs", "optional")
def _():
    r = chat(messages=[{"role": "user", "content": "Say yes."}], max_tokens=4, logprobs=True, top_logprobs=2)
    lp = r.choices[0].logprobs
    assert lp and lp.content and lp.content[0].top_logprobs, f"logprobs={lp}"
    return f"{len(lp.content)} tokens with top-{len(lp.content[0].top_logprobs)}"


# --- Structured output ----------------------------------------------------------------------------

@check("JSON mode (response_format=json_object)")
def _():
    r = chat(messages=[{"role": "user", "content": "Return a JSON object with keys 'city' and 'country' for Paris."}],
             response_format={"type": "json_object"}, max_tokens=64)
    obj = json.loads(r.choices[0].message.content)
    assert isinstance(obj, dict), type(obj)
    return obj


@check("JSON schema (response_format=json_schema)")
def _():
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"},
            "skills": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["name", "age", "skills"],
        "additionalProperties": False,
    }
    r = chat(messages=[{"role": "user", "content": "Invent a software engineer persona with at most three skills."}],
             response_format={"type": "json_schema",
                              "json_schema": {"name": "persona", "schema": schema, "strict": True}},
             max_tokens=512)
    assert r.choices[0].finish_reason == "stop", f"finish_reason={r.choices[0].finish_reason!r} (truncated?)"
    obj = json.loads(r.choices[0].message.content)
    assert set(obj) == {"name", "age", "skills"}, f"keys={set(obj)}"
    assert isinstance(obj["name"], str) and isinstance(obj["age"], int), obj
    assert isinstance(obj["skills"], list) and all(isinstance(s, str) for s in obj["skills"]), obj
    return obj


# --- Tool calling ---------------------------------------------------------------------------------

def assert_tool_call(r, name=None):
    msg = r.choices[0].message
    assert msg.tool_calls, f"no tool_calls; content={msg.content!r}"
    call = msg.tool_calls[0]
    assert call.type == "function" and call.id, f"bad call {call}"
    args = json.loads(call.function.arguments)  # arguments must be a JSON string
    if name:
        assert call.function.name == name, f"called {call.function.name}"
    return msg, call, args


@check("tools: auto picks the right function")
def _():
    r = chat(messages=[{"role": "user", "content": "What's the weather in Toronto right now?"}],
             tools=TOOLS, tool_choice="auto")
    _, call, args = assert_tool_call(r, "get_weather")
    assert r.choices[0].finish_reason == "tool_calls", f"finish_reason={r.choices[0].finish_reason!r}"
    assert "toronto" in args.get("city", "").lower(), args
    return f"{call.function.name}({args})"


@check("tools: no call when not needed")
def _():
    r = chat(messages=[{"role": "user", "content": "What is 2 + 2? Answer directly."}], tools=TOOLS, tool_choice="auto")
    msg = r.choices[0].message
    assert not msg.tool_calls and msg.content, f"unexpected tool call {msg.tool_calls}"
    return msg.content.strip()[:30]


@check("tools: tool_choice=required")
def _():
    r = chat(messages=[{"role": "user", "content": "Hello there!"}], tools=TOOLS, tool_choice="required")
    _, call, args = assert_tool_call(r)
    return f"{call.function.name}({args})"


@check("tools: tool_choice names a function")
def _():
    r = chat(messages=[{"role": "user", "content": "I'm heading to Vancouver."}], tools=TOOLS,
             tool_choice={"type": "function", "function": {"name": "get_time"}})
    _, call, args = assert_tool_call(r, "get_time")
    return f"{call.function.name}({args})"


@check("tools: tool_choice=none")
def _():
    r = chat(messages=[{"role": "user", "content": "What's the weather in Paris?"}], tools=TOOLS, tool_choice="none")
    msg = r.choices[0].message
    assert not msg.tool_calls and msg.content, f"tool called despite none: {msg.tool_calls}"
    # The model must answer in prose, not write tool-call syntax into content.
    assert "<tool_call>" not in msg.content and "<function=" not in msg.content, (
        f"tool-call markup in content: {msg.content[:80]!r} (vLLM: --exclude-tools-when-tool-choice-none)")
    return msg.content.strip()[:40]


@check("tools: parallel calls", "optional")
def _():
    r = chat(messages=[{"role": "user", "content": "Get the weather in both Toronto and Tokyo."}],
             tools=TOOLS, parallel_tool_calls=True)
    calls = r.choices[0].message.tool_calls or []
    cities = sorted(json.loads(c.function.arguments).get("city", "").lower() for c in calls)
    assert len(calls) >= 2, f"{len(calls)} call(s): {cities}"
    return cities


@check("tools: multi-turn round trip (tool result -> answer)")
def _():
    messages = [{"role": "user", "content": "What's the weather in Toronto? Use celsius."}]
    r = chat(messages=messages, tools=TOOLS)
    msg, call, args = assert_tool_call(r, "get_weather")
    messages.append({
        "role": "assistant", "content": msg.content or "",
        "tool_calls": [{"id": call.id, "type": "function",
                        "function": {"name": call.function.name, "arguments": call.function.arguments}}],
    })
    messages.append({"role": "tool", "tool_call_id": call.id,
                     "content": json.dumps({"city": "Toronto", "temp_c": -3, "conditions": "light snow"})})
    final = chat(messages=messages, tools=TOOLS)
    text = final.choices[0].message.content or ""
    assert "-3" in text or "snow" in text.lower(), f"tool result not used: {text!r}"
    return text.strip()[:80]


@check("tools: streamed tool call deltas")
def _():
    stream = chat(messages=[{"role": "user", "content": "What's the weather in Berlin?"}], tools=TOOLS, stream=True)
    name, arg_parts, finish = None, [], None
    for c in stream:
        if not c.choices:
            continue
        for tc in c.choices[0].delta.tool_calls or []:
            if tc.function and tc.function.name:
                name = tc.function.name
            if tc.function and tc.function.arguments:
                arg_parts.append(tc.function.arguments)
        finish = c.choices[0].finish_reason or finish
    args = json.loads("".join(arg_parts))
    assert name == "get_weather" and "berlin" in args.get("city", "").lower(), (name, args)
    assert finish == "tool_calls", f"finish_reason={finish!r}"
    return f"{name}({args}) from {len(arg_parts)} delta(s)"


# --- Model-specific and platform ------------------------------------------------------------------

@check("reasoning toggle (chat_template_kwargs.enable_thinking)", "optional")
def _():
    r = chat(messages=[{"role": "user", "content": "Is 91 prime? Answer yes or no."}], max_tokens=1024,
             extra_body={"chat_template_kwargs": {"enable_thinking": True}})
    msg = r.choices[0].message
    reasoning = extra_field(msg, "reasoning_content", "reasoning")
    assert reasoning, "no separate reasoning field returned"
    return f"reasoning {len(reasoning)} chars, answer={(msg.content or '').strip()[:20]!r}"


@check("errors: invalid request returns 4xx")
def _():
    try:
        chat(messages=[])
    except openai.APIStatusError as e:
        assert 400 <= e.status_code < 500, f"status {e.status_code}"
        return f"HTTP {e.status_code}"
    raise AssertionError("empty messages accepted")


@check("ai_query from SQL", "optional")
def _():
    row = spark.sql(f"SELECT ai_query('{ENDPOINT}', 'Reply with the word: ok') AS r").collect()[0]
    assert row.r and row.r.strip(), f"empty: {row.r!r}"
    return row.r.strip()[:40]

# COMMAND ----------

rows = []
for name, level, fn in CHECKS:
    t0 = time.perf_counter()
    try:
        detail, status = fn(), "PASS"
    except (AssertionError, json.JSONDecodeError) as e:
        detail, status = str(e) or type(e).__name__, "FAIL"
    except openai.APIStatusError as e:
        detail, status = f"HTTP {e.status_code}: {str(e.message)[:200]}", "FAIL"
    except Exception as e:  # noqa: BLE001
        detail, status = f"{type(e).__name__}: {str(e)[:200]}", "ERROR"
        traceback.print_exc()
    rows.append({"check": name, "level": level, "status": status,
                 "detail": str(detail)[:300], "seconds": round(time.perf_counter() - t0, 2)})
    print(f"{status:5s} [{level:8s}] {name}: {str(detail)[:100]}")

compat = pd.DataFrame(rows)
core = compat[compat.level == "core"]
core_pass = int((core.status == "PASS").sum())
opt = compat[compat.level == "optional"]
verdict = "PASS" if core_pass == len(core) else "FAIL"
print(f"\nCore: {core_pass}/{len(core)} passed  |  Optional: {(opt.status == 'PASS').sum()}/{len(opt)} passed"
      f"  |  OpenAI-compatible: {verdict}")
display(compat)

# COMMAND ----------

# MAGIC %md
# MAGIC ## C. Record the results

# COMMAND ----------

from datetime import datetime, timezone

run_ts = datetime.now(timezone.utc).isoformat(timespec="seconds")

if RESULTS_TABLE:
    (spark.createDataFrame(compat.assign(endpoint=ENDPOINT, run_ts=run_ts, kind="openai_compat"))
        .write.mode("append").option("mergeSchema", "true").saveAsTable(RESULTS_TABLE))
    if bench is not None and len(bench):
        (spark.createDataFrame(loadtest.for_spark(bench).assign(endpoint=ENDPOINT, run_ts=run_ts))
            .write.mode("append").option("mergeSchema", "true").saveAsTable(RESULTS_TABLE + "_load"))
    print("saved to", RESULTS_TABLE, "and", RESULTS_TABLE + "_load")

# Tag the Unity Catalog model version this endpoint serves, so the result sits next to the model card.
if TAG_MODEL_VERSION and served and served.entity_name and served.entity_name.count(".") == 2:
    import mlflow

    uc = mlflow.MlflowClient(registry_uri="databricks-uc")
    tags = {
        "openai_compat_verdict": verdict,
        "openai_compat_core": f"{core_pass}/{len(core)}",
        "openai_compat_optional": f"{int((opt.status == 'PASS').sum())}/{len(opt)}",
        "openai_compat_date": run_ts[:10],
    }
    failed = compat[compat.status != "PASS"].check.tolist()
    if failed:
        tags["openai_compat_not_passing"] = "; ".join(failed)[:250]
    if bench is not None and len(bench):
        peak = bench.loc[bench.output_tok_per_s.idxmax()]
        tags["loadtest_peak_output_tok_per_s"] = f"{peak.output_tok_per_s:.0f}"
        tags["loadtest_peak_at_concurrency"] = str(int(peak.concurrency))
    for k, v in tags.items():
        uc.set_model_version_tag(served.entity_name, served.entity_version, k, v)
    print(f"tagged {served.entity_name} v{served.entity_version}: {tags}")

# COMMAND ----------

# Return the results to the caller (job runs, dbutils.notebook.run) as JSON.
dbutils.notebook.exit(json.dumps({
    "endpoint": ENDPOINT,
    "verdict": verdict,
    "core": f"{core_pass}/{len(core)}",
    "checks": compat[["check", "level", "status", "detail"]].to_dict("records"),
    "load_test": [] if bench is None else bench.round(3).drop(columns=["first_error"]).to_dict("records"),
}, default=str))
