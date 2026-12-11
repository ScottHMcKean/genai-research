"""Shared by the notebooks: job parameters, and running the files in ../sql.

Each SQL file holds plain statements with ${token} placeholders. run_sql_file() fills the tokens
from the job parameters and runs the file one statement at a time, printing each.
"""

import re
from pathlib import Path

# Job parameters. Each is also a notebook widget, so every notebook runs interactively too.
PARAMS = {
    "catalog":         ("shm_shed",        "Catalog for the trace tables and views"),
    "schema":          ("ai_traces_test",  "Schema for the trace tables and views"),
    "source_table":    ("shm_shed.ai_traces_test.src_litellm_traces_real",
                        "LiteLLM Zerobus table to read (catalog.schema.table)"),
    "trace_prefix":    ("litellm_mlflow",  "Table prefix of the MLflow trace location"),
    "experiment_path": ("",                "MLflow experiment path; blank = /Users/<me>/mlflow_litellm_tracing/litellm_traces"),
    "warehouse_id":    ("",                "SQL warehouse MLflow uses to read UC traces"),
    "lookback_days":   ("3",               "Days of source rows each load scans; use a large value to backfill"),
}

ROOT = Path.cwd().parent            # notebooks run with their own folder as the working directory
SQL_DIR = ROOT / "sql"
DATA_DIR = ROOT / "data"


def get_params(dbutils) -> dict:
    for name, (default, label) in PARAMS.items():
        dbutils.widgets.text(name, default, label)
    p = {name: dbutils.widgets.get(name).strip() for name in PARAMS}
    if not p["experiment_path"]:
        user = dbutils.notebook.entry_point.getDbutils().notebook().getContext().userName().get()
        p["experiment_path"] = f"/Users/{user}/mlflow_litellm_tracing/litellm_traces"
    int(p["lookback_days"])  # fail fast on a bad value
    return p


def render_sql(filename: str, params: dict) -> str:
    text = (SQL_DIR / filename).read_text()
    for key, value in params.items():
        text = text.replace("${" + key + "}", str(value))
    leftover = sorted(set(re.findall(r"\$\{(\w+)\}", text)))
    if leftover:
        raise ValueError(f"{filename}: no value for {leftover}")
    return text


def statements(sql_text: str) -> list[str]:
    parts = re.split(r";\s*\n", sql_text)
    return [p.strip().rstrip(";") for p in parts if re.sub(r"(?m)^\s*--.*$", "", p).strip()]


def first_line(stmt: str) -> str:
    code = [l for l in stmt.splitlines() if l.strip() and not l.strip().startswith("--")]
    return code[0][:110] if code else stmt[:110]


def run_sql_file(spark, filename: str, params: dict) -> list:
    """Run every statement in sql/<filename>; return each statement's result rows."""
    results = []
    stmts = statements(render_sql(filename, params))
    for i, stmt in enumerate(stmts, 1):
        print(f"[{filename} {i}/{len(stmts)}] {first_line(stmt)}")
        results.append(spark.sql(stmt).collect())
    return results
