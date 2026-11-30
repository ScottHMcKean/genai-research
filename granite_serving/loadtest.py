"""Async streaming load test for OpenAI-compatible Databricks chat endpoints.

Used by `granite_express_serving.py` (section C) and `02_validate_endpoint.py`.

Each request streams, so the client records:
- TTFT: time to the first streamed token (prefill + queueing).
- ITL: mean gap between later tokens (the decode speed one user sees).
- End-to-end latency and output tokens (counted from streamed chunks; vLLM sends ~1 token per chunk).

Every prompt starts with a unique request ID. Without it, identical prompts hit vLLM's prefix cache and
TTFT reflects a cache hit, not prefill. Pass `unique_prefix=False` to measure the cached case on purpose.

`run_sweep` is closed loop: at each concurrency level it keeps N requests in flight until
`requests_per_level` requests have finished.
"""

from __future__ import annotations

import asyncio
import time
import uuid

import numpy as np
import pandas as pd
from openai import AsyncOpenAI

_PARAGRAPH = (
    "Model risk management asks every production model to carry documentation that explains what it is for, "
    "how it was built and tested, where it must not be used, and who owns it. For large language models this "
    "includes the upstream weights and their revision, the inference settings, the hardware, the context limit, "
    "and the measured latency and throughput under expected load. "
)

WORKLOADS = {
    # ~150 prompt tokens: interactive chat.
    "chat": "Explain in plain language why a deployed LLM needs a model card. " + _PARAGRAPH,
    # ~2K prompt tokens: retrieval-augmented summarization.
    "rag_2k": "Summarize the following notes in five bullet points.\n\n" + _PARAGRAPH * 24,
}


async def one_request(
    client: AsyncOpenAI, endpoint: str, prompt: str, max_tokens: int, extra_body: dict | None = None,
    unique_prefix: bool = True,
) -> dict:
    if unique_prefix:
        prompt = f"[request {uuid.uuid4().hex}]\n{prompt}"
    t0 = time.perf_counter()
    first, stamps, ok, err = None, [], True, None
    try:
        stream = await client.chat.completions.create(
            model=endpoint,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=1.0,
            top_p=0.95,
            stream=True,
            extra_body=extra_body or {},
        )
        async for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            extra = getattr(delta, "model_extra", None) or {}
            text = delta.content or extra.get("reasoning_content") or extra.get("reasoning")
            if text:
                now = time.perf_counter()
                first = first or now
                stamps.append(now)
    except Exception as e:  # noqa: BLE001 - record the failure and keep the run going
        ok, err = False, f"{type(e).__name__}: {str(e)[:200]}"
    end = time.perf_counter()
    n = len(stamps)
    return {
        "ok": ok,
        "error": err,
        "output_tokens": n,
        "ttft_s": (first - t0) if first else None,
        "itl_ms": float(np.mean(np.diff(stamps)) * 1000) if n > 1 else None,
        "e2e_s": end - t0,
    }


async def run_level(
    host: str, token: str, endpoint: str, prompt: str, concurrency: int, n: int, max_tokens: int,
    extra_body: dict | None = None, unique_prefix: bool = True,
) -> tuple[list[dict], float]:
    client = AsyncOpenAI(api_key=token, base_url=f"{host}/serving-endpoints", max_retries=0, timeout=300)
    sem = asyncio.Semaphore(concurrency)

    async def bounded():
        async with sem:
            return await one_request(client, endpoint, prompt, max_tokens, extra_body, unique_prefix)

    t0 = time.perf_counter()
    rows = await asyncio.gather(*[bounded() for _ in range(n)])
    wall = time.perf_counter() - t0
    await client.close()
    return list(rows), wall


def _pct(s: pd.Series, q: float):
    s = s.dropna()
    return float(np.percentile(s, q)) if len(s) else None


def summarize(model: str, workload: str, concurrency: int, rows: list[dict], wall: float) -> dict:
    df = pd.DataFrame(rows)
    good = df[df.ok]
    return {
        "model": model,
        "workload": workload,
        "concurrency": concurrency,
        "requests": len(df),
        "errors": int((~df.ok).sum()),
        "first_error": next((e for e in df.error if e), None),
        "req_per_s": len(good) / wall,
        "output_tok_per_s": float(good.output_tokens.sum()) / wall,
        "ttft_p50_s": _pct(good.ttft_s, 50),
        "ttft_p95_s": _pct(good.ttft_s, 95),
        "itl_p50_ms": _pct(good.itl_ms, 50),
        "e2e_p50_s": _pct(good.e2e_s, 50),
        "e2e_p95_s": _pct(good.e2e_s, 95),
        "mean_output_tokens": float(good.output_tokens.mean()) if len(good) else 0.0,
        "wall_s": wall,
    }


async def run_sweep(
    host: str, token: str, endpoint: str, label: str, concurrency: list[int], requests_per_level: int,
    max_tokens: int = 256, workloads: dict[str, str] | None = None, extra_body: dict | None = None,
    unique_prefix: bool = True,
) -> pd.DataFrame:
    workloads = workloads or WORKLOADS
    await run_level(host, token, endpoint, next(iter(workloads.values())), 2, 4, max_tokens, extra_body)  # warm up
    results = []
    for workload, prompt in workloads.items():
        for c in concurrency:
            rows, wall = await run_level(
                host, token, endpoint, prompt, c, max(requests_per_level, c), max_tokens, extra_body, unique_prefix)
            s = summarize(label, workload, c, rows, wall)
            results.append(s)
            ttft = s["ttft_p50_s"] if s["ttft_p50_s"] is not None else float("nan")
            itl = s["itl_p50_ms"] if s["itl_p50_ms"] is not None else float("nan")
            print(f"{label:16s} {workload:7s} c={c:3d}  {s['output_tok_per_s']:8.1f} tok/s  "
                  f"TTFT p50 {ttft:.2f}s  ITL p50 {itl:.1f}ms  errors {s['errors']}")
    return pd.DataFrame(results)


def plot(bench: pd.DataFrame, title_suffix: str = "", path: str | None = None):
    import matplotlib.pyplot as plt

    workloads = list(dict.fromkeys(bench.workload))
    fig, axes = plt.subplots(1, len(workloads), figsize=(6 * len(workloads), 4.5), squeeze=False)
    for ax, workload in zip(axes[0], workloads):
        for model, g in bench[bench.workload == workload].groupby("model"):
            g = g.sort_values("concurrency")
            ax.plot(g.output_tok_per_s, g.e2e_p50_s, marker="o", label=model)
            for _, r in g.iterrows():
                ax.annotate(int(r.concurrency), (r.output_tok_per_s, r.e2e_p50_s), fontsize=8,
                            xytext=(3, 3), textcoords="offset points")
        ax.set(title=f"{workload}: throughput vs latency {title_suffix}".strip(),
               xlabel="output tokens / s (all users)", ylabel="p50 end-to-end latency (s)")
        ax.grid(alpha=0.3)
        ax.legend()
    plt.tight_layout()
    if path:
        fig.savefig(path, dpi=120)
    return fig


def for_spark(bench: pd.DataFrame) -> pd.DataFrame:
    """Make dtypes explicit so spark.createDataFrame can't trip on all-None columns."""
    out = bench.copy()
    for col in out.columns:
        if col in {"model", "workload", "first_error"}:
            out[col] = out[col].fillna("").astype(str)
        else:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
    return out
