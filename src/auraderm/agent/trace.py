"""统一可观测性：本地 append-only tracing（Langfuse 之外的确定性兜底）。

Trace 写入 data/governed/traces.jsonl（append-only），统一 schema：
trace_id / kind / session_id / created_at / duration_ms / provider / model /
fallback / spans[{name, latency_ms, ok, meta}] / summary

接入点：Agent 执行、RAG 问答、LLM 调用（API 端点层）。
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

from auraderm.config import get_settings

TRACE_KINDS = {"agent", "rag", "llm", "api"}


def _trace_path() -> Path:
    s = get_settings()
    p = s.governed_dir / "traces.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def start_trace(kind: str, session_id: str = "demo", **meta: Any) -> dict:
    if kind not in TRACE_KINDS:
        raise ValueError(f"未知 trace kind: {kind}（可选 {TRACE_KINDS}）")
    return {"trace_id": f"{kind}-{int(time.time() * 1000)}-{uuid.uuid4().hex[:6]}",
            "kind": kind, "session_id": session_id,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "spans": [], **meta}


def add_span(trace: dict, name: str, ok: bool = True,
             latency_ms: float | None = None, **meta: Any) -> None:
    trace["spans"].append({"name": name, "ok": ok,
                           "latency_ms": round(latency_ms, 1) if latency_ms is not None else None,
                           "meta": meta})


def finish_trace(trace: dict, summary: str = "", duration_ms: float | None = None,
                 fallback: bool | None = None) -> dict:
    trace["summary"] = summary
    trace["duration_ms"] = round(duration_ms, 1) if duration_ms is not None else None
    if fallback is not None:
        trace["fallback"] = fallback
    with open(_trace_path(), "a", encoding="utf-8") as fh:
        fh.write(json.dumps(trace, ensure_ascii=False, default=str) + "\n")
    return trace


def list_traces(kind: str | None = None, limit: int = 100) -> list[dict]:
    p = _trace_path()
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        t = json.loads(line)
        if kind is None or t.get("kind") == kind:
            out.append(t)
    return out[-limit:]


def trace_summary(limit: int = 500) -> dict:
    """按 kind 汇总：调用次数、失败数、fallback 数、平均耗时。"""
    traces = list_traces(limit=limit)
    out: dict[str, dict] = {}
    for t in traces:
        k = t.get("kind", "unknown")
        d = out.setdefault(k, {"count": 0, "failed": 0, "fallback": 0,
                               "latency_ms": []})
        d["count"] += 1
        d["failed"] += 1 if any(not s.get("ok", True) for s in t.get("spans", [])) else 0
        d["fallback"] += 1 if t.get("fallback") else 0
        if t.get("duration_ms"):
            d["latency_ms"].append(t["duration_ms"])
    import statistics  # noqa: PLC0415

    for d in out.values():
        d["latency_mean_ms"] = round(statistics.mean(d["latency_ms"]), 1) if d["latency_ms"] else None
        del d["latency_ms"]
    return out
