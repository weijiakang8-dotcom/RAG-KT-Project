"""可观测性适配层：Langfuse（若配置凭据）→ 本地 append-only tracing（默认兜底）。

- 环境变量 AURADERM_LANGFUSE_PUBLIC_KEY / AURADERM_LANGFUSE_SECRET_KEY /
  AURADERM_LANGFUSE_HOST（默认 http://127.0.0.1:3010）配置时，真实写入 Langfuse；
- 未配置时自动降级为本地 tracing（data/governed/traces.jsonl），保证链路可追踪；
- Langfuse 本地服务启动方式见 docs/observability.md。
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

_host = os.environ.get("AURADERM_LANGFUSE_HOST", "http://127.0.0.1:3010")
_pub = os.environ.get("AURADERM_LANGFUSE_PUBLIC_KEY", "")
_sec = os.environ.get("AURADERM_LANGFUSE_SECRET_KEY", "")

_use_langfuse = bool(_pub and _sec)
_client = None
if _use_langfuse:
    try:
        from langfuse import Langfuse  # noqa: PLC0415

        _client = Langfuse(public_key=_pub, secret_key=_sec, host=_host)
        logger.info("Langfuse 已启用: %s", _host)
    except Exception as e:  # noqa: BLE001
        logger.warning("Langfuse 初始化失败，降级本地 tracing: %s", e)
        _use_langfuse = False


def is_langfuse() -> bool:
    return _use_langfuse


def record_trace(kind: str, session_id: str, spans: list[dict], summary: str,
                 fallback: bool | None = None, meta: dict | None = None) -> None:
    """统一写入入口：Langfuse（可用时）→ 本地 JSONL。"""
    if _use_langfuse and _client is not None:
        try:
            name = f"{kind}-{session_id}"
            with _client.start_trace(name=name, session_id=session_id, metadata=meta or {}) as trace:
                for s in spans:
                    trace.span(name=s.get("name", "step"),
                               metadata={"ok": s.get("ok", True),
                                         "latency_ms": s.get("latency_ms"),
                                         **(s.get("meta") or {})})
                trace.update(output=summary[:400], metadata={"fallback": fallback})
            _client.flush()
            return
        except Exception as e:  # noqa: BLE001
            logger.warning("Langfuse 写入失败，降级本地: %s", e)
    # 本地兜底
    from auraderm.observability.trace import add_span, finish_trace, start_trace  # noqa: PLC0415

    tr = start_trace(kind, session_id=session_id, **(meta or {}))
    for s in spans:
        add_span(tr, s.get("name", "step"), ok=s.get("ok", True),
                 latency_ms=s.get("latency_ms"), **(s.get("meta") or {}))
    finish_trace(tr, summary=summary[:120], fallback=fallback)
