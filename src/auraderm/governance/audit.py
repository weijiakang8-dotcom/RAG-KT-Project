"""处理审计与数据血缘：append-only JSONL。

每条审计记录：时间、动作、数据集、版本、输入/输出 SHA256、配置快照、备注。
血缘查询按数据集聚合其处理链。
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from auraderm.config import get_settings


def audit_path() -> Path:
    return get_settings().manifest_dir / "audit.jsonl"


def record(action: str, dataset: str, *, version: str = "", input_sha: str = "",
           output_sha: str = "", config: dict | None = None, note: str = "") -> dict:
    """追加一条审计记录（线程安全地使用文件追加）。"""
    entry = {
        "ts": round(time.time(), 3),
        "action": action,
        "dataset": dataset,
        "version": version,
        "input_sha256": input_sha,
        "output_sha256": output_sha,
        "config": config or {},
        "note": note,
    }
    p = audit_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def read_audit(dataset: str | None = None, limit: int = 200) -> list[dict]:
    p = audit_path()
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if dataset is None or e.get("dataset") == dataset:
            out.append(e)
    return out[-limit:]


def get_lineage(dataset: str) -> list[dict]:
    """返回某数据集的处理链（按时间正序）。"""
    return [e for e in read_audit(dataset) if e.get("action") in {"ingest", "transform", "govern", "train", "evaluate"}]
