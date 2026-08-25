"""实验登记器：不可变 run 目录 + append-only 指标 + 防覆盖汇总。

设计取舍（对比 MLflow）：单机、GB 级项目用 JSONL + 文件系统即可实现
可审计的配置/数据版本/指标/产物登记，且结果不可静默覆盖。详见
docs/TECH_STACK.md 的取舍说明。
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from auraderm.config import get_settings

logger = logging.getLogger(__name__)


def git_sha() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:  # noqa: BLE001
        pass
    return "unknown"


class RunRegistry:
    """实验登记器。所有路径：`experiments/runs/<task>/<run_id>/`。"""

    def __init__(self, base: Path | None = None) -> None:
        self.base = base or (get_settings().experiments_dir / "runs")
        self.base.mkdir(parents=True, exist_ok=True)

    def start(self, task: str, config: dict, data_versions: dict | None = None) -> str:
        """创建新 run。run_id 带时间戳与随机后缀；目录已存在则拒绝。"""
        run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + hashlib.sha256(
            f"{task}{time.time()}{config}".encode()).hexdigest()[:4]
        run_dir = self.base / task / run_id
        if run_dir.exists():
            raise RuntimeError(f"run 目录已存在，拒绝覆盖: {run_dir}")
        run_dir.mkdir(parents=True)
        import platform
        import sys

        env = {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "git_sha": git_sha(),
        }
        try:
            import torch

            env["torch"] = torch.__version__
            env["mps"] = bool(torch.backends.mps.is_available())
        except Exception:  # noqa: BLE001
            pass
        manifest = {
            "run_id": run_id,
            "task": task,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "config": config,
            "data_versions": data_versions or {},
            "env": env,
        }
        (run_dir / "run.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("新建实验 %s/%s", task, run_id)
        return run_id

    def run_dir(self, task: str, run_id: str) -> Path:
        p = self.base / task / run_id
        if not p.exists():
            raise FileNotFoundError(f"run 不存在: {p}")
        return p

    def metric(self, task: str, run_id: str, key: str, value: Any, step: int | None = None) -> None:
        p = self.run_dir(task, run_id) / "metrics.jsonl"
        with open(p, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"key": key, "value": value, "step": step}, ensure_ascii=False) + "\n")

    def artifact(self, task: str, run_id: str, src: Path) -> Path:
        """复制产物进 run 目录并登记 sha256（不可变）。"""
        d = self.run_dir(task, run_id) / "artifacts"
        d.mkdir(exist_ok=True)
        dst = d / src.name
        if dst.exists():
            raise RuntimeError(f"产物已存在，拒绝覆盖: {dst}")
        shutil.copy2(src, dst)
        sha = hashlib.sha256(dst.read_bytes()).hexdigest()
        reg = d / "artifacts.jsonl"
        with open(reg, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"name": src.name, "sha256": sha, "size": dst.stat().st_size}) + "\n")
        return dst

    def finalize(self, task: str, run_id: str, summary: dict) -> None:
        """写入 summary.json 并登记到聚合 CSV（(task,run_id) 唯一，防覆盖）。"""
        d = self.run_dir(task, run_id)
        sp = d / "summary.json"
        if sp.exists():
            raise RuntimeError(f"summary 已存在，拒绝覆盖: {sp}")
        sp.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

        agg = get_settings().experiments_dir / "results_summary.csv"
        exists = agg.exists()
        with open(agg, "a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            if not exists:
                w.writerow(["task", "run_id", "summary"])
            w.writerow([task, run_id, json.dumps(summary, ensure_ascii=False)])
        logger.info("实验 %s/%s 已完结并登记", task, run_id)

    def list_runs(self, task: str | None = None) -> list[dict]:
        out = []
        for task_dir in sorted(self.base.iterdir()) if self.base.exists() else []:
            if not task_dir.is_dir():
                continue
            if task and task_dir.name != task:
                continue
            for run_dir in sorted(task_dir.iterdir()):
                if not run_dir.is_dir():
                    continue
                try:
                    m = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
                except Exception:  # noqa: BLE001
                    m = {"run_id": run_dir.name}
                summary = {}
                sp = run_dir / "summary.json"
                if sp.exists():
                    summary = json.loads(sp.read_text(encoding="utf-8"))
                out.append({"task": task_dir.name, "run_id": run_dir.name,
                            "config": m.get("config", {}), "summary": summary,
                            "created_at": m.get("created_at", "")})
        return out

    def show(self, task: str, run_id: str) -> dict:
        d = self.run_dir(task, run_id)
        out: dict[str, Any] = {"run": json.loads((d / "run.json").read_text(encoding="utf-8"))}
        mp = d / "metrics.jsonl"
        if mp.exists():
            out["metrics"] = [json.loads(line) for line in mp.read_text(encoding="utf-8").splitlines() if line.strip()]
        sp = d / "summary.json"
        if sp.exists():
            out["summary"] = json.loads(sp.read_text(encoding="utf-8"))
        ap = d / "artifacts" / "artifacts.jsonl"
        if ap.exists():
            out["artifacts"] = [json.loads(line) for line in ap.read_text(encoding="utf-8").splitlines() if line.strip()]
        return out
