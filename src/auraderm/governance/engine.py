"""治理引擎 v2：规则执行 → 三级状态（passed/warning/failed）→ 问题台账 →
质量评分 → 报告落盘（防覆盖）+ data_quality_issues 台账表 + before/after 对比。

报告历史以 append-only 形式写入 `data/governed/quality_reports.parquet`；
完整 run 快照写入 `data/governed/quality_runs/{run_id}.json`；
行级问题写入 `data/governed/data_quality_issues.parquet`（issue_id 唯一防覆盖）。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

import polars as pl

from auraderm.config import get_settings
from auraderm.governance.audit import record
from auraderm.governance.detectors import DISPATCH
from auraderm.governance.rules import RuleSpec, load_rule_set
from auraderm.governance.scoring import compute_quality_score


@dataclass
class QualityReport:
    dataset: str
    rule_set: str
    generated_at: str
    row_count: int
    score: float
    dimensions: dict[str, float]
    results: list[dict[str, Any]]
    report_id: str = field(default="")
    status: str = field(default="passed")  # passed / warning / failed
    summary: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "report_id": self.report_id,
            "dataset": self.dataset,
            "rule_set": self.rule_set,
            "generated_at": self.generated_at,
            "row_count": self.row_count,
            "score": self.score,
            "status": self.status,
            "summary": self.summary,
            "dimensions": self.dimensions,
            "results": self.results,
        }

    def to_markdown(self) -> str:
        lines = [f"# 数据质量报告：{self.dataset}", "",
                 f"- 规则集：`{self.rule_set}`｜行数：{self.row_count}｜生成：{self.generated_at}",
                 f"- **质量总分：{self.score}/100**｜总体状态：**{self.status.upper()}**"
                 f"（passed {self.summary.get('passed', 0)} / warning {self.summary.get('warning', 0)}"
                 f" / failed {self.summary.get('failed', 0)}）", ""]
        lines.append("| 维度 | 得分 |")
        lines.append("| --- | --- |")
        for d, v in self.dimensions.items():
            lines.append(f"| {d} | {v} |")
        lines.append("")
        lines.append("## 问题台账")
        lines.append("| 规则 | 类别 | 严重级 | 状态 | 违规数 | 违规率 | 说明 | 建议 |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for r in self.results:
            lines.append(f"| {r.get('rule_id')} | {r.get('category')} | {r.get('severity')} | "
                         f"{r.get('status', 'passed')} | {r.get('violation_count', 0)} | "
                         f"{r.get('violation_rate', 0):.2%} | {str(r.get('message', ''))[:70]} | "
                         f"{str(r.get('suggestion', ''))[:40]} |")
        lines.append("")
        lines.append("> 本报告由确定性规则引擎生成，不依赖任何 LLM；修复建议见各规则 `suggestion`。")
        return "\n".join(lines)


def _rule_status(passed: bool, severity: str) -> str:
    """三级状态：通过→passed；high 违规→failed；medium/low 违规→warning。"""
    if passed:
        return "passed"
    return "failed" if severity == "high" else "warning"


class QualityEngine:
    """对任意 DataFrame（或表集合）执行规则集并产出 QualityReport。"""

    def __init__(self, rule_set: str = "generic") -> None:
        self.rule_set = rule_set
        self.rules: list[RuleSpec] = load_rule_set(rule_set)

    def run(self, df: pl.DataFrame, dataset: str, *, persist: bool = True,
            record_audit: bool = True, tables: dict[str, pl.DataFrame] | None = None,
            phase: str = "", entity: str = "") -> QualityReport:
        """执行规则。

        tables：跨表检测（外键孤儿）所需的完整表集合；
        phase：治理阶段标记（如 before/after），写入 run 快照；
        entity：实体路由——规则 id 以 `<entity>_` 为前缀时只执行该实体的规则
                （canonical 规则集按实体组织，避免跨表误报）。
        """
        n = len(df)
        results: list[dict[str, Any]] = []
        for rule in self.rules:
            if entity and not rule.id.startswith(entity + "_"):
                continue
            # naming 规则未指定列时默认覆盖全部列
            if rule.check == "naming" and not rule.columns:
                rule = rule.model_copy(update={"columns": list(df.columns)})
            check_fn = DISPATCH.get(rule.check)
            if check_fn is None:
                continue
            try:
                detail = check_fn(df, rule, tables)
            except Exception as e:  # noqa: BLE001
                detail = {"violation_count": 0, "violation_rate": 0.0, "samples": [],
                          "message": f"规则执行失败: {e}", "passed": False}
            status = _rule_status(bool(detail.get("passed", False)), rule.severity)
            results.append({
                "rule_id": rule.id,
                "category": rule.category,
                "severity": rule.severity,
                "check": rule.check,
                "description": rule.description,
                "suggestion": rule.suggestion,
                "violation_count": detail.get("violation_count", 0),
                "violation_rate": detail.get("violation_rate", 0.0),
                "samples": detail.get("samples", []),
                "message": detail.get("message", ""),
                "passed": bool(detail.get("passed", False)),
                "status": status,
                "pii_detail": detail.get("pii_detail", []),
            })

        scored = compute_quality_score(results)
        summary = {
            "passed": sum(1 for r in results if r["status"] == "passed"),
            "warning": sum(1 for r in results if r["status"] == "warning"),
            "failed": sum(1 for r in results if r["status"] == "failed"),
        }
        overall = "failed" if summary["failed"] > 0 else ("warning" if summary["warning"] > 0 else "passed")
        report = QualityReport(
            dataset=dataset,
            rule_set=self.rule_set,
            generated_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
            row_count=n,
            score=scored["total"],
            dimensions=scored["dimensions"],
            results=results,
            report_id=f"{dataset}-{int(time.time()*1000)}",
            status=overall,
            summary=summary,
        )
        if persist:
            self._persist(report, df, phase=phase)
        if record_audit:
            record("govern", dataset, version=self.rule_set,
                   note=f"score={report.score}, status={report.status}, phase={phase}",
                   config={"rule_set": self.rule_set, "rows": n})
        return report

    # ------------------------------------------------------------------
    def _persist(self, report: QualityReport, df: pl.DataFrame, phase: str = "") -> None:
        s = get_settings()
        # 1) 历史表（兼容旧 API/UI 趋势）
        hist = s.governed_dir / "quality_reports.parquet"
        row = pl.DataFrame([{
            "report_id": report.report_id,
            "dataset": report.dataset,
            "rule_set": report.rule_set,
            "generated_at": report.generated_at,
            "row_count": report.row_count,
            "score": report.score,
            "status": report.status,
            "phase": phase,
            "dimensions": json.dumps(report.dimensions, ensure_ascii=False),
            "data_sha256": _df_sha256(df),
        }])
        if hist.exists():
            old = pl.read_parquet(hist)
            if report.report_id in set(old["report_id"].to_list()):
                raise RuntimeError(f"报告 {report.report_id} 已存在，拒绝覆盖")
            pl.concat([old, row]).write_parquet(hist)
        else:
            row.write_parquet(hist)

        # 2) 完整 run 快照（不可覆盖）
        runs_dir = s.governed_dir / "quality_runs"
        runs_dir.mkdir(parents=True, exist_ok=True)
        snap = runs_dir / f"{report.report_id}.json"
        if snap.exists():
            raise RuntimeError(f"run 快照已存在，拒绝覆盖: {snap}")
        snap.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

        # 3) 快照副本（旧路径兼容：quality_reports/<dataset>_<id>.json）
        old_snap_dir = s.governed_dir / "quality_reports"
        old_snap_dir.mkdir(parents=True, exist_ok=True)
        (old_snap_dir / f"{report.dataset}_{report.report_id}.json").write_text(
            json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

        # 4) 问题台账落表（data_quality_issues，issue_id 防覆盖）
        issues = [
            r for r in report.results if r["status"] in ("failed", "warning") and r["violation_count"] > 0
        ]
        if issues:
            issue_rows = []
            for idx, r in enumerate(issues):
                issue_rows.append({
                    "issue_id": f"{report.report_id}-{idx}",
                    "source": "synthetic.aura_clinic" if report.dataset.startswith(("clinic", "aura", "customers")) else report.dataset,
                    "table_name": report.dataset,
                    "field": r.get("rule_id", ""),
                    "issue_type": r.get("check", "unknown"),
                    "severity": r.get("severity", "medium"),
                    "status": "open",
                    "discovered_at": report.generated_at,
                    "fix_record": "",
                    "violation_count": r.get("violation_count", 0),
                    "suggestion": r.get("suggestion", ""),
                })
            issues_path = s.governed_dir / "data_quality_issues.parquet"
            new_df = pl.DataFrame(issue_rows)
            if issues_path.exists():
                old_issues = pl.read_parquet(issues_path)
                overlap = set(old_issues["issue_id"].to_list()) & set(new_df["issue_id"].to_list())
                if overlap:
                    raise RuntimeError(f"问题台账 issue_id 冲突: {sorted(overlap)[:3]}...")
                pl.concat([old_issues, new_df]).write_parquet(issues_path)
            else:
                new_df.write_parquet(issues_path)


def _df_sha256(df: pl.DataFrame) -> str:
    import hashlib
    import io

    buf = io.BytesIO()
    df.write_parquet(buf)
    return hashlib.sha256(buf.getvalue()).hexdigest()


def load_quality_history(dataset: str | None = None) -> pl.DataFrame:
    """读取质量报告历史（用于趋势图）。"""
    p = get_settings().governed_dir / "quality_reports.parquet"
    if not p.exists():
        return pl.DataFrame({"dataset": [], "generated_at": [], "score": []})
    df = pl.read_parquet(p)
    return df.filter(pl.col("dataset") == dataset) if dataset else df


def list_quality_runs(dataset: str | None = None) -> list[dict]:
    """列出全部质量 run（按时间倒序）。"""
    runs_dir = get_settings().governed_dir / "quality_runs"
    if not runs_dir.exists():
        return []
    out = []
    for p in sorted(runs_dir.glob("*.json"), reverse=True):
        d = json.loads(p.read_text(encoding="utf-8"))
        if dataset is None or d.get("dataset") == dataset:
            out.append(d)
    return out


def get_quality_run(run_id: str) -> dict:
    p = get_settings().governed_dir / "quality_runs" / f"{run_id}.json"
    if not p.exists():
        raise FileNotFoundError(f"质量 run 不存在: {run_id}")
    return json.loads(p.read_text(encoding="utf-8"))


def compare_runs(before: QualityReport | dict, after: QualityReport | dict) -> dict:
    """治理前后对比：分数/状态/各规则变化。"""
    b = before.to_dict() if isinstance(before, QualityReport) else before
    a = after.to_dict() if isinstance(after, QualityReport) else after
    b_rules = {r["rule_id"]: r for r in b.get("results", [])}
    a_rules = {r["rule_id"]: r for r in a.get("results", [])}
    fixed: list[dict] = []
    regressed: list[dict] = []
    unchanged: list[dict] = []
    for rid, br in b_rules.items():
        ar = a_rules.get(rid)
        if ar is None:
            continue
        b_ok = br["status"] == "passed"
        a_ok = ar["status"] == "passed"
        if not b_ok and a_ok:
            fixed.append({"rule_id": rid, "before": br["status"], "after": ar["status"]})
        elif b_ok and not a_ok:
            regressed.append({"rule_id": rid, "before": br["status"], "after": ar["status"]})
        else:
            unchanged.append({"rule_id": rid, "status": ar["status"]})
    return {
        "before": {"score": b["score"], "status": b["status"], "failed": b.get("summary", {}).get("failed", 0),
                   "warning": b.get("summary", {}).get("warning", 0)},
        "after": {"score": a["score"], "status": a["status"], "failed": a.get("summary", {}).get("failed", 0),
                  "warning": a.get("summary", {}).get("warning", 0)},
        "score_delta": round(a["score"] - b["score"], 2),
        "fixed_rules": fixed,
        "regressed_rules": regressed,
        "unchanged_count": len(unchanged),
    }


def load_issue_ledger(status: str | None = None) -> pl.DataFrame:
    """读取问题台账（data_quality_issues）。"""
    p = get_settings().governed_dir / "data_quality_issues.parquet"
    if not p.exists():
        return pl.DataFrame({"issue_id": [], "table_name": [], "status": []})
    df = pl.read_parquet(p)
    return df.filter(pl.col("status") == status) if status else df
