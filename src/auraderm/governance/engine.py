"""治理引擎：规则执行 → 问题台账 → 质量评分 → 报告落盘（防覆盖）。

报告历史以 append-only 形式写入 `data/governed/quality_reports.parquet`；
当前报告写入 `data/governed/quality_reports/{dataset}_{ts}.json`。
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "report_id": self.report_id,
            "dataset": self.dataset,
            "rule_set": self.rule_set,
            "generated_at": self.generated_at,
            "row_count": self.row_count,
            "score": self.score,
            "dimensions": self.dimensions,
            "results": self.results,
        }

    def to_markdown(self) -> str:
        lines = [f"# 数据质量报告：{self.dataset}", "",
                 f"- 规则集：`{self.rule_set}`｜行数：{self.row_count}｜生成：{self.generated_at}",
                 f"- **质量总分：{self.score}/100**", ""]
        lines.append("| 维度 | 得分 |")
        lines.append("| --- | --- |")
        for d, v in self.dimensions.items():
            lines.append(f"| {d} | {v} |")
        lines.append("")
        lines.append("## 问题台账")
        lines.append("| 规则 | 类别 | 严重级 | 通过 | 违规数 | 违规率 | 说明 |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for r in self.results:
            lines.append(f"| {r.get('rule_id')} | {r.get('category')} | {r.get('severity')} | "
                         f"{'✅' if r.get('passed') else '❌'} | {r.get('violation_count', 0)} | "
                         f"{r.get('violation_rate', 0):.2%} | {str(r.get('message',''))[:80]} |")
        lines.append("")
        lines.append("> 本报告由确定性规则引擎生成；修复建议见各规则 `suggestion`。")
        return "\n".join(lines)


class QualityEngine:
    """对任意 DataFrame 执行规则集并产出 QualityReport。"""

    def __init__(self, rule_set: str = "generic") -> None:
        self.rule_set = rule_set
        self.rules: list[RuleSpec] = load_rule_set(rule_set)

    def run(self, df: pl.DataFrame, dataset: str, *, persist: bool = True,
            record_audit: bool = True) -> QualityReport:
        n = len(df)
        results: list[dict[str, Any]] = []
        for rule in self.rules:
            # naming 规则未指定列时默认覆盖全部列
            if rule.check == "naming" and not rule.columns:
                rule = rule.model_copy(update={"columns": list(df.columns)})
            check_fn = DISPATCH.get(rule.check)
            if check_fn is None:
                continue
            try:
                detail = check_fn(df, rule)
            except Exception as e:  # noqa: BLE001
                detail = {"violation_count": 0, "violation_rate": 0.0, "samples": [],
                          "message": f"规则执行失败: {e}", "passed": False}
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
                "pii_detail": detail.get("pii_detail", []),
            })

        scored = compute_quality_score(results)
        report = QualityReport(
            dataset=dataset,
            rule_set=self.rule_set,
            generated_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
            row_count=n,
            score=scored["total"],
            dimensions=scored["dimensions"],
            results=results,
            report_id=f"{dataset}-{int(time.time()*1000)}",
        )
        if persist:
            self._persist(report, df)
        if record_audit:
            record("govern", dataset, version=self.rule_set,
                   note=f"score={report.score}, rules={len(self.rules)}",
                   config={"rule_set": self.rule_set, "rows": n})
        return report

    def _persist(self, report: QualityReport, df: pl.DataFrame) -> None:
        s = get_settings()
        hist = s.governed_dir / "quality_reports.parquet"
        row = pl.DataFrame([{
            "report_id": report.report_id,
            "dataset": report.dataset,
            "rule_set": report.rule_set,
            "generated_at": report.generated_at,
            "row_count": report.row_count,
            "score": report.score,
            "dimensions": json.dumps(report.dimensions, ensure_ascii=False),
            "data_sha256": _df_sha256(df),
        }])
        if hist.exists():
            old = pl.read_parquet(hist)
            # 防覆盖：同一 report_id 已存在则拒绝
            if report.report_id in set(old["report_id"].to_list()):
                raise RuntimeError(f"报告 {report.report_id} 已存在，拒绝覆盖")
            pl.concat([old, row]).write_parquet(hist)
        else:
            row.write_parquet(hist)
        # 当前快照（带时间戳，天然不可覆盖）
        snap = s.governed_dir / "quality_reports" / f"{report.dataset}_{report.report_id}.json"
        snap.parent.mkdir(parents=True, exist_ok=True)
        snap.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")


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
