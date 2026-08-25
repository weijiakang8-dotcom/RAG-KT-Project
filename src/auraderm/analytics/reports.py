"""确定性报告生成：指标 + 图表 → Markdown/HTML 报告（时间戳防覆盖）。"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from auraderm.analytics.metrics import (
    conversion_summary,
    monthly_trends,
    patient_summary,
    procedure_summary,
    quality_trend,
    satisfaction_summary,
)
from auraderm.config import get_settings


def _fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:,.2f}"
    return str(v)


def render_metric_tables(metrics: dict[str, dict]) -> str:
    lines: list[str] = []
    for title, key in [
        ("客户统计", "patient"), ("项目统计", "procedure"), ("满意度", "satisfaction"),
        ("转化", "conversion"), ("月度趋势", "monthly"),
    ]:
        m = metrics.get(key)
        if not m or "error" in m:
            continue
        lines.append(f"## {title}")
        if m.get("synthetic"):
            lines.append("> ⚠️ 演示数据（synthetic=true），不代表真实机构。")
        for k, v in m.items():
            if k == "synthetic" or v is None:
                continue
            if isinstance(v, list):
                if not v:
                    continue
                if isinstance(v[0], dict):
                    cols = list(v[0].keys())
                    lines.append("| " + " | ".join(cols) + " |")
                    lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
                    for row in v:
                        lines.append("| " + " | ".join(_fmt(row.get(c)) for c in cols) + " |")
                else:
                    lines.append("- " + ", ".join(_fmt(x) for x in v))
            else:
                lines.append(f"- {k}: {_fmt(v)}")
        lines.append("")
    return "\n".join(lines)


def generate_markdown_report(include_charts: bool = True) -> str:
    """汇总报告（确定性；图表为 matplotlib PNG 路径引用）。"""
    s = get_settings()
    metrics = {
        "patient": patient_summary(),
        "procedure": procedure_summary(),
        "satisfaction": satisfaction_summary(),
        "conversion": conversion_summary(),
        "monthly": monthly_trends(),
        "quality": quality_trend(),
    }
    lines = [
        "# AuraDerm 经营分析报告",
        "",
        f"> 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}｜生成方式：确定性模板（无 LLM）",
        "> 数据来源：合成演示数据（`synthetic=true`）。模型评估等真实结论见实验登记。",
        "",
    ]
    lines.append(render_metric_tables(metrics))

    qt = metrics["quality"]
    if qt.get("history"):
        lines.append("## 数据质量趋势")
        lines.append("| 数据集 | 时间 | 总分 |")
        lines.append("| --- | --- | --- |")
        for h in qt["history"]:
            lines.append(f"| {h['dataset']} | {h['generated_at']} | {h['score']} |")

    fig_dir = s.governed_dir / "quality_reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    if include_charts:
        from auraderm.analytics.visuals import (
            monthly_revenue_chart,
            quality_trend_chart,
            satisfaction_hist_chart,
        )

        paths = [
            monthly_revenue_chart(metrics["monthly"], fig_dir),
            satisfaction_hist_chart(metrics["satisfaction"], fig_dir),
            quality_trend_chart(qt, fig_dir),
        ]
        lines.append("## 图表")
        for p in paths:
            if p:
                lines.append(f"- `{p.name}`")
    return "\n".join(lines)


def save_report(md: str, name: str = "operations_report") -> Path:
    """保存报告（时间戳命名，不覆盖旧报告）。"""
    s = get_settings()
    out_dir = s.governed_dir / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d-%H%M%S")
    p = out_dir / f"{name}_{ts}.md"
    p.write_text(md, encoding="utf-8")
    return p
