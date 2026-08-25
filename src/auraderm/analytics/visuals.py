"""报告图表（matplotlib，确定性种子）。"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from auraderm.utils import setup_cjk_font  # noqa: E402

setup_cjk_font()
import matplotlib.pyplot as plt  # noqa: E402


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return path


def monthly_revenue_chart(monthly: dict, out_dir: Path) -> Path | None:
    if not monthly or "monthly" not in monthly or not monthly["monthly"]:
        return None
    rows = monthly["monthly"]
    months = [r.get("ym") or r.get("month") for r in rows]
    revenue = [float(r.get("revenue", 0) or 0) for r in rows]
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(months, revenue, marker="o", linewidth=2)
    ax.set_title("月度营收趋势（演示数据）")
    ax.set_ylabel("营收（元）")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    return _save(fig, out_dir / "monthly_revenue.png")


def satisfaction_hist_chart(sat: dict, out_dir: Path) -> Path | None:
    if not sat or "distribution" not in sat or not sat["distribution"]:
        return None
    dist = sat["distribution"]
    scores = [int(r["satisfaction"]) for r in dist]
    counts = [int(r["c"]) for r in dist]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(scores, counts, color="#4C9F70")
    ax.set_title("满意度分布（演示数据）")
    ax.set_xlabel("满意度（1-5）")
    ax.set_ylabel("数量")
    fig.tight_layout()
    return _save(fig, out_dir / "satisfaction_hist.png")


def quality_trend_chart(qt: dict, out_dir: Path) -> Path | None:
    history = (qt or {}).get("history") or []
    if not history:
        return None
    datasets = sorted({h["dataset"] for h in history})
    fig, ax = plt.subplots(figsize=(8, 3.5))
    for ds in datasets:
        pts = [(h["generated_at"][:19], h["score"]) for h in history if h["dataset"] == ds]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=ds)
    ax.set_title("数据质量评分趋势")
    ax.set_ylabel("质量分")
    ax.legend()
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    return _save(fig, out_dir / "quality_trend.png")
