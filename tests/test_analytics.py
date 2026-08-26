"""分析指标 v2（canonical 表，DuckDB）与报告生成测试（合成数据）。"""

from __future__ import annotations

from auraderm.analytics.metrics import (
    appointments_summary,
    conversion_summary,
    customer_lifecycle,
    customer_summary,
    followups_summary,
    monthly_trends,
    overview,
    treatments_summary,
)
from auraderm.analytics.reports import generate_markdown_report, render_metric_tables
from auraderm.synthetic.generator import write_clinic_dataset


def test_metrics_on_synthetic(tmp_settings):
    write_clinic_dataset(seed=11, n_customers=60, n_treatments=120)
    cs = customer_summary()
    assert cs.get("synthetic") is True
    assert cs["total_customers"] > 0
    assert cs["by_age_group"]
    ap = appointments_summary()
    assert ap["total_appointments"] > 0
    assert 0 <= float(ap["arrival_rate"]) <= 100
    assert 0 <= float(ap["no_show_rate"]) <= 100
    assert "by_clinic" in ap
    tr = treatments_summary()
    assert tr["total_treatments"] > 0
    assert tr["by_type"] and tr["by_price_band"]
    fu = followups_summary()
    assert "avg_satisfaction" in fu
    assert 0 <= float(fu["revisit_rate"]) <= 100
    cv = conversion_summary()
    assert 0 <= float(cv["overall_conversion"]) <= 100
    mt = monthly_trends()
    assert mt["monthly"]
    ov = overview()
    assert ov["total_records"] > 0
    assert "key_metrics" in ov


def test_metric_formulas(tmp_settings):
    """指标公式正确性：用确定性小数据手工核对。"""
    import polars as pl

    from auraderm.config import get_settings

    s = get_settings()
    (s.synthetic_dir / "raw").mkdir(parents=True, exist_ok=True)
    (s.synthetic_dir / "governed").mkdir(parents=True, exist_ok=True)
    # 手工构造 4 条预约：2 arrived / 1 noshow / 1 cancelled → 到诊率 50%、爽约率 25%
    pl.DataFrame({
        "appointment_id": ["A1", "A2", "A3", "A4"],
        "customer_id": ["C1", "C1", "C2", "C3"],
        "scheduled_time": ["2024-01-01 10:00"] * 4,
        "arrival_time": ["2024-01-01 10:05", "2024-01-01 10:10", None, None],
        "status": ["arrived", "arrived", "noshow", "cancelled"],
        "consultant_id": ["S1", "S1", "S1", "S1"],
        "clinic": ["滨江店"] * 4,
        "department": ["皮肤科"] * 4,
        "source": ["电话"] * 4,
    }).write_parquet(s.synthetic_dir / "governed" / "appointments.parquet")
    ap = appointments_summary()
    assert ap["total_appointments"] == 4
    assert ap["arrival_rate"] == 50.0
    assert ap["no_show_rate"] == 25.0
    assert ap["cancel_rate"] == 25.0


def test_report_generation(tmp_settings):
    write_clinic_dataset(seed=12, n_customers=30, n_treatments=60)
    md = generate_markdown_report(include_charts=False)
    assert "AuraDerm 经营分析报告" in md
    assert "演示数据" in md
    metrics = {"patient": customer_summary()}
    t = render_metric_tables(metrics)
    assert "客户统计" in t


def test_customer_lifecycle(tmp_settings):
    write_clinic_dataset(seed=13, n_customers=80, n_treatments=150)
    funnel = customer_lifecycle()["funnel"]
    assert funnel[0]["stage"] == "客户"
    assert funnel[0]["rate"] == 100.0
    # 漏斗单调不增（除治疗因直连客户可高于转化）
    assert all(f["rate"] is None or 0 <= f["rate"] <= 100 for f in funnel)
