"""分析指标（DuckDB）与报告生成测试（合成数据）。"""

from __future__ import annotations

from auraderm.analytics.metrics import (
    conversion_summary,
    monthly_trends,
    patient_summary,
    procedure_summary,
    satisfaction_summary,
)
from auraderm.analytics.reports import generate_markdown_report, render_metric_tables
from auraderm.synthetic.generator import write_clinic_dataset


def test_metrics_on_synthetic(tmp_settings):
    write_clinic_dataset(seed=11, n_patients=60, n_procedures=120)
    pm = patient_summary()
    assert pm.get("synthetic") is True
    assert pm["total_patients"] > 0
    pr = procedure_summary()
    assert pr["total_procedures"] > 0
    assert pr["by_category"]
    sa = satisfaction_summary()
    assert "avg_satisfaction" in sa
    cv = conversion_summary()
    assert 0 <= float(cv["overall_conversion"]) <= 100
    mt = monthly_trends()
    assert mt["monthly"]


def test_report_generation(tmp_settings):
    write_clinic_dataset(seed=12, n_patients=30, n_procedures=60)
    md = generate_markdown_report(include_charts=False)
    assert "AuraDerm 经营分析报告" in md
    assert "演示数据" in md
    metrics = {"patient": patient_summary()}
    t = render_metric_tables(metrics)
    assert "客户统计" in t
