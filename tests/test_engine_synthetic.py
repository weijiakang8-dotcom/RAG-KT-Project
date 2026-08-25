"""治理引擎（评分/报告/审计）与合成数据生成器测试。"""

from __future__ import annotations

import polars as pl
import pytest

from auraderm.governance.engine import QualityEngine, load_quality_history
from auraderm.synthetic.generator import (
    generate_clinic_dataset,
    generate_synthetic_images,
    write_clinic_dataset,
)


def test_engine_report(tmp_settings):
    df = pl.DataFrame({
        "patient_id": ["P1", "P1", "P2"],
        "age": [30, None, 200],
        "phone": ["13812345678", "13812345678", None],
        "first_visit_date": ["2024-01-01", "2024/01/02", "20240303"],
        "notes": ["a", "b 电话 13911112222", "c"],
    })
    engine = QualityEngine(rule_set="clinic_operations")
    report = engine.run(df, "test_clinic")
    assert 0 <= report.score <= 100
    assert set(report.dimensions) == {"completeness", "uniqueness", "validity", "consistency", "privacy"}
    failing = [r for r in report.results if not r["passed"]]
    assert any(r["rule_id"] == "dup_patient" for r in failing)
    assert any(r["rule_id"] == "pii_notes" for r in failing)
    # 历史已持久化
    hist = load_quality_history("test_clinic")
    assert hist.height >= 1
    # 报告不可覆盖：同一 report_id 拒绝

    assert report.report_id


def test_engine_duplicate_report_id_guard(tmp_settings):
    df = pl.DataFrame({"a": [1, 2]})
    engine = QualityEngine(rule_set="generic")
    r1 = engine.run(df, "g1")
    with pytest.raises(RuntimeError):
        engine._persist(r1, df)  # 同一 report_id 重复持久化必须拒绝


def test_synthetic_generator_deterministic():
    a = generate_clinic_dataset(seed=42, n_patients=50, n_procedures=100)
    b = generate_clinic_dataset(seed=42, n_patients=50, n_procedures=100)
    assert a["patients"].equals(b["patients"])
    assert a["procedures"].equals(b["procedures"])
    # 注入生效：应有缺失、重复、PII、日期变体
    df = a["patients"]
    assert df["age"].null_count() > 0
    assert df.filter(pl.col("patient_id").is_duplicated()).height > 0
    assert df["notes"].str.contains("1[3-9]\\d{9}").any()
    assert not df["first_visit_date"].str.contains(r"^\d{4}-\d{2}-\d{2}$").all()


def test_synthetic_write_and_manifest(tmp_settings):
    paths = write_clinic_dataset(seed=1, n_patients=30, n_procedures=60)
    assert (tmp_settings.synthetic_dir / "manifest.json").exists()
    import json

    m = json.loads((tmp_settings.synthetic_dir / "manifest.json").read_text(encoding="utf-8"))
    assert m["synthetic"] is True
    assert m["seed"] == 1
    assert "disclaimer" in m
    for _k, p in paths.items():
        assert p.exists()


def test_synthetic_images():
    imgs, labels = generate_synthetic_images(32, 28, classes=2, seed=3)
    assert imgs.shape == (32, 28, 28, 3)
    assert labels.shape == (32,)
    assert set(labels.tolist()) == {0, 1}


def test_standardization_fixes(tmp_settings):
    from auraderm.governance.fixes import fix_patients, fix_procedures

    paths = write_clinic_dataset(seed=5, n_patients=40, n_procedures=80)
    import polars as pl  # noqa: PLC0415

    df = pl.read_csv(paths["patients"])
    fixed = fix_patients(df)
    # 去重后 patient_id 唯一
    assert not fixed["patient_id"].is_duplicated().any()
    # 列名 snake_case
    assert "patient_name" in fixed.columns and "patientName" not in fixed.columns
    # 日期已统一 ISO
    assert fixed["first_visit_date"].str.contains(r"^\d{4}-\d{2}-\d{2}$").all()
    # 手机已掩码
    assert not fixed["phone"].str.contains(r"1[3-9]\d{9}").any()

    procs = pl.read_csv(paths["procedures"])
    fixed_p = fix_procedures(procs)
    assert fixed_p["price"].dtype == pl.Float64
    # 名称已规范化（无变体残留）
    from auraderm.synthetic.generator import PROCEDURE_ALIASES

    raw_names = set(PROCEDURE_ALIASES)
    assert set(fixed_p["procedure_name"].unique().to_list()).issubset(raw_names)
