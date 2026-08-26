"""治理引擎 v2（canonical）与合成数据生成器测试。"""

from __future__ import annotations

import polars as pl
import pytest

from auraderm.governance.engine import QualityEngine, load_quality_history
from auraderm.synthetic.generator import (
    generate_clinic_dataset,
    generate_synthetic_images,
    write_clinic_dataset,
)


def test_engine_report_and_three_level_status(tmp_settings):
    df = pl.DataFrame({
        "customer_id": ["P1", "P1", "P2"],
        "age": [30, None, 200],
        "phone": ["13812345678", "13812345678", None],
        "consent_status": ["granted", "granted", "maybe"],
        "source_channel": ["微信", "微信", "电话"],
        "first_consult_date": ["2024-01-01", "2024-01-02", "2024-01-03"],
    })
    engine = QualityEngine(rule_set="clinic_canonical")
    report = engine.run(df, "test_clinic", entity="customers")
    assert 0 <= report.score <= 100
    assert set(report.dimensions) == {"completeness", "uniqueness", "validity", "consistency", "privacy"}
    statuses = {r["status"] for r in report.results}
    assert "passed" in statuses  # channel/date 合法 → passed
    assert "failed" in statuses  # customers_pk / customers_consent_enum 均为 high 违规
    # 三级状态映射：high 违规 → failed；medium/low 违规 → warning
    missing_age = next(r for r in report.results if r["rule_id"] == "customers_missing_age")
    assert missing_age["status"] == "warning"  # low 严重度 → warning
    # 历史已持久化
    assert load_quality_history("test_clinic").height >= 1


def test_engine_duplicate_report_id_guard(tmp_settings):
    df = pl.DataFrame({"a": [1, 2]})
    engine = QualityEngine(rule_set="generic")
    r1 = engine.run(df, "g1")
    with pytest.raises(RuntimeError):
        engine._persist(r1, df)  # 同一 report_id 重复持久化必须拒绝


def test_fk_orphan_and_time_logic_detectors():
    from auraderm.governance.detectors import fk_orphan, time_logic
    from auraderm.governance.rules import RuleSpec

    staff = pl.DataFrame({"staff_id": ["S001", "S002"]})
    appts = pl.DataFrame({
        "appointment_id": ["A1", "A2"],
        "consultant_id": ["S001", "S999"],  # S999 为孤儿
        "scheduled_time": ["2024-01-01 10:00", "2024-01-02 10:00"],
        "arrival_time": ["2024-01-01 10:30", "2024-01-01 09:00"],  # 早于预约
    })
    r1 = fk_orphan(appts, RuleSpec(id="fk", category="consistency", severity="high",
                                   check="fk_orphan", columns=["consultant_id"],
                                   params={"ref_table": "staff", "ref_col": "staff_id"}),
                   {"staff": staff})
    assert r1["violation_count"] == 1
    r2 = time_logic(appts, RuleSpec(id="tl", category="validity", severity="high",
                                    check="time_logic", columns=["scheduled_time"],
                                    params={"before": "scheduled_time", "after": "arrival_time"}), None)
    assert r2["violation_count"] == 1


def test_synthetic_generator_deterministic_and_injections():
    a = generate_clinic_dataset(seed=42, n_customers=50, n_treatments=100)
    b = generate_clinic_dataset(seed=42, n_customers=50, n_treatments=100)
    assert a["customers"].equals(b["customers"])
    assert a["appointments"].equals(b["appointments"])
    # 注入生效
    df = a["customers"]
    assert df["age"].null_count() > 0
    assert df.filter(pl.col("customer_id").is_duplicated()).height > 0
    assert df["consent_status"].cast(pl.String).is_in(["granted", "withdrawn", "pending"]).not_().any()
    appts = a["appointments"]
    assert appts["appointment_id"].is_duplicated().any()  # 重复预约注入
    # 外键孤儿注入（consultant_id 超出 staff 范围）
    valid = set(a["staff"]["staff_id"].to_list())
    assert appts["consultant_id"].is_in(list(valid)).not_().any()


def test_synthetic_write_and_manifest(tmp_settings):
    paths = write_clinic_dataset(seed=1, n_customers=30, n_treatments=60)
    assert (tmp_settings.synthetic_dir / "manifest.json").exists()
    import json

    m = json.loads((tmp_settings.synthetic_dir / "manifest.json").read_text(encoding="utf-8"))
    assert m["synthetic"] is True
    assert m["seed"] == 1
    assert m["schema_version"] == "2.0.0"
    assert "disclaimer" in m
    for _k, p in paths.items():
        assert p.exists()


def test_synthetic_images():
    imgs, labels = generate_synthetic_images(32, 28, classes=2, seed=3)
    assert imgs.shape == (32, 28, 28, 3)
    assert labels.shape == (32,)
    assert set(labels.tolist()) == {0, 1}


def test_standardization_fixes(tmp_settings):
    from auraderm.governance.fixes import (
        fix_appointments,
        fix_consultations,
        fix_customers,
        fix_follow_ups,
        fix_treatments,
        run_standardization,
    )

    paths = write_clinic_dataset(seed=5, n_customers=40, n_treatments=80)
    customers = fix_customers(pl.read_csv(paths["customers"]))
    valid_c = customers["customer_id"]
    staff = pl.read_csv(paths["staff"])
    valid_s = staff["staff_id"]
    # 客户：去重 + 掩码 + age_group 派生
    assert not customers["customer_id"].is_duplicated().any()
    assert not customers["phone"].str.contains(r"1[3-9]\d{9}").any()
    assert "age_group" in customers.columns
    assert customers["consent_status"].cast(pl.String).is_in(["granted", "withdrawn", "pending"]).all()
    # 预约：去重 + 孤儿剔除 + 时间逻辑修复
    appts = fix_appointments(pl.read_csv(paths["appointments"]), valid_s)
    assert not appts["appointment_id"].is_duplicated().any()
    assert appts["consultant_id"].is_in(valid_s).all()
    # 咨询：bool 规范化 + 孤儿剔除
    consults = fix_consultations(pl.read_csv(paths["consultations"]), valid_c)
    assert consults["converted"].dtype == pl.Boolean
    assert consults["customer_id"].is_in(valid_c).all()
    # 治疗：枚举规范化 + 孤儿剔除
    treats = fix_treatments(pl.read_csv(paths["treatments"]), valid_s)
    assert treats["practitioner_id"].is_in(valid_s).all()
    # 随访：满意度越界置 NULL
    fus = fix_follow_ups(pl.read_csv(paths["follow_ups"]))
    assert (fus["satisfaction"].is_null() | fus["satisfaction"].is_between(1, 5)).all()
    assert fus["revisit"].dtype == pl.Boolean

    # 端到端修复
    fixed = run_standardization()
    assert set(fixed) >= {"customers", "appointments", "consultations", "treatments", "follow_ups"}


def test_before_after_comparison(tmp_settings):
    """治理前后对比：修复后分数提升、failed 规则减少。"""
    from auraderm.governance.engine import compare_runs
    from auraderm.governance.fixes import run_standardization

    paths = write_clinic_dataset(seed=7, n_customers=60, n_treatments=120)
    tables = {name: pl.read_csv(p) for name, p in paths.items()}
    engine = QualityEngine("clinic_canonical")
    before = engine.run(tables["appointments"], "appointments", tables=tables, entity="appointments")
    run_standardization()
    fixed_tables = {name: pl.read_parquet(
        tmp_settings.synthetic_dir / "governed" / f"{name}.parquet") for name in ["appointments"]}
    after = engine.run(fixed_tables["appointments"], "appointments(修复后)",
                       tables=fixed_tables, entity="appointments")
    cmp = compare_runs(before, after)
    assert cmp["score_delta"] > 0
    assert cmp["after"]["failed"] <= cmp["before"]["failed"]
