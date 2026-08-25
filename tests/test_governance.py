"""数据质量检测器与标准化测试。"""

from __future__ import annotations

import polars as pl

from auraderm.governance.detectors import (
    category_in,
    date_format,
    missing_rate,
    outlier_iqr,
    pii_check,
    range_check,
    type_number,
    unique_subset,
)
from auraderm.governance.standardization import (
    mask_value,
    normalize_category,
    normalize_date,
    to_snake_case,
)


def test_missing_rate(synthetic_patients_df):
    r = missing_rate(synthetic_patients_df, "age", {"max_rate": 0.2})
    assert r["violation_count"] == 1
    assert r["violation_rate"] == 0.2
    assert r["passed"] is True  # 阈值 20%


def test_duplicate_detection(synthetic_patients_df):
    r = unique_subset(synthetic_patients_df, ["patient_id"], {})
    assert r["violation_count"] == 1  # P001 出现两次
    assert r["passed"] is False


def test_range(synthetic_patients_df):
    r = range_check(synthetic_patients_df, "age", {"min": 0, "max": 120})
    assert r["violation_count"] == 1  # 150


def test_type_number(synthetic_patients_df):
    r = type_number(synthetic_patients_df, "phone", {})
    assert r["violation_count"] == 1  # "unknown"


def test_category_in(synthetic_patients_df):
    r = category_in(synthetic_patients_df, "gender", {"values": ["male", "female"]})
    assert r["passed"] is False  # 列不存在视为不通过
    # 正确场景
    df2 = synthetic_patients_df.with_columns(pl.lit("female").alias("gender"))
    r2 = category_in(df2, "gender", {"values": ["male", "female"]})
    assert r2["passed"] is True


def test_outlier_iqr():
    df = pl.DataFrame({"v": list(range(1, 101)) + [9999]})
    r = outlier_iqr(df, "v", {"factor": 3.0})
    assert r["violation_count"] == 1
    assert r["passed"] is False


def test_pii(synthetic_patients_df):
    r = pii_check(synthetic_patients_df, ["notes", "phone"], {"pii_types": ["phone_cn", "email"]})
    assert r["violation_count"] >= 2  # 13711112222 + ok@example.com
    assert r["passed"] is False


def test_date_format(synthetic_patients_df):
    r = date_format(synthetic_patients_df, "first_visit_date", {"format": "iso"})
    assert r["violation_count"] == 3  # 2024/02/02、2024年3月3日、20240304 非 ISO
    assert r["passed"] is False


def test_normalize_date():
    assert normalize_date("2024-03-15") == "2024-03-15"
    assert normalize_date("2024/3/15") == "2024-03-15"
    assert normalize_date("20240315") == "2024-03-15"
    assert normalize_date("2024年3月15日") == "2024-03-15"
    assert normalize_date("随便写写") is None
    assert normalize_date(None) is None


def test_normalize_category():
    aliases = {"光子嫩肤": "光子嫩肤", "光子": "光子嫩肤", "IPL光子嫩肤": "光子嫩肤", "水光针": "水光针注射"}
    assert normalize_category("光子", aliases) == "光子嫩肤"
    assert normalize_category("IPL光子嫩肤", aliases) == "光子嫩肤"
    assert normalize_category("水光针", aliases) == "水光针注射"
    assert normalize_category("不存在项目", aliases) is None


def test_snake_case():
    assert to_snake_case("patientName") == "patient_name"
    assert to_snake_case("FirstVisitDate") == "first_visit_date"
    assert to_snake_case("已含中文") == ""


def test_mask_deterministic():
    assert mask_value("13812345678") == mask_value("13812345678")
    assert mask_value("13812345678") != mask_value("13900000000")
    assert mask_value("13812345678").startswith("MASK_")
