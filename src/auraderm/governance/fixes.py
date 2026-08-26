"""修复流水线 v2：把合成演示原始表修复为 canonical 事实层（供"发现→修复→再评分"演示）。

修复动作（全部确定性、可审计）：
- 去重（主键冲突）；
- 日期/时间统一为 ISO；
- 枚举值规范化（非法值 → NULL 并保留标记）；
- 布尔字段规范化（"是/否/y" → true/false）；
- PII 掩码（电话/姓名）；
- age_group 派生；
- 外键孤儿剔除并记录；
- 范围外满意度置 NULL。

只处理合成数据；真实数据不做任何修改。
"""

from __future__ import annotations

import logging
from pathlib import Path

import polars as pl

from auraderm.canonical.model import (
    APPOINTMENT_STATUS,
    CONSENT_STATUS,
    CONSULT_RESULTS,
    FOLLOWUP_RESULTS,
    PRICE_BANDS,
    TREATMENT_STATUS,
)
from auraderm.config import get_settings
from auraderm.data.versioning import sha256_file
from auraderm.governance.audit import record
from auraderm.governance.standardization import (
    mask_value,
    normalize_dates_series,
    to_snake_case,
)

logger = logging.getLogger(__name__)


def _snake_cols(df: pl.DataFrame) -> pl.DataFrame:
    return df.rename({c: to_snake_case(c) for c in df.columns})


def _norm_enum(s: pl.Series, allowed: list[str]) -> pl.Series:
    """枚举规范化：合法值保留，非法值 → NULL。"""
    return s.cast(pl.String, strict=False).map_elements(
        lambda v: v if (v is not None and v in allowed) else None,
        return_dtype=pl.String)


def _norm_bool(s: pl.Series) -> pl.Series:
    """布尔规范化："是/y/true/1" → true；"否/n/false/0" → false；其余 → NULL。"""
    def f(v) -> bool | None:  # noqa: ANN001
        if v is None:
            return None
        sv = str(v).strip().lower()
        if sv in ("是", "y", "true", "1", "yes"):
            return True
        if sv in ("否", "n", "false", "0", "no"):
            return False
        return None
    return s.map_elements(f, return_dtype=pl.Boolean)


def _age_group_of(age) -> str | None:  # noqa: ANN001
    if age is None:
        return None
    try:
        a = int(age)
    except (TypeError, ValueError):
        return None
    if 0 <= a <= 120:
        for lo, hi, g in [(18, 25, "18-25"), (26, 35, "26-35"), (36, 45, "36-45"), (46, 55, "46-55")]:
            if lo <= a <= hi:
                return g
        return "56+" if a > 55 else None
    return None


def fix_customers(df: pl.DataFrame) -> pl.DataFrame:
    df = _snake_cols(df)
    df = df.unique(subset=["customer_id"], keep="first")
    if "first_consult_date" in df.columns:
        df = df.with_columns(normalize_dates_series(pl.col("first_consult_date")).alias("first_consult_date"))
    if "consent_status" in df.columns:
        df = df.with_columns(_norm_enum(pl.col("consent_status"), CONSENT_STATUS).alias("consent_status"))
    if "phone" in df.columns:
        df = df.with_columns(pl.col("phone").map_elements(
            lambda v: mask_value(v) if v is not None else None, return_dtype=pl.String).alias("phone"))
    if "customer_name" in df.columns:
        df = df.with_columns(pl.lit("客户").alias("customer_name"))  # 去标识：姓名不进入事实层
    if "age" in df.columns:
        df = df.with_columns(
            pl.col("age").cast(pl.Float64, strict=False),
            pl.col("age").map_elements(_age_group_of, return_dtype=pl.String).alias("age_group"))
    return df


def fix_appointments(df: pl.DataFrame, valid_staff: pl.DataFrame | None = None) -> pl.DataFrame:
    df = _snake_cols(df)
    df = df.unique(subset=["appointment_id"], keep="first")
    for c in ["scheduled_time", "arrival_time"]:
        if c in df.columns:
            df = df.with_columns(normalize_dates_series(pl.col(c)).alias(c))
    if "status" in df.columns:
        df = df.with_columns(_norm_enum(pl.col("status"), APPOINTMENT_STATUS).alias("status"))
    # 时间逻辑修复：到诊时间早于预约时间 → 到诊时间置 NULL（无法自动修复的记录标记）
    if {"scheduled_time", "arrival_time"}.issubset(df.columns):
        sched = df["scheduled_time"].map_elements(
            lambda v: __import__("datetime").datetime.fromisoformat(v) if v else None,
            return_dtype=pl.Datetime("us"))
        arriv = df["arrival_time"].map_elements(
            lambda v: __import__("datetime").datetime.fromisoformat(v) if v else None,
            return_dtype=pl.Datetime("us"))
        bad = arriv.is_not_null() & (arriv < sched)
        df = df.with_columns(pl.when(bad).then(None).otherwise(pl.col("arrival_time")).alias("arrival_time"))
    if valid_staff is not None and "consultant_id" in df.columns:
        df = df.filter(pl.col("consultant_id").is_in(valid_staff))  # 剔除外键孤儿
    return df


def fix_consultations(df: pl.DataFrame, valid_customers: pl.DataFrame | None = None) -> pl.DataFrame:
    df = _snake_cols(df)
    if "consult_date" in df.columns:
        df = df.with_columns(normalize_dates_series(pl.col("consult_date")).alias("consult_date"))
    if "result" in df.columns:
        df = df.with_columns(_norm_enum(pl.col("result"), CONSULT_RESULTS).alias("result"))
    if "converted" in df.columns:
        df = df.with_columns(_norm_bool(pl.col("converted")).alias("converted"))
    if valid_customers is not None and "customer_id" in df.columns:
        df = df.filter(pl.col("customer_id").is_in(valid_customers))  # 剔除孤儿
    return df


def fix_treatments(df: pl.DataFrame, valid_staff: pl.DataFrame | None = None) -> pl.DataFrame:
    df = _snake_cols(df)
    if "treatment_date" in df.columns:
        df = df.with_columns(normalize_dates_series(pl.col("treatment_date")).alias("treatment_date"))
    if "price_band" in df.columns:
        df = df.with_columns(_norm_enum(pl.col("price_band"), PRICE_BANDS).alias("price_band"))
    if "status" in df.columns:
        df = df.with_columns(_norm_enum(pl.col("status"), TREATMENT_STATUS).alias("status"))
    if valid_staff is not None and "practitioner_id" in df.columns:
        df = df.filter(pl.col("practitioner_id").is_in(valid_staff))
    return df


def fix_follow_ups(df: pl.DataFrame) -> pl.DataFrame:
    df = _snake_cols(df)
    if "followup_date" in df.columns:
        df = df.with_columns(normalize_dates_series(pl.col("followup_date")).alias("followup_date"))
    if "revisit" in df.columns:
        df = df.with_columns(_norm_bool(pl.col("revisit")).alias("revisit"))
    if "satisfaction" in df.columns:
        df = df.with_columns(
            pl.when(pl.col("satisfaction").cast(pl.Float64, strict=False).is_between(1, 5))
            .then(pl.col("satisfaction").cast(pl.Int64, strict=False))
            .otherwise(None).alias("satisfaction"))
    if "result_status" in df.columns:
        df = df.with_columns(_norm_enum(pl.col("result_status"), FOLLOWUP_RESULTS).alias("result_status"))
    return df


def run_standardization() -> dict[str, Path]:
    """对合成原始表执行修复并写入 data/synthetic/governed/*.parquet。"""
    s = get_settings()
    raw_dir = s.synthetic_dir / "raw"
    out_dir = s.synthetic_dir / "governed"
    out_dir.mkdir(parents=True, exist_ok=True)

    def load(name: str) -> pl.DataFrame:
        src = raw_dir / f"{name}.csv"
        if not src.exists():
            raise FileNotFoundError(f"缺少原始表: {src}（先运行 auraderm synth）")
        return pl.read_csv(src)

    customers = fix_customers(load("customers"))
    valid_customers = customers["customer_id"]
    staff = _snake_cols(load("staff"))
    valid_staff = staff["staff_id"]

    tables = {
        "customers": customers,
        "appointments": fix_appointments(load("appointments"), valid_staff),
        "consultations": fix_consultations(load("consultations"), valid_customers),
        "treatments": fix_treatments(load("treatments"), valid_staff),
        "follow_ups": fix_follow_ups(load("follow_ups")),
        "staff": staff,
    }
    daily = load("daily_operations")
    if "record_date" in daily.columns:
        daily = daily.with_columns(normalize_dates_series(pl.col("record_date")).alias("record_date"))
    tables["daily_operations"] = daily

    paths: dict[str, Path] = {}
    for table, fixed in tables.items():
        src = raw_dir / f"{table}.csv"
        dst = out_dir / f"{table}.parquet"
        fixed.write_parquet(dst)
        record("transform", f"synthetic.{table}", version="canonical-fix-v2",
               input_sha=sha256_file(src), output_sha=sha256_file(dst),
               note=f"rows {pl.read_csv(src).height} -> {fixed.height}")
        paths[table] = dst
        logger.info("标准化 %s: %d 行", table, fixed.height)
    return paths
