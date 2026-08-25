"""修复流水线：把合成演示原始表修复为治理后事实层（供"发现→修复→再评分"演示）。

只处理合成数据；真实数据不做任何修改。
"""

from __future__ import annotations

import logging
from pathlib import Path

import polars as pl

from auraderm.config import get_settings
from auraderm.data.versioning import sha256_file
from auraderm.governance.audit import record
from auraderm.governance.standardization import (
    mask_value,
    normalize_category,
    normalize_dates_series,
    to_snake_case,
)
from auraderm.synthetic.generator import PROCEDURE_ALIASES

logger = logging.getLogger(__name__)


def _snake_cols(df: pl.DataFrame) -> pl.DataFrame:
    return df.rename({c: to_snake_case(c) for c in df.columns})


def fix_patients(df: pl.DataFrame) -> pl.DataFrame:
    df = _snake_cols(df)
    df = df.unique(subset=["patient_id"], keep="first")
    if "first_visit_date" in df.columns:
        df = df.with_columns(normalize_dates_series(pl.col("first_visit_date")).alias("first_visit_date"))
    if "phone" in df.columns:
        df = df.with_columns(pl.col("phone").map_elements(
            lambda v: mask_value(v) if v is not None else None,
            return_dtype=pl.String).alias("phone"))
    return df


def fix_procedures(df: pl.DataFrame) -> pl.DataFrame:
    df = _snake_cols(df)
    if "procedure_name" in df.columns:
        df = df.with_columns(pl.col("procedure_name").map_elements(
            lambda v: normalize_category(v, PROCEDURE_ALIASES) or str(v),
            return_dtype=pl.String).alias("procedure_name"))
    if "price" in df.columns:
        df = df.with_columns(
            pl.col("price").cast(pl.String).str.replace_all("[^0-9.]", "")
            .cast(pl.Float64, strict=False).alias("price"))
    return df


def fix_followups(df: pl.DataFrame) -> pl.DataFrame:
    df = _snake_cols(df)
    if "comment" in df.columns:
        df = df.with_columns(
            pl.col("comment").map_elements(
                lambda v: mask_value(v) if v and ("1" in str(v) or "@" in str(v)) else v,
                return_dtype=pl.String).alias("comment"))
    return df


def fix_consultations(df: pl.DataFrame) -> pl.DataFrame:
    df = _snake_cols(df)
    if "consult_date" in df.columns:
        df = df.with_columns(normalize_dates_series(pl.col("consult_date")).alias("consult_date"))
    return df


def run_standardization() -> dict[str, Path]:
    """对合成原始表执行修复并写入 data/synthetic/governed/*.parquet。"""
    s = get_settings()
    raw_dir = s.synthetic_dir / "raw"
    out_dir = s.synthetic_dir / "governed"
    out_dir.mkdir(parents=True, exist_ok=True)
    fixers = {
        "patients": fix_patients,
        "consultations": fix_consultations,
        "procedures": fix_procedures,
        "followups": fix_followups,
    }
    paths: dict[str, Path] = {}
    for table, fixer in fixers.items():
        src = raw_dir / f"{table}.csv"
        if not src.exists():
            continue
        df = pl.read_csv(src)
        fixed = fixer(df)
        dst = out_dir / f"{table}.parquet"
        fixed.write_parquet(dst)
        record("transform", f"synthetic.{table}", version="standardize-v1",
               input_sha=sha256_file(src), output_sha=sha256_file(dst),
               note=f"rows {len(df)} -> {len(fixed)}")
        paths[table] = dst
        logger.info("标准化 %s: %d -> %d 行", table, len(df), len(fixed))
    return paths
