"""Pandera 数据契约（schema）。

用于治理后的数据落地前校验。若 pandera 与 pandas 版本兼容性问题导致校验失败，
测试会立即暴露；届时以本模块的 `validate_df` 为唯一入口替换实现即可。
"""

from __future__ import annotations

import logging

import pandas as pd
import pandera as pa

logger = logging.getLogger(__name__)

DERMA_DX = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
DERMA_DX_TYPE = ["histo", "follow_up", "consensus", "confocal"]
THREE_PARTITION = ["non-neoplastic", "benign", "malignant"]
SPLITS = ["train", "val", "test"]


class DermamnistMetaSchema(pa.DataFrameModel):
    """DermaMNIST-C 修正版元数据契约。"""

    lesion_id: str = pa.Field(nullable=True)
    image_id: str = pa.Field(unique=True, nullable=False)
    dx: str = pa.Field(isin=DERMA_DX, nullable=False)
    dx_type: str = pa.Field(isin=DERMA_DX_TYPE, nullable=False)
    age: float = pa.Field(ge=0, le=120, nullable=True)
    sex: str = pa.Field(isin=["male", "female", "unknown"], nullable=True)
    localization: str = pa.Field(nullable=True)
    dataset: str = pa.Field(nullable=True)
    split: str = pa.Field(isin=SPLITS, nullable=False)


class FitzpatrickMetaSchema(pa.DataFrameModel):
    """Fitzpatrick17k 元数据契约（治理后）。"""

    md5hash: str = pa.Field(unique=True, nullable=False)
    fitzpatrick_scale: int = pa.Field(ge=1, le=6, nullable=True)  # -1 已转 null
    fitzpatrick_centaur: int = pa.Field(ge=1, le=6, nullable=True)
    label: str = pa.Field(nullable=False)
    nine_partition_label: str = pa.Field(nullable=True)
    three_partition_label: str = pa.Field(isin=THREE_PARTITION, nullable=False)
    url: str = pa.Field(nullable=True)
    image_available: bool = pa.Field(nullable=True)


class ClinicOperationsSchema(pa.DataFrameModel):
    """合成医美机构经营数据（治理后）契约。"""

    record_id: int = pa.Field(unique=True, nullable=False)
    patient_id: str = pa.Field(nullable=False)
    record_date: str = pa.Field(nullable=False)  # ISO date
    department: str = pa.Field(nullable=False)
    amount: float = pa.Field(ge=0, nullable=True)


def validate_df(df: pd.DataFrame, schema: type[pa.DataFrameModel]) -> bool:
    """校验 DataFrame 是否符合 schema；不符合时记录问题并返回 False。"""
    try:
        schema.validate(df, lazy=True)
        return True
    except pa.errors.SchemaErrors as e:
        for err in e.failure_cases.itertuples(index=False):
            logger.warning("schema 违反: 行=%s 列=%s 检查=%s 原因=%s",
                           getattr(err, "index", "?"), getattr(err, "column", "?"),
                           getattr(err, "check", "?"), getattr(err, "failure_case", "?"))
        return False
