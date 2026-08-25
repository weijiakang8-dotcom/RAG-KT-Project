"""标准化处理：类别别名归一、日期统一、字段命名、PII 掩码、多源字段映射。

所有函数纯函数式（输入输出分离），转换记录由 audit 层负责血缘。
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

import polars as pl

# 日期格式解析（按顺序尝试）
DATE_PARSERS: list[tuple[str, str]] = [
    ("iso", r"^(\d{4})-(\d{1,2})-(\d{1,2})(?:[ T](\d{1,2}):(\d{1,2})(?::(\d{1,2}))?)?$"),
    ("cn", r"^(\d{4})年(\d{1,2})月(\d{1,2})日$"),
    ("slash", r"^(\d{4})/(\d{1,2})/(\d{1,2})$"),
    ("compact", r"^(\d{4})(\d{2})(\d{2})$"),
    ("dmy", r"^(\d{1,2})[/-](\d{1,2})[/-](\d{4})$"),  # 谨慎：日/月/年（仅当 >12 才能确定）
]

SNAKE_SPLIT = re.compile(r"(?<!^)(?=[A-Z])")


def normalize_date(value: Any) -> str | None:
    """把常见日期字符串统一为 ISO `YYYY-MM-DD`；无法解析返回 None。"""
    if value is None:
        return None
    v = str(value).strip()
    if not v or v.lower() in {"na", "nan", "null", "none"}:
        return None
    for name, pat in DATE_PARSERS:
        m = re.match(pat, v)
        if not m:
            continue
        groups = m.groups()
        if name == "dmy":
            d, mo, y = int(groups[0]), int(groups[1]), int(groups[2])
            if d > 12:  # 日>12 → 一定是 d/m/y
                d, mo = mo, d
        elif name == "compact":
            y, mo, d = int(groups[0]), int(groups[1]), int(groups[2])
        else:
            y, mo, d = int(groups[0]), int(groups[1]), int(groups[2])
        try:
            import datetime as dt

            return dt.date(y, mo, d).isoformat()
        except ValueError:
            return None
    return None


def normalize_dates_series(s: pl.Series) -> pl.Series:
    return s.map_elements(normalize_date, return_dtype=pl.String)


def normalize_category(value: Any, alias_map: dict[str, str]) -> str | None:
    """类别值归一：先精确匹配，再宽松匹配（去空白/标点/大小写）。"""
    if value is None:
        return None
    v = str(value).strip()
    if v in alias_map:
        return alias_map[v]
    key = re.sub(r"[\s\-_/（）()·:：]", "", v).lower()
    for alias, canonical in alias_map.items():
        if re.sub(r"[\s\-_/（）()·:：]", "", alias).lower() == key:
            return canonical
    return None


def to_snake_case(name: str) -> str:
    s = SNAKE_SPLIT.sub("_", name).replace("-", "_").replace(" ", "_")
    s = re.sub(r"[^0-9a-zA-Z_]", "", s).lower()
    return re.sub(r"_+", "_", s).strip("_")


def mask_value(value: Any, salt: str = "auraderm-demo") -> str | None:
    """确定性 PII 掩码：sha256(salt|value) 前 10 位，仅用于演示脱敏。"""
    if value is None:
        return None
    return "MASK_" + hashlib.sha256(f"{salt}|{value}".encode()).hexdigest()[:10]


def apply_field_mapping(df: pl.DataFrame, mapping: dict[str, str]) -> pl.DataFrame:
    """按映射重命名列（source -> target），未知列保留。"""
    rename = {k: v for k, v in mapping.items() if k in df.columns}
    return df.rename(rename)
