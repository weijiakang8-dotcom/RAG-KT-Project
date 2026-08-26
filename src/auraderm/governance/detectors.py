"""质量检测原语：每个 check 类型对应一个纯函数（polars 实现）。

返回统一结构：{violation_count, violation_rate, samples: [dict], message}。
samples 只保留行级证据（行号 + 关键值），不搬运整表。
"""

from __future__ import annotations

import re
from typing import Any

import polars as pl

PII_PATTERNS: dict[str, re.Pattern] = {
    # 注意：polars 底层为 rust regex，不支持 lookbehind/lookahead，因此不写环视断言
    "phone_cn": re.compile(r"1[3-9]\d{9}"),
    "idcard_cn": re.compile(r"\d{17}[\dXx]"),
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    "bankcard": re.compile(r"\d{16,19}"),
}

DATE_FORMATS = {
    "iso": [r"^\d{4}-\d{2}-\d{2}$", r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}(:\d{2})?$"],
    "cn": [r"^\d{4}年\d{1,2}月\d{1,2}日$"],
    "slash": [r"^\d{4}/\d{1,2}/\d{1,2}$"],
    "compact": [r"^\d{8}$"],
}

SNAKE_CASE = re.compile(r"^[a-z][a-z0-9]*(_[a-z0-9]+)*$")


def _sample_rows(df: pl.DataFrame, mask: pl.Series, cols: list[str], limit: int = 8) -> list[dict]:
    """从布尔掩码取前 limit 行证据。"""
    if not mask.any():
        return []
    sub = df.filter(mask).head(limit)
    out = []
    for row in sub.iter_rows(named=True):
        out.append({c: str(row.get(c))[:60] for c in cols if c in row})
    return out


def missing_rate(df: pl.DataFrame, column: str, params: dict) -> dict[str, Any]:
    max_rate = float(params.get("max_rate", 0.05))
    if column not in df.columns:
        return {"violation_count": 0, "violation_rate": 0.0, "samples": [],
                "message": f"列 {column} 不存在"}
    n = len(df)
    miss = df[column].null_count() if n else 0
    rate = miss / n if n else 0.0
    mask = df[column].is_null()
    return {
        "violation_count": int(miss),
        "violation_rate": round(rate, 4),
        "samples": _sample_rows(df, mask, [column]),
        "message": f"缺失 {miss}/{n}（{rate:.2%}），阈值 {max_rate:.0%}",
        "passed": rate <= max_rate,
    }


def unique_subset(df: pl.DataFrame, columns: list[str], params: dict) -> dict[str, Any]:
    if not columns or any(c not in df.columns for c in columns):
        return {"violation_count": 0, "violation_rate": 0.0, "samples": [],
                "message": "列不存在", "passed": False}
    n = len(df)
    dup = df.group_by(columns).len().filter(pl.col("len") > 1)
    count = int(dup["len"].sum() - len(dup)) if n else 0
    mask = df.select(columns).is_duplicated()
    return {
        "violation_count": count,
        "violation_rate": round(count / n, 4) if n else 0.0,
        "samples": _sample_rows(df, mask, columns),
        "message": f"按 {columns} 查重：{count} 行重复",
        "passed": count == 0,
    }


def range_check(df: pl.DataFrame, column: str, params: dict) -> dict[str, Any]:
    lo, hi = params.get("min"), params.get("max")
    if column not in df.columns:
        return {"violation_count": 0, "violation_rate": 0.0, "samples": [],
                "message": "列不存在", "passed": False}
    s = df[column]
    if s.dtype not in (pl.Int64, pl.Float64, pl.Int32, pl.Float32, pl.UInt32, pl.UInt16, pl.UInt8, pl.Int16, pl.Int8):
        try:
            s = s.cast(pl.Float64, strict=False)
        except Exception:  # noqa: BLE001
            return {"violation_count": 0, "violation_rate": 0.0, "samples": [],
                    "message": f"{column} 非数值类型", "passed": False}
    mask = pl.Series([False] * len(df))
    if lo is not None:
        mask = mask | s.is_null() | (s < lo)
    if hi is not None:
        mask = mask | s.is_null() | (s > hi)
    mask = mask & s.is_not_null()
    count = int(mask.sum())
    return {
        "violation_count": count,
        "violation_rate": round(count / len(df), 4) if len(df) else 0.0,
        "samples": _sample_rows(df, mask, [column]),
        "message": f"范围 [{lo}, {hi}] 外 {count} 行",
        "passed": count == 0,
    }


def type_number(df: pl.DataFrame, column: str, params: dict) -> dict[str, Any]:
    """非数值列中出现无法解析为数值的值。"""
    if column not in df.columns:
        return {"violation_count": 0, "violation_rate": 0.0, "samples": [],
                "message": "列不存在", "passed": False}
    s = df[column]
    if s.dtype.is_numeric():
        return {"violation_count": 0, "violation_rate": 0.0, "samples": [],
                "message": f"{column} 已是数值类型", "passed": True}
    as_num = s.cast(pl.Float64, strict=False)
    mask = s.is_not_null() & as_num.is_null()
    count = int(mask.sum())
    return {
        "violation_count": count,
        "violation_rate": round(count / len(df), 4) if len(df) else 0.0,
        "samples": _sample_rows(df, mask, [column]),
        "message": f"{count} 个值无法解析为数值",
        "passed": count == 0,
    }


def category_in(df: pl.DataFrame, column: str, params: dict) -> dict[str, Any]:
    values = params.get("values", [])
    if column not in df.columns:
        return {"violation_count": 0, "violation_rate": 0.0, "samples": [],
                "message": "列不存在", "passed": False}
    if not values:
        return {"violation_count": 0, "violation_rate": 0.0, "samples": [],
                "message": "未配置合法值", "passed": True}
    s = df[column]
    mask = s.is_not_null() & (~s.is_in(values))
    count = int(mask.sum())
    return {
        "violation_count": count,
        "violation_rate": round(count / len(df), 4) if len(df) else 0.0,
        "samples": _sample_rows(df, mask, [column]),
        "message": f"{count} 个值不在合法枚举（{values[:6]}...）内",
        "passed": count == 0,
    }


def outlier_iqr(df: pl.DataFrame, column: str, params: dict) -> dict[str, Any]:
    factor = float(params.get("factor", 3.0))
    if column not in df.columns:
        return {"violation_count": 0, "violation_rate": 0.0, "samples": [],
                "message": "列不存在", "passed": False}
    s = df[column].cast(pl.Float64, strict=False)
    valid = s.drop_nulls()
    if len(valid) < 4:
        return {"violation_count": 0, "violation_rate": 0.0, "samples": [],
                "message": "样本过少", "passed": True}
    q1, q3 = valid.quantile(0.25), valid.quantile(0.75)
    iqr = q3 - q1
    lo, hi = q1 - factor * iqr, q3 + factor * iqr
    mask = s.is_not_null() & ((s < lo) | (s > hi))
    count = int(mask.sum())
    return {
        "violation_count": count,
        "violation_rate": round(count / len(df), 4) if len(df) else 0.0,
        "samples": _sample_rows(df, mask, [column]),
        "message": f"IQR 异常值（f={factor}，界 [{lo:.2f}, {hi:.2f}]）{count} 行",
        "passed": count == 0,
    }


def pii_check(df: pl.DataFrame, columns: list[str], params: dict) -> dict[str, Any]:
    types = params.get("pii_types", ["phone_cn", "idcard_cn", "email"])
    patterns = {t: PII_PATTERNS[t] for t in types if t in PII_PATTERNS}
    cols = [c for c in columns if c in df.columns]
    if not cols or not patterns:
        return {"violation_count": 0, "violation_rate": 0.0, "samples": [],
                "message": "无有效配置", "passed": True}
    hits: list[dict] = []
    mask = pl.Series([False] * len(df))
    for c in cols:
        for t, pat in patterns.items():
            found = df[c].cast(pl.String, strict=False).str.contains(pat.pattern, literal=False)
            found = found.fill_null(False)
            mask = mask | found
            if found.any():
                n = int(found.sum())
                hits.append({"column": c, "pii_type": t, "count": n})
    count = int(mask.sum())
    return {
        "violation_count": count,
        "violation_rate": round(count / len(df), 4) if len(df) else 0.0,
        "samples": _sample_rows(df, mask, cols),
        "message": f"检出 PII：{hits}",
        "passed": count == 0,
        "pii_detail": hits,
    }


def date_format(df: pl.DataFrame, column: str, params: dict) -> dict[str, Any]:
    fmt = params.get("format", "iso")
    patterns = DATE_FORMATS.get(fmt, DATE_FORMATS["iso"])
    if column not in df.columns:
        return {"violation_count": 0, "violation_rate": 0.0, "samples": [],
                "message": "列不存在", "passed": False}
    s = df[column].cast(pl.String, strict=False)
    valid = s.str.contains("|".join(patterns), literal=False)
    valid = valid.fill_null(False)
    mask = s.is_not_null() & (~valid)
    count = int(mask.sum())
    return {
        "violation_count": count,
        "violation_rate": round(count / len(df), 4) if len(df) else 0.0,
        "samples": _sample_rows(df, mask, [column]),
        "message": f"{count} 个值不符合 {fmt} 日期格式",
        "passed": count == 0,
    }


def naming(df: pl.DataFrame, columns: list[str], params: dict) -> dict[str, Any]:
    cols = [c for c in columns if c in df.columns]
    bad = [c for c in cols if not SNAKE_CASE.match(c)]
    return {
        "violation_count": len(bad),
        "violation_rate": round(len(bad) / len(cols), 4) if cols else 0.0,
        "samples": [{"column": c} for c in bad],
        "message": f"不符合 snake_case 的列名：{bad}",
        "passed": not bad,
    }


def fk_orphan(df: pl.DataFrame, rule, tables: dict[str, pl.DataFrame] | None) -> dict[str, Any]:
    """外键孤儿检测：本表 FK 列的值不在引用表主键中。

    rule.columns = [local_col]；rule.params = {"ref_table": ..., "ref_col": ...}。
    """
    if not rule.columns or not tables:
        return {"violation_count": 0, "violation_rate": 0.0, "samples": [],
                "message": "缺少外键配置", "passed": False}
    col = rule.columns[0]
    ref_table = rule.params.get("ref_table", "")
    ref_col = rule.params.get("ref_col", "")
    if col not in df.columns or ref_table not in tables:
        return {"violation_count": 0, "violation_rate": 0.0, "samples": [],
                "message": f"列/引用表缺失: {col}->{ref_table}.{ref_col}", "passed": False}
    ref = tables[ref_table][ref_col].cast(pl.String, strict=False)
    local = df[col].cast(pl.String, strict=False)
    mask = local.is_not_null() & (~local.is_in(ref))
    count = int(mask.sum())
    return {
        "violation_count": count,
        "violation_rate": round(count / len(df), 4) if len(df) else 0.0,
        "samples": _sample_rows(df, mask, [col]),
        "message": f"外键孤儿 {count} 行（{col} 无对应 {ref_table}.{ref_col}）",
        "passed": count == 0,
    }


_DT_FORMATS = [
    "%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M", "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%d", "%Y/%m/%d %H:%M", "%Y/%m/%d",
]


def _parse_dt(v: Any) -> Any:
    import datetime as dt  # noqa: PLC0415

    if v is None or str(v).strip() in ("", "nan", "None"):
        return None
    s = str(v).strip()
    for fmt in _DT_FORMATS:
        try:
            return dt.datetime.strptime(s, fmt)
        except ValueError:
            continue
    # 中文格式
    try:
        s2 = s.replace("年", "-").replace("月", "-").replace("日", "")
        return dt.datetime.strptime(s2, "%Y-%m-%d %H:%M")
    except ValueError:
        return None


def time_logic(df: pl.DataFrame, rule, tables: dict[str, pl.DataFrame] | None) -> dict[str, Any]:
    """时间逻辑检查：params["before"] 列时间 必须 <= params["after"] 列时间。

    例：appointments 的 scheduled_time <= arrival_time（到诊不得早于预约）。
    另支持 params["condition_note"] 描述规则含义。
    """
    before_col = rule.params.get("before", "")
    after_col = rule.params.get("after", "")
    note = rule.params.get("condition_note", "")
    if before_col not in df.columns or after_col not in df.columns:
        return {"violation_count": 0, "violation_rate": 0.0, "samples": [],
                "message": "时间列缺失", "passed": False}
    before = df[before_col].map_elements(_parse_dt, return_dtype=pl.Datetime("us"))
    after = df[after_col].map_elements(_parse_dt, return_dtype=pl.Datetime("us"))
    mask = before.is_not_null() & after.is_not_null() & (before > after)
    count = int(mask.sum())
    return {
        "violation_count": count,
        "violation_rate": round(count / len(df), 4) if len(df) else 0.0,
        "samples": _sample_rows(df, mask, [before_col, after_col]),
        "message": f"时间逻辑违规 {count} 行（{before_col} 晚于 {after_col}）{note}",
        "passed": count == 0,
    }


DISPATCH = {
    "missing_rate": lambda df, r, tables=None: missing_rate(df, r.columns[0] if r.columns else "", r.params),
    "unique_subset": lambda df, r, tables=None: unique_subset(df, r.columns or [], r.params),
    "range": lambda df, r, tables=None: range_check(df, r.columns[0] if r.columns else "", r.params),
    "type_number": lambda df, r, tables=None: type_number(df, r.columns[0] if r.columns else "", r.params),
    "category_in": lambda df, r, tables=None: category_in(df, r.columns[0] if r.columns else "", r.params),
    "outlier_iqr": lambda df, r, tables=None: outlier_iqr(df, r.columns[0] if r.columns else "", r.params),
    "pii": lambda df, r, tables=None: pii_check(df, r.columns or [], r.params),
    "date_format": lambda df, r, tables=None: date_format(df, r.columns[0] if r.columns else "", r.params),
    "naming": lambda df, r, tables=None: naming(df, r.columns or [], r.params),
    "fk_orphan": fk_orphan,
    "time_logic": time_logic,
}
