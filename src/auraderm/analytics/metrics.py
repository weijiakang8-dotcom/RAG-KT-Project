"""经营分析指标（DuckDB 直查 Parquet/CSV，确定性、可审计）。

所有指标来自治理后的事实层或合成演示表；返回 JSON 可序列化结构。
合成数据的指标在响应中带 `synthetic: true` 标记，禁止与真实数据结论混用。
CSV 一律以 all_varchar 读入并显式 TRY_CAST，避免类型推断不确定性。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb

from auraderm.config import get_settings


def _con() -> duckdb.DuckDBPyConnection:
    return duckdb.connect()  # 内存数据库


def _tables() -> dict[str, Path]:
    s = get_settings()
    out = {}
    for p in (s.synthetic_dir / "raw").glob("*.csv"):
        out[p.stem] = p
    return out


def _read(name: str) -> str:
    """read_csv（all_varchar）的 SQL 片段。"""
    t = _tables()
    if name not in t:
        return ""
    return f"read_csv('{t[name]}', all_varchar=true)"


def _q(con: duckdb.DuckDBPyConnection, sql: str) -> list[dict]:
    cur = con.execute(sql)
    cols = [d[0] for d in cur.description] if cur.description else []
    rows = cur.fetchall()
    return [dict(zip(cols, r, strict=False)) for r in rows]


def _as_num(expr: str) -> str:
    return f"TRY_CAST(regexp_replace({expr}, '[^0-9.\\\\-]', '') AS DOUBLE)"


def patient_summary() -> dict[str, Any]:
    """客户统计：总量、性别、渠道、城市、年龄、趋势。"""
    con = _con()
    p = _read("patients")
    if not p:
        return {"error": "缺少 patients 表"}
    return {
        "synthetic": True,
        "total_patients": _q(con, f"SELECT count(*) c FROM {p}")[0]["c"],
        "by_gender": _q(con, f"SELECT gender, count(*) c FROM {p} GROUP BY gender ORDER BY c DESC"),
        "by_channel": _q(con, f"SELECT source_channel, count(*) c FROM {p} GROUP BY 1 ORDER BY c DESC"),
        "by_city": _q(con, f"SELECT city, count(*) c FROM {p} GROUP BY 1 ORDER BY c DESC LIMIT 8"),
        "avg_age": _q(con, f"SELECT round(avg({_as_num('age')}),1) a FROM {p} WHERE age IS NOT NULL")[0]["a"],
        "new_patients_by_year": _q(
            con, f"SELECT substr(first_visit_date,1,4) y, count(*) c FROM {p} GROUP BY 1 ORDER BY 1"),
    }


def procedure_summary() -> dict[str, Any]:
    """项目统计：数量、TOP 项目、分类、科室、金额。"""
    con = _con()
    p = _read("procedures")
    if not p:
        return {"error": "缺少 procedures 表"}
    price = _as_num("price")
    return {
        "synthetic": True,
        "total_procedures": _q(con, f"SELECT count(*) c FROM {p}")[0]["c"],
        "top_procedures": _q(
            con, f"SELECT procedure_name, count(*) c FROM {p} GROUP BY 1 ORDER BY c DESC LIMIT 10"),
        "by_category": _q(con, f"SELECT category, count(*) c, sum({price}) amt FROM {p} GROUP BY 1 ORDER BY c DESC"),
        "by_department": _q(con, f"SELECT department, count(*) c FROM {p} GROUP BY 1 ORDER BY c DESC"),
        "avg_price": _q(con, f"SELECT round(avg({price}),0) a FROM {p}")[0]["a"],
    }


def satisfaction_summary() -> dict[str, Any]:
    """满意度与回访：均值、分布、投诉率、范围外值。"""
    con = _con()
    p = _read("followups")
    if not p:
        return {"error": "缺少 followups 表"}
    sat = _as_num("satisfaction")
    return {
        "synthetic": True,
        "total_followups": _q(con, f"SELECT count(*) c FROM {p}")[0]["c"],
        "avg_satisfaction": _q(con, f"SELECT round(avg({sat}),2) a FROM {p} WHERE {sat} BETWEEN 1 AND 5")[0]["a"],
        "distribution": _q(con, f"SELECT {sat} satisfaction, count(*) c FROM {p} WHERE {sat} BETWEEN 1 AND 5 "
                                f"GROUP BY 1 ORDER BY 1"),
        "complaint_rate": _q(con, f"SELECT round(100.0*sum(CAST(TRY_CAST(complaint AS BOOLEAN) AS INT))/count(*),2) r FROM {p}")[0]["r"],
        "out_of_range_satisfaction": _q(con, f"SELECT count(*) c FROM {p} WHERE {sat} NOT BETWEEN 1 AND 5 "
                                             f"AND {sat} IS NOT NULL")[0]["c"],
    }


def conversion_summary() -> dict[str, Any]:
    """咨询转化：总体与渠道维度。"""
    con = _con()
    p = _read("consultations")
    if not p:
        return {"error": "缺少 consultations 表"}
    return {
        "synthetic": True,
        "total_consults": _q(con, f"SELECT count(*) c FROM {p}")[0]["c"],
        "overall_conversion": _q(con, f"SELECT round(100.0*sum(CAST(TRY_CAST(converted AS BOOLEAN) AS INT))/count(*),1) r FROM {p}")[0]["r"],
        "by_channel": _q(con, f"SELECT channel, count(*) c, round(100.0*sum(CAST(TRY_CAST(converted AS BOOLEAN) AS INT))/count(*),1) conv "
                              f"FROM {p} GROUP BY 1 ORDER BY c DESC"),
    }


def monthly_trends() -> dict[str, Any]:
    """月度趋势：项目数与营收（演示表 daily_operations）。"""
    con = _con()
    p = _read("daily_operations")
    if not p:
        return {"error": "缺少 daily_operations 表"}
    amt = _as_num("amount")
    return {
        "synthetic": True,
        "monthly": _q(con, f"SELECT substr(record_date,1,7) ym, count(*) n, sum({amt}) revenue "
                           f"FROM {p} GROUP BY 1 ORDER BY 1"),
        "by_department": _q(con, f"SELECT department, sum({amt}) revenue FROM {p} GROUP BY 1 ORDER BY 2 DESC"),
    }


def quality_trend() -> dict[str, Any]:
    """质量评分趋势（治理引擎历史）。"""
    from auraderm.governance.engine import load_quality_history

    df = load_quality_history()
    if df.is_empty():
        return {"synthetic": False, "history": []}
    rows = []
    for r in df.iter_rows(named=True):
        rows.append({
            "dataset": r["dataset"],
            "generated_at": r["generated_at"],
            "score": r["score"],
            "dimensions": json.loads(r["dimensions"] or "{}"),
        })
    return {"synthetic": False, "history": rows}


def run_query(sql: str) -> list[dict]:
    """对治理/合成数据执行只读 SQL（供 API 与 LLM 指标查询使用）。"""
    con = _con()
    try:
        return _q(con, sql)
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"SQL 执行失败: {e}") from e
