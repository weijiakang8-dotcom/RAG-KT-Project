"""经营分析指标 v2（DuckDB 直查 canonical 合成表，确定性、可审计）。

指标口径（公式）全部记录在 docs/data_governance.md 与 tests：
- 到诊率 = status='arrived' 预约数 / 总预约数
- 爽约率 = status='noshow' 预约数 / 总预约数
- 咨询转化率 = converted=True 咨询数 / 咨询总数
- 复诊率 = revisit=True 随访数 / 随访总数
- 满意度均值 = mean(satisfaction)（1-5 分）

所有指标来自治理后事实层（data/synthetic/governed/*.parquet，缺失时回退原始表）；
响应带 `synthetic: true` 标记，禁止与真实数据结论混用。
"""

from __future__ import annotations

import json
from typing import Any

import duckdb
import polars as pl

from auraderm.config import get_settings


def _con() -> duckdb.DuckDBPyConnection:
    return duckdb.connect()


def _read(name: str) -> str:
    """read_csv/read_parquet（all_varchar）的 SQL 片段；优先治理后事实层。"""
    s = get_settings()
    governed = s.synthetic_dir / "governed" / f"{name}.parquet"
    raw = s.synthetic_dir / "raw" / f"{name}.csv"
    if governed.exists():
        return f"read_parquet('{governed}', union_by_name=true)"
    if raw.exists():
        return f"read_csv('{raw}', all_varchar=true)"
    return ""


def _q(con: duckdb.DuckDBPyConnection, sql: str) -> list[dict]:
    cur = con.execute(sql)
    cols = [d[0] for d in cur.description] if cur.description else []
    return [dict(zip(cols, r, strict=False)) for r in cur.fetchall()]


def _as_num(expr: str) -> str:
    return f"TRY_CAST(regexp_replace(CAST({expr} AS VARCHAR), '[^0-9.-]', '') AS DOUBLE)"


def _b(expr: str) -> str:
    """布尔规范化统计：'true/y/是/1' → 1；'false/n/否/0' → 0。"""
    return (f"CASE WHEN lower(CAST({expr} AS VARCHAR)) IN ('true','y','是','1','yes') THEN 1 "
            f"WHEN lower(CAST({expr} AS VARCHAR)) IN ('false','n','否','0','no') THEN 0 ELSE NULL END")


# ---------------------------------------------------------------------------
# 业务指标（canonical）
# ---------------------------------------------------------------------------

def overview() -> dict[str, Any]:
    """总览：数据源、样本量、质量分、待处理问题、关键指标摘要。"""
    counts: dict[str, int] = {}
    for name in ["customers", "appointments", "consultations", "treatments", "follow_ups"]:
        p = _read(name)
        if p:
            counts[name] = _q(_con(), f"SELECT count(*) c FROM {p}")[0]["c"]
    qual = quality_trend()
    issues = load_issue_stats()
    return {
        "synthetic": True,
        "data_sources": list(counts),
        "record_counts": counts,
        "total_records": sum(counts.values()),
        "quality": qual,
        "open_issues": issues,
        "key_metrics": {
            "appointment_arrival_rate": appointments_summary().get("arrival_rate"),
            "no_show_rate": appointments_summary().get("no_show_rate"),
            "conversion_rate": conversion_summary().get("overall_conversion"),
            "revisit_rate": followups_summary().get("revisit_rate"),
            "avg_satisfaction": followups_summary().get("avg_satisfaction"),
        },
    }


def appointments_summary() -> dict[str, Any]:
    """预约指标：总量、到诊率、爽约率、取消率、诊所/科室维度。"""
    con = _con()
    p = _read("appointments")
    if not p:
        return {"error": "缺少 appointments 表"}
    total = _q(con, f"SELECT count(*) c FROM {p}")[0]["c"]
    st = _q(con, f"SELECT status, count(*) c FROM {p} GROUP BY 1")
    st_map = {r["status"]: int(r["c"]) for r in st if r["status"]}
    arrived = st_map.get("arrived", 0)
    noshow = st_map.get("noshow", 0)
    cancelled = st_map.get("cancelled", 0)
    return {
        "synthetic": True,
        "total_appointments": total,
        "status_distribution": st,
        "arrival_rate": round(100.0 * arrived / total, 2) if total else None,   # 到诊率
        "no_show_rate": round(100.0 * noshow / total, 2) if total else None,    # 爽约率
        "cancel_rate": round(100.0 * cancelled / total, 2) if total else None,  # 取消率
        "by_clinic": _q(con, f"SELECT clinic, count(*) c FROM {p} GROUP BY 1 ORDER BY c DESC"),
        "by_department": _q(con, f"SELECT department, count(*) c FROM {p} GROUP BY 1 ORDER BY c DESC"),
    }


def treatments_summary() -> dict[str, Any]:
    """治疗/项目指标：项目分布、价格区间、科室、疗程。"""
    con = _con()
    p = _read("treatments")
    if not p:
        return {"error": "缺少 treatments 表"}
    return {
        "synthetic": True,
        "total_treatments": _q(con, f"SELECT count(*) c FROM {p}")[0]["c"],
        "by_type": _q(con, f"SELECT treatment_type, count(*) c FROM {p} GROUP BY 1 ORDER BY c DESC"),
        "by_price_band": _q(con, f"SELECT price_band, count(*) c FROM {p} GROUP BY 1 ORDER BY c DESC"),
        "by_body_area": _q(con, f"SELECT body_area, count(*) c FROM {p} GROUP BY 1 ORDER BY c DESC"),
        "by_status": _q(con, f"SELECT status, count(*) c FROM {p} GROUP BY 1 ORDER BY c DESC"),
        "course_ratio": _q(con, f"SELECT round(100.0*count(course_info)/count(*),1) r FROM {p}")[0]["r"],
    }


def followups_summary() -> dict[str, Any]:
    """随访指标：复诊率、满意度、不良反应率、结果状态。"""
    con = _con()
    p = _read("follow_ups")
    if not p:
        return {"error": "缺少 follow_ups 表"}
    sat = _as_num("satisfaction")
    rev = _b("revisit")
    adv = _b("adverse_flag")
    return {
        "synthetic": True,
        "total_followups": _q(con, f"SELECT count(*) c FROM {p}")[0]["c"],
        "revisit_rate": _q(con, f"SELECT round(100.0*avg({rev}),2) r FROM {p} WHERE {rev} IS NOT NULL")[0]["r"],
        "avg_satisfaction": _q(con, f"SELECT round(avg({sat}),2) a FROM {p} WHERE {sat} BETWEEN 1 AND 5")[0]["a"],
        "satisfaction_distribution": _q(
            con, f"SELECT {sat} satisfaction, count(*) c FROM {p} WHERE {sat} BETWEEN 1 AND 5 GROUP BY 1 ORDER BY 1"),
        "adverse_rate": _q(con, f"SELECT round(100.0*avg({adv}),2) r FROM {p} WHERE {adv} IS NOT NULL")[0]["r"],
        "by_result": _q(con, f"SELECT result_status, count(*) c FROM {p} GROUP BY 1 ORDER BY c DESC"),
    }


def conversion_summary() -> dict[str, Any]:
    """咨询转化指标：总量、转化率、按咨询类型/部位。"""
    con = _con()
    p = _read("consultations")
    if not p:
        return {"error": "缺少 consultations 表"}
    conv = _b("converted")
    return {
        "synthetic": True,
        "total_consults": _q(con, f"SELECT count(*) c FROM {p}")[0]["c"],
        "overall_conversion": _q(con, f"SELECT round(100.0*avg({conv}),1) r FROM {p} WHERE {conv} IS NOT NULL")[0]["r"],
        "by_consult_type": _q(con, f"SELECT consult_type, count(*) c, round(100.0*avg({conv}),1) conv "
                                    f"FROM {p} WHERE {conv} IS NOT NULL GROUP BY 1 ORDER BY c DESC"),
        "by_focus_area": _q(con, f"SELECT focus_area, count(*) c FROM {p} GROUP BY 1 ORDER BY c DESC"),
        "by_result": _q(con, f"SELECT result, count(*) c FROM {p} GROUP BY 1 ORDER BY c DESC"),
    }


def customer_summary() -> dict[str, Any]:
    """客户统计：总量、性别、年龄组、渠道、同意状态。"""
    con = _con()
    p = _read("customers")
    if not p:
        return {"error": "缺少 customers 表"}
    # age_group 由 age 派生（兼容治理前/后两种表结构）
    age = _as_num("age")
    age_group_sql = (f"CASE WHEN {age} IS NULL OR {age} < 0 OR {age} > 120 THEN NULL "
                     f"WHEN {age} BETWEEN 18 AND 25 THEN '18-25' "
                     f"WHEN {age} BETWEEN 26 AND 35 THEN '26-35' "
                     f"WHEN {age} BETWEEN 36 AND 45 THEN '36-45' "
                     f"WHEN {age} BETWEEN 46 AND 55 THEN '46-55' ELSE '56+' END")
    return {
        "synthetic": True,
        "total_customers": _q(con, f"SELECT count(*) c FROM {p}")[0]["c"],
        "by_gender": _q(con, f"SELECT gender, count(*) c FROM {p} GROUP BY 1 ORDER BY c DESC"),
        "by_age_group": _q(con, f"SELECT {age_group_sql} age_group, count(*) c FROM {p} GROUP BY 1 ORDER BY c DESC"),
        "by_channel": _q(con, f"SELECT source_channel, count(*) c FROM {p} GROUP BY 1 ORDER BY c DESC"),
        "by_consent": _q(con, f"SELECT consent_status, count(*) c FROM {p} GROUP BY 1 ORDER BY c DESC"),
    }


def customer_lifecycle() -> dict[str, Any]:
    """客户生命周期漏斗：客户 → 咨询 → 转化 → 治疗 → 复诊。"""
    c = _read("customers")
    k = _read("consultations")
    t = _read("treatments")
    f = _read("follow_ups")
    if not (c and k and t and f):
        return {"error": "缺少生命周期所需表"}
    con = _con()
    n_cust = _q(con, f"SELECT count(DISTINCT customer_id) c FROM {c}")[0]["c"]
    n_consult = _q(con, f"SELECT count(DISTINCT customer_id) c FROM {k}")[0]["c"]
    n_conv = _q(con, f"SELECT count(DISTINCT customer_id) c FROM {k} WHERE {_b('converted')}=1")[0]["c"]
    n_treat = _q(con, f"SELECT count(DISTINCT customer_id) c FROM {t}")[0]["c"]
    n_revisit = _q(con, f"SELECT count(DISTINCT customer_id) c FROM {f} WHERE {_b('revisit')}=1")[0]["c"]
    stages = [
        {"stage": "客户", "customers": n_cust, "rate": 100.0},
        {"stage": "咨询", "customers": n_consult,
         "rate": round(100.0 * n_consult / n_cust, 1) if n_cust else None},
        {"stage": "转化", "customers": n_conv,
         "rate": round(100.0 * n_conv / n_cust, 1) if n_cust else None},
        {"stage": "治疗", "customers": n_treat,
         "rate": round(100.0 * n_treat / n_cust, 1) if n_cust else None},
        {"stage": "复诊", "customers": n_revisit,
         "rate": round(100.0 * n_revisit / n_cust, 1) if n_cust else None},
    ]
    return {"synthetic": True, "funnel": stages}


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
            "status": r.get("status", ""),
            "phase": r.get("phase", ""),
            "dimensions": json.loads(r["dimensions"] or "{}"),
        })
    return {"synthetic": False, "history": rows}


def load_issue_stats() -> dict[str, Any]:
    """问题台账统计：open/fixed 数量与按严重度分布。"""
    from auraderm.governance.engine import load_issue_ledger

    df = load_issue_ledger()
    if df.is_empty():
        return {"synthetic": False, "open": 0, "by_severity": {}}
    sev = df.group_by("severity").len().rename({"len": "count"})
    return {
        "synthetic": False,
        "open": int(df.filter(pl.col("status") == "open").height),
        "fixed": int(df.filter(pl.col("status") == "fixed").height),
        "by_severity": {r["severity"]: int(r["count"]) for r in sev.to_dicts()},
    }


# ---------------------------------------------------------------------------
# 兼容别名（旧 API 端点沿用）
# ---------------------------------------------------------------------------

def patient_summary() -> dict[str, Any]:
    return customer_summary()


def procedure_summary() -> dict[str, Any]:
    return treatments_summary()


def satisfaction_summary() -> dict[str, Any]:
    return followups_summary()


def run_query(sql: str) -> list[dict]:
    """对治理/合成数据执行只读 SQL（供 API 与 LLM 指标查询使用）。"""
    con = _con()
    try:
        return _q(con, sql)
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"SQL 执行失败: {e}") from e
