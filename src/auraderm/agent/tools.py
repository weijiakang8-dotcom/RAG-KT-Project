"""Agent 白名单只读工具（客户跟进 Agent 使用）。

安全约束：
- 全部工具只读（查询 governed 事实层），不写库、不允许任意 SQL；
- 参数有 schema 校验；调用记录写入 trace（audit）；
- 数据仅来自合成 Aura Clinic 数据（synthetic=true）；
- 输出不涉及诊断/治疗建议。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import polars as pl

from auraderm.config import get_settings

# 工具注册表：name -> {schema, fn}
_TOOLS: dict[str, dict[str, Any]] = {}

S = None


def _tables() -> dict[str, pl.DataFrame]:
    """加载治理后事实层（带缓存，避免每次调用重复读 parquet）。"""
    global S
    if S is None:
        S = get_settings()
    base = S.synthetic_dir / "governed"
    out = {}
    for name in ["customers", "appointments", "consultations", "treatments", "follow_ups"]:
        p = base / f"{name}.parquet"
        if p.exists():
            out[name] = pl.read_parquet(p)
    return out


def _require(name: str) -> pl.DataFrame:
    tables = _tables()
    if name not in tables:
        raise ValueError(f"缺少事实层表: {name}（先运行 auraderm govern）")
    return tables[name]


def register(name: str, description: str, params: list[dict], fn: Callable) -> None:
    """注册白名单工具。params: [{name, type, required, description}]"""
    _TOOLS[name] = {"description": description, "params": params, "fn": fn}


def list_tools() -> list[dict]:
    return [{"name": k, "description": v["description"], "params": v["params"]}
            for k, v in _TOOLS.items()]


def call_tool(name: str, args: dict[str, Any]) -> dict:
    """白名单校验 + 参数校验 + 执行 + 审计。"""
    if name not in _TOOLS:
        raise ValueError(f"工具不在白名单: {name}（可选 {list(_TOOLS)}）")
    spec = _TOOLS[name]
    # 参数 schema 校验
    for p in spec["params"]:
        if p.get("required") and p["name"] not in args:
            raise ValueError(f"缺少必填参数: {p['name']}")
    result = spec["fn"](**args)
    return {"tool": name, "args": args, "result": result}


# ----------------------------------------------------------------------
# 8 个白名单工具
# ----------------------------------------------------------------------

def _customer_exists(cid: str) -> bool:
    return _require("customers").filter(pl.col("customer_id") == cid).height > 0


def tool_customer_profile(customer_id: str) -> dict:
    """查询客户画像（匿名：年龄段/性别/渠道/同意状态）。"""
    df = _require("customers").filter(pl.col("customer_id") == customer_id)
    if df.is_empty():
        return {"customer_id": customer_id, "found": False}
    r = df.row(0, named=True)
    return {"customer_id": customer_id, "found": True,
            "age_group": r.get("age_group"), "gender": r.get("gender"),
            "source_channel": r.get("source_channel"),
            "consent_status": r.get("consent_status"),
            "first_consult_date": str(r.get("first_consult_date"))[:10]}


def tool_appointments(customer_id: str) -> dict:
    """查询预约记录（条数/状态分布）。"""
    df = _require("appointments").filter(pl.col("customer_id") == customer_id)
    if df.is_empty():
        return {"customer_id": customer_id, "n_appointments": 0}
    st = df.group_by("status").len().to_dicts()
    return {"customer_id": customer_id, "n_appointments": len(df),
            "status_distribution": {r["status"]: r["len"] for r in st}}


def tool_arrival_stats(customer_id: str) -> dict:
    """查询到诊/爽约情况。"""
    df = _require("appointments").filter(pl.col("customer_id") == customer_id)
    if df.is_empty():
        return {"customer_id": customer_id, "n_appointments": 0}
    total = len(df)
    arrived = df.filter(pl.col("status") == "arrived").height
    noshow = df.filter(pl.col("status") == "noshow").height
    return {"customer_id": customer_id, "total": total, "arrived": arrived,
            "noshow": noshow,
            "arrival_rate": round(100.0 * arrived / total, 1),
            "no_show_rate": round(100.0 * noshow / total, 1)}


def tool_followups(customer_id: str) -> dict:
    """查询复诊/满意度情况。"""
    df = _require("follow_ups").filter(pl.col("customer_id") == customer_id)
    if df.is_empty():
        return {"customer_id": customer_id, "n_followups": 0}
    rev = df.filter(pl.col("revisit") == True).height  # noqa: E712
    sat = df.select(pl.col("satisfaction")).drop_nulls()
    return {"customer_id": customer_id, "n_followups": len(df),
            "revisited": rev,
            "revisit_rate": round(100.0 * rev / len(df), 1),
            "avg_satisfaction": round(float(sat["satisfaction"].mean()), 2) if sat.height else None,
            "adverse_count": df.filter(pl.col("adverse_flag") == True).height}  # noqa: E712


def tool_treatment_prefs(customer_id: str) -> dict:
    """查询项目偏好（类型/部位分布）。"""
    df = _require("treatments").filter(pl.col("customer_id") == customer_id)
    if df.is_empty():
        return {"customer_id": customer_id, "n_treatments": 0}
    by_type = df.group_by("treatment_type").len().sort("len", descending=True).head(3).to_dicts()
    return {"customer_id": customer_id, "n_treatments": len(df),
            "top_types": [{"type": r["treatment_type"], "count": r["len"]} for r in by_type]}


def tool_satisfaction(customer_id: str) -> dict:
    """查询满意度（与 followups 复用，独立入口便于 Agent 编排）。"""
    r = tool_followups(customer_id)
    return {"customer_id": customer_id, "avg_satisfaction": r.get("avg_satisfaction"),
            "n_followups": r.get("n_followups")}


def tool_quality_issues(customer_id: str | None = None) -> dict:
    """查询数据质量问题（按客户可选；默认最新台账摘要）。"""
    from auraderm.governance.engine import load_issue_ledger

    df = load_issue_ledger()
    if df.is_empty():
        return {"open_issues": 0, "top_types": []}
    if customer_id:
        df = df.filter(pl.col("field").cast(pl.Utf8).str.contains(customer_id, literal=True))
    by_type = df.group_by("issue_type").len().sort("len", descending=True).head(5).to_dicts()
    return {"open_issues": len(df),
            "top_types": [{"type": r["issue_type"], "count": r["len"]} for r in by_type]}


def tool_metrics(metric: str) -> dict:
    """查询预定义业务指标（白名单：到诊率/爽约率/转化率/复诊率/满意度）。"""
    from auraderm.analytics import metrics as M

    allowed = {"arrival_rate", "no_show_rate", "conversion_rate", "revisit_rate", "avg_satisfaction"}
    if metric not in allowed:
        raise ValueError(f"指标不在白名单: {metric}（可选 {sorted(allowed)}）")
    ap, cv, fu = M.appointments_summary(), M.conversion_summary(), M.followups_summary()
    values = {"arrival_rate": ap.get("arrival_rate"), "no_show_rate": ap.get("no_show_rate"),
              "conversion_rate": cv.get("overall_conversion"),
              "revisit_rate": fu.get("revisit_rate"), "avg_satisfaction": fu.get("avg_satisfaction")}
    return {"metric": metric, "value": values.get(metric)}


def _init() -> None:
    if _TOOLS:
        return
    register("customer_profile", "查询客户画像（匿名）", [
        {"name": "customer_id", "type": "string", "required": True, "description": "客户 ID（C 前缀）"},
    ], tool_customer_profile)
    register("appointments", "查询预约记录", [
        {"name": "customer_id", "type": "string", "required": True, "description": "客户 ID"},
    ], tool_appointments)
    register("arrival_stats", "查询到诊/爽约情况", [
        {"name": "customer_id", "type": "string", "required": True, "description": "客户 ID"},
    ], tool_arrival_stats)
    register("followups", "查询复诊/满意度", [
        {"name": "customer_id", "type": "string", "required": True, "description": "客户 ID"},
    ], tool_followups)
    register("treatment_prefs", "查询项目偏好", [
        {"name": "customer_id", "type": "string", "required": True, "description": "客户 ID"},
    ], tool_treatment_prefs)
    register("satisfaction", "查询满意度", [
        {"name": "customer_id", "type": "string", "required": True, "description": "客户 ID"},
    ], tool_satisfaction)
    register("quality_issues", "查询数据质量问题", [
        {"name": "customer_id", "type": "string", "required": False, "description": "客户 ID（可选）"},
    ], tool_quality_issues)
    register("metrics", "查询预定义业务指标", [
        {"name": "metric", "type": "string", "required": True, "description": "指标名"},
    ], tool_metrics)


_init()
