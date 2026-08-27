"""客户跟进 Agent：LangGraph 编排（规划 → 工具调用 → 反思 → 人工审核）。

- 仅面向内部运营/咨询演示，仅使用合成 Aura Clinic 数据（synthetic=true）；
- 全部工具只读白名单；LLM 不可用时使用离线模板 planner/finalizer；
- 每次执行保存完整 trace（JSONL，append-only），可查询。

流程：用户需求 → planner(计划) → executor(白名单工具) → reflector(完整性检查)
      → finalizer(跟进建议 + 人工审核提示)。
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from auraderm.agent import tools
from auraderm.config import get_settings


class AgentState(TypedDict, total=False):
    input: str
    trace_id: str
    session_id: str
    plan: list[dict]
    tool_calls: list[dict]
    tool_results: dict[str, Any]
    reflection: str
    final_output: str
    provider: str
    model: str
    fallback_status: str
    created_at: str


def _make_llm_client():
    from auraderm.llm.client import make_client  # noqa: PLC0415

    return make_client()


# ----------------------------------------------------------------------
# 节点
# ----------------------------------------------------------------------

def planner(state: AgentState) -> dict:
    """生成工具调用计划（LLM 可用时由 LLM 生成 JSON；否则确定性模板）。"""
    text = state["input"]
    client = _make_llm_client()
    tools_spec = json.dumps([{"name": t["name"], "params": [p["name"] for p in t["params"]]}
                             for t in tools.list_tools()], ensure_ascii=False)
    if client.enabled:
        prompt = (
            f"你是医美机构运营助手。根据用户需求，从白名单工具中选择 1-3 个工具调用计划。\n"
            f"可用工具：{tools_spec}\n"
            f"用户需求：{text}\n"
            f"请只输出 JSON 数组，如 [{{\"tool\": \"customer_profile\", \"args\": {{\"customer_id\": \"C00001\"}}}}]。"
            f"若需求未指定客户 ID，用 \"customer_id\": \"C00001\" 作为演示客户。")
        try:
            reply = client.chat([{"role": "user", "content": prompt}], temperature=0)
            plan = json.loads(reply[reply.find("["):reply.rfind("]") + 1])
            if not isinstance(plan, list):
                raise ValueError("plan 非数组")
            return {"plan": plan, "provider": "llm", "model": client.model,
                    "fallback_status": "llm"}
        except Exception:  # noqa: BLE001
            pass
    # 离线模板计划：按关键词选择工具序列
    plan = []
    cid = "C00001"
    for kw, tool_name in [("画像", "customer_profile"), ("预约", "appointments"),
                          ("到诊", "arrival_stats"), ("爽约", "arrival_stats"),
                          ("复诊", "followups"), ("满意度", "satisfaction"),
                          ("偏好", "treatment_prefs"), ("项目", "treatment_prefs"),
                          ("质量", "quality_issues"), ("指标", "metrics"),
                          ("转化", "metrics"), ("到诊率", "metrics")]:
        if kw in text and tool_name not in [p["tool"] for p in plan]:
            plan.append({"tool": tool_name,
                         "args": {"customer_id": cid} if tool_name != "metrics" else
                         {"metric": "arrival_rate" if "到诊" in kw else "conversion_rate" if "转化" in kw else "no_show_rate"}})
    if not plan:
        plan = [{"tool": "customer_profile", "args": {"customer_id": cid}},
                {"tool": "followups", "args": {"customer_id": cid}},
                {"tool": "arrival_stats", "args": {"customer_id": cid}}]
    return {"plan": plan, "provider": "template", "model": "offline-template",
            "fallback_status": "template"}


def executor(state: AgentState) -> dict:
    """按计划调用白名单工具；单工具失败记录并继续。"""
    calls, results = [], {}
    for item in state.get("plan", []):
        try:
            out = tools.call_tool(item["tool"], item.get("args", {}))
            calls.append({"tool": item["tool"], "args": item.get("args", {}), "ok": True})
            results[item["tool"]] = out["result"]
        except Exception as e:  # noqa: BLE001
            calls.append({"tool": item["tool"], "args": item.get("args", {}), "ok": False,
                          "error": str(e)[:120]})
            results[item["tool"]] = {"error": str(e)[:120]}
    return {"tool_calls": calls, "tool_results": results}


def reflector(state: AgentState) -> dict:
    """反思：检查工具结果完整性，给出下一步建议。"""
    results = state.get("tool_results", {})
    missing = [t for t, r in results.items() if isinstance(r, dict) and r.get("error")]
    low_info = [t for t, r in results.items()
                if isinstance(r, dict) and r.get("found") is False]
    notes = []
    if missing:
        notes.append(f"{len(missing)} 个工具调用失败：{missing}")
    if low_info:
        notes.append(f"客户不存在或数据缺失：{low_info}，建议人工核实客户 ID")
    if state.get("fallback_status") == "template":
        notes.append("LLM 不可用，使用离线模板规划（结果仍为确定性工具输出）")
    if not notes:
        notes.append("工具结果完整，数据来源为合成演示数据（synthetic=true）")
    return {"reflection": "；".join(notes)}


def finalizer(state: AgentState) -> dict:
    """生成跟进建议 + 人工审核提示（LLM 可用时润色，否则模板）。"""
    results = state.get("tool_results", {})
    profile = results.get("customer_profile", {})
    fu = results.get("followups", {})
    arrival = results.get("arrival_stats", {})
    parts = []
    if profile.get("found"):
        parts.append(f"客户 {profile.get('age_group')} / {profile.get('gender')}，"
                     f"渠道 {profile.get('source_channel')}")
    if fu:
        parts.append(f"复诊率 {fu.get('revisit_rate')}%，满意度 {fu.get('avg_satisfaction')} 分")
    if arrival:
        parts.append(f"到诊率 {arrival.get('arrival_rate')}%，爽约 {arrival.get('no_show_rate')}%")
    base = ("根据平台数据：" + "；".join(parts) + "。") if parts else "根据平台数据：暂无完整画像。"
    suggestion = "建议：48 小时内安排回访，优先跟进复诊意愿与满意度反馈；如满意度偏低，转交门店主管人工复核。"
    audit = "【人工审核】以上建议仅为内部运营演示（合成数据），不构成医疗建议；执行前需人工复核。"
    client = _make_llm_client()
    if client.enabled:
        try:
            text = client.chat([
                {"role": "system", "content": "你是医美机构运营助手。基于结构化事实生成简洁的客户跟进建议，"
                                              "不编造数字、不提供医疗建议，结尾必须包含人工审核提示。"},
                {"role": "user", "content": f"事实：{base}\n建议框架：{suggestion}"},
            ], temperature=0.3)
            return {"final_output": text}
        except Exception:  # noqa: BLE001
            pass
    return {"final_output": base + "\n" + suggestion + "\n" + audit}


# ----------------------------------------------------------------------
# Trace 存储（append-only JSONL）
# ----------------------------------------------------------------------

def _trace_path() -> Path:
    s = get_settings()
    p = s.experiments_dir / "agent" / "traces.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def save_trace(state: AgentState) -> None:
    record = {k: state.get(k) for k in
              ["trace_id", "session_id", "input", "plan", "tool_calls", "tool_results",
               "reflection", "final_output", "provider", "model", "fallback_status", "created_at"]}
    with open(_trace_path(), "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    # 同步写入统一 observability trace（Langfuse 可用时优先）
    from auraderm.observability.langfuse_client import record_trace  # noqa: PLC0415

    record_trace(
        "agent", session_id=state.get("session_id", "demo"),
        spans=[{"name": c["tool"], "ok": c.get("ok", True),
                "meta": {"args": c.get("args", {})}} for c in state.get("tool_calls", [])],
        summary=state.get("final_output", ""),
        fallback=state.get("fallback_status") != "llm",
        meta={"input": state.get("input", ""), "provider": state.get("provider"),
              "model": state.get("model")})


def list_traces(limit: int = 50) -> list[dict]:
    p = _trace_path()
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out[-limit:]


def run_followup_agent(user_input: str, session_id: str = "demo") -> dict:
    """执行一次完整 Agent 流程，返回结构化结果（含 trace_id）。"""
    trace_id = f"agent-{int(time.time() * 1000)}"
    graph = _build_graph()
    state = {"input": user_input, "trace_id": trace_id, "session_id": session_id,
             "created_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    final = graph.invoke(state)
    save_trace(final)
    return final


def _build_graph():
    g = StateGraph(AgentState)
    g.add_node("planner", planner)
    g.add_node("executor", executor)
    g.add_node("reflector", reflector)
    g.add_node("finalizer", finalizer)
    g.add_edge(START, "planner")
    g.add_edge("planner", "executor")
    g.add_edge("executor", "reflector")
    g.add_edge("reflector", "finalizer")
    g.add_edge("finalizer", END)
    return g.compile()
