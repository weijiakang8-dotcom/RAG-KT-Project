"""Agent 模块测试（离线模板路径，无网络/无 LLM 依赖）。"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.smoke


@pytest.fixture(autouse=True)
def _data_ready(tmp_settings):
    """确保合成数据与治理事实层就绪。"""
    from auraderm.governance.fixes import run_standardization
    from auraderm.synthetic.generator import write_clinic_dataset

    if not (tmp_settings.synthetic_dir / "governed" / "customers.parquet").exists():
        write_clinic_dataset(seed=21, n_customers=60, n_treatments=120)
        run_standardization()
    yield


def test_tools_whitelist_and_schema():
    from auraderm.agent import tools

    names = {t["name"] for t in tools.list_tools()}
    assert {"customer_profile", "appointments", "arrival_stats", "followups",
            "treatment_prefs", "satisfaction", "quality_issues", "metrics"} <= names
    # 白名单拒绝
    with pytest.raises(ValueError):
        tools.call_tool("drop_table", {})
    # 参数校验
    with pytest.raises(ValueError):
        tools.call_tool("customer_profile", {})


def test_tools_readonly_results():
    from auraderm.agent import tools

    r = tools.call_tool("customer_profile", {"customer_id": "C00001"})
    assert r["tool"] == "customer_profile"
    assert "result" in r and "found" in r["result"]
    r2 = tools.call_tool("arrival_stats", {"customer_id": "C00001"})
    assert "arrival_rate" in r2["result"]
    r3 = tools.call_tool("metrics", {"metric": "arrival_rate"})
    assert "value" in r3["result"]
    with pytest.raises(ValueError):
        tools.call_tool("metrics", {"metric": "secret_sql"})


def test_agent_flow_offline(monkeypatch, tmp_settings):
    """完整 Agent 流程：规划→工具→反思→输出；LLM 禁用走模板。"""
    from auraderm.agent.core import list_traces, run_followup_agent

    r = run_followup_agent("查看客户 C00001 的到诊和满意度，给出跟进建议", session_id="test-session")
    # trace 字段完整
    for key in ["trace_id", "session_id", "input", "plan", "tool_calls", "tool_results",
                "reflection", "final_output", "provider", "model", "fallback_status", "created_at"]:
        assert key in r, f"缺少 {key}"
    assert r["trace_id"].startswith("agent-")
    assert len(r["tool_calls"]) >= 1
    assert all("tool" in c for c in r["tool_calls"])
    # 人工审核提示
    assert "人工审核" in r["final_output"] or "复核" in r["final_output"]
    # trace 落盘
    traces = list_traces()
    assert any(t["trace_id"] == r["trace_id"] for t in traces)


def test_agent_tool_failure_recovery(tmp_settings):
    """单工具失败不中断流程（白名单外参数）。"""
    from auraderm.agent.core import run_followup_agent

    # 输入含不存在客户 → customer_profile found=False，流程仍完成
    r = run_followup_agent("查看客户 C99999 的画像", session_id="fail-test")
    assert r["final_output"]
    assert any(c["ok"] for c in r["tool_calls"]) or r["reflection"]


def test_agent_api_endpoints(tmp_settings):
    """API：followup / traces / tools。"""
    from fastapi.testclient import TestClient

    from auraderm.api.app import create_app

    c = TestClient(create_app())
    r = c.get("/api/agent/tools")
    assert r.status_code == 200 and len(r.json()) >= 8
    r2 = c.post("/api/agent/followup", json={"input": "查看客户 C00001 的满意度", "session_id": "api-test"})
    assert r2.status_code == 200
    assert "final_output" in r2.json()
    r3 = c.get("/api/agent/traces")
    assert r3.status_code == 200 and any(t["session_id"] == "api-test" for t in r3.json())
    # 空输入 400
    r4 = c.post("/api/agent/followup", json={"input": "", "session_id": "x"})
    assert r4.status_code == 400
