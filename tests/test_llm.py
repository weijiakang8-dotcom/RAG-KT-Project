"""LLM 客户端降级测试（无 key → 模板；有 key 但网络失败 → 模板）。"""

from __future__ import annotations

from auraderm.config import Settings
from auraderm.llm.client import LLMClient, LLMUnavailable


def test_disabled_by_default():
    s = Settings(llm_enabled=False, llm_api_key="", llm_base_url="")
    c = LLMClient(s)
    assert c.enabled is False
    with pytest.raises(LLMUnavailable):
        c.chat([{"role": "user", "content": "hi"}])


def test_fallback_explain_issue():
    s = Settings(llm_enabled=False)
    c = LLMClient(s)
    r = c.explain_issue({"rule_id": "dup_patient", "category": "uniqueness", "severity": "high",
                         "message": "按 patient_id 查重：5 行重复", "samples": [{"patient_id": "P001"}],
                         "suggestion": "合并重复档案"}, "clinic_operations")
    assert r["source"] == "template"
    assert "dup_patient" in r["text"]
    assert "合并重复档案" in r["text"]


def test_fallback_metric_question():
    s = Settings(llm_enabled=False)
    c = LLMClient(s)
    metrics = {"patient": {"synthetic": True, "total_customers": 123,
                           "by_gender": [{"gender": "female", "c": 100}],
                           "by_channel": [{"source_channel": "微信", "c": 50}]}}
    r = c.answer_metric_question("客户总数？", metrics)
    assert r["source"] == "template"
    assert r["intent"] == "patient"
    assert "123" in r["text"]
    # 业务化文案：无 JSON、有人类可读的中文
    assert "[" not in r["text"]
    assert "客户档案共 123" in r["text"]


def test_unknown_intent():
    s = Settings(llm_enabled=False)
    c = LLMClient(s)
    r = c.answer_metric_question("今天天气如何", {})
    assert r["intent"] is None
    assert "未识别" in r["text"]


def test_network_failure_falls_back(monkeypatch):
    """有 key 但端点失败 → 模板降级而不是抛错。"""
    s = Settings(llm_enabled=True, llm_api_key="k", llm_base_url="http://127.0.0.1:1/v1",
                 llm_timeout_seconds=0.5)
    c = LLMClient(s)
    assert c.enabled is True
    r = c.explain_issue({"rule_id": "r1", "category": "validity", "severity": "low",
                         "message": "x", "samples": [], "suggestion": "y"}, "ds")
    assert r["source"] == "template"


import pytest  # noqa: E402
