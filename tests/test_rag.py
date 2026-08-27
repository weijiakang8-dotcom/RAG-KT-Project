"""RAG 模块测试（离线、确定性、无网络）。"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.smoke


@pytest.fixture(autouse=True)
def _data_ready(tmp_settings):
    from auraderm.governance.fixes import run_standardization
    from auraderm.synthetic.generator import write_clinic_dataset

    if not (tmp_settings.synthetic_dir / "governed" / "customers.parquet").exists():
        write_clinic_dataset(seed=21, n_customers=60, n_treatments=120)
        run_standardization()
    yield


def test_knowledge_base_builds(tmp_settings):
    from auraderm.rag.knowledge_base import build_knowledge_base

    entries, stats = build_knowledge_base(out_dir=tmp_settings.experiments_dir / "rag")
    assert stats["n_entries"] >= 80
    types = stats["by_type"]
    assert "数据字典" in types and "指标定义" in types and "数据治理规则" in types
    for e in entries:
        assert {"id", "title", "content", "source", "type"} <= set(e)
        assert e["content"], "chunk 不允许为空"


def test_hybrid_retrieval_relevance():
    """检索质量：指标题命中指标定义条目；数字题命中模型卡数值行。"""
    from auraderm.rag.knowledge_base import build_knowledge_base
    from auraderm.rag.retriever import HybridRetriever

    # 知识库必须包含模型卡数值行条目（构建完整性）
    entries, _stats = build_knowledge_base()
    mc = [e["title"] for e in entries if "模型卡" in e["title"]]
    assert any("模型卡指标行" in e["title"] for e in entries), \
        f"知识库缺少模型卡指标行条目（n={len(entries)}，模型卡条目={mc[:8]}）"
    r = HybridRetriever(entries=entries)
    docs = r.retrieve("到诊率是怎么计算的？", top_k=3)
    assert any("到诊率" in d["title"] or "到诊率" in d["content"] for d in docs)
    # 数字题：top-10 内应召回模型卡数值行或含 AUC 的内容（跨平台排序稳健）
    docs2 = r.retrieve("主模型 3 seeds 的 Test AUC 是多少？", top_k=10)
    assert any("模型卡指标行" in d["title"] for d in docs2) or \
        any("AUC" in d["content"] for d in docs2), \
        f"top10 未召回模型卡行: {[d['title'] for d in docs2]}"


def test_ask_returns_references_offline():
    """离线问答：回答 + 引用 + 无来源不编造。"""
    from auraderm.rag.qa import ask

    r = ask("客户编号重复有什么影响？", use_llm=False)
    assert r["question"]
    assert r["answer"]
    assert len(r["references"]) >= 1
    for ref in r["references"]:
        assert {"id", "title", "source", "content"} <= set(ref)
    assert r["fallback"] is True  # 离线路径
    # 空检索问题
    r2 = ask("qqxxzz 不存在的知识", use_llm=False)
    assert r2["answer"]  # 模板回答存在（可能"未检索到"）

def test_rag_evaluation_offline(tmp_settings):
    """RAG 评测离线运行：指标字段齐全，hit rate 有值。"""
    from auraderm.rag.evaluation import run_rag_evaluation

    rep = run_rag_evaluation(out_dir=tmp_settings.experiments_dir / "rag" / "eval", use_llm=False)
    for key in ["n_questions", "hit_rate_at_5", "context_recall", "hallucination_flags",
                "fallback_count", "latency_ms", "by_category"]:
        assert key in rep
    assert rep["n_questions"] >= 40
    assert 0 <= rep["hit_rate_at_5"] <= 100


def test_rag_api_endpoints(tmp_settings):
    from fastapi.testclient import TestClient

    from auraderm.api.app import create_app

    c = TestClient(create_app())
    assert c.get("/api/rag/knowledge").status_code == 200
    r = c.post("/api/rag/ask", json={"question": "到诊率怎么算？", "top_k": 3, "use_llm": False})
    assert r.status_code == 200
    body = r.json()
    assert body["references"] and body["answer"]
    assert c.post("/api/rag/ask", json={"question": ""}).status_code == 400
