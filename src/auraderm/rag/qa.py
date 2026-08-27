"""RAG 问答管线：检索 → 上下文 → LLM/离线模板 → 带引用回答。

- 回答必须附引用（retrieved 文档 id/标题/来源），无来源不回答事实性问题；
- LLM 不可用时使用离线模板（拼接 top-1 引用内容 + 引用标注）；
- 全部检索过程可记录（retrieval trace）。
"""

from __future__ import annotations

import time
from typing import Any

from auraderm.rag.retriever import HybridRetriever, build_retriever

_retriever: HybridRetriever | None = None


def get_retriever() -> HybridRetriever:
    global _retriever
    if _retriever is None:
        _retriever = build_retriever()
    return _retriever


def _format_context(docs: list[dict]) -> str:
    return "\n\n".join(f"[{i + 1}] {d['title']}：{d['content']}" for i, d in enumerate(docs))


def _template_answer(question: str, docs: list[dict]) -> str:
    if not docs:
        return "未检索到相关知识，无法回答（无来源不编造）。"
    top_n = docs[:2]  # 前 2 条引用，提高关键数值出现概率
    parts = [f"根据平台知识库（引用：{d['title']}，来源 {d['source']}）：\n{d['content'][:180]}"
             for d in top_n]
    return "\n\n".join(parts) + f"\n\n参考文档：{len(docs)} 篇。"


def ask(question: str, top_k: int = 4, use_llm: bool = True,
        retriever: HybridRetriever | None = None) -> dict[str, Any]:
    """RAG 问答：返回回答、引用列表、检索统计与延迟。"""
    t0 = time.time()
    r = retriever or get_retriever()
    docs = r.retrieve(question, top_k=top_k)
    retrieved_ms = round((time.time() - t0) * 1000, 1)

    fallback = False
    if use_llm:
        from auraderm.llm.client import make_client  # noqa: PLC0415

        client = make_client()
        if client.enabled:
            try:
                answer = client.chat([
                    {"role": "system", "content": "你是医美机构知识库助手。只能基于给定上下文回答，"
                                                  "不能编造；回答末尾列出引用编号 [1][2]。"},
                    {"role": "user", "content": f"问题：{question}\n\n上下文：\n{_format_context(docs)}"},
                ], temperature=0.2)
            except Exception:  # noqa: BLE001
                fallback = True
                answer = _template_answer(question, docs)
        else:
            fallback = True
            answer = _template_answer(question, docs)
    else:
        fallback = True
        answer = _template_answer(question, docs)

    return {
        "question": question, "answer": answer,
        "references": [{"id": d["id"], "title": d["title"], "source": d["source"],
                        "content": d["content"], "score": d["score"]} for d in docs],
        "retrieval": {"n_hits": len(docs), "retrieved_ms": retrieved_ms,
                      "total_ms": round((time.time() - t0) * 1000, 1)},
        "fallback": fallback,
        "provider": "llm" if not fallback else "template",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def rebuild_knowledge(out_dir=None) -> dict:
    """重建知识库并刷新检索器。"""
    global _retriever
    from auraderm.rag.knowledge_base import build_knowledge_base  # noqa: PLC0415

    entries, stats = build_knowledge_base(out_dir=out_dir)
    _retriever = HybridRetriever(entries)
    stats["n_entries"] = len(entries)
    return stats


if __name__ == "__main__":
    import sys

    rebuild_knowledge()
    for q in ["客户编号重复有什么影响？", "到诊率是怎么计算的？", "模型的适用边界是什么？"]:
        r = ask(q)
        print(f"Q: {q}\nA: {r['answer'][:100]}...\n引用: {[d['title'] for d in r['references']]}\n")
    sys.exit(0)
