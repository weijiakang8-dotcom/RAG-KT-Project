"""RAG 混合检索：BM25 关键词召回 + TF-IDF 向量召回 + 融合 + 确定性重排。

选型说明（诚实）：
- BM25：rank-bm25（OKAPI BM25）真实调用；
- 向量检索：sklearn TfidfVectorizer 的 TF-IDF 向量 + cosine 相似度（本地、零模型下载、
  零磁盘成本；未使用 transformer embedding——受本机磁盘/内存约束，见 docs/rag_architecture.md）；
- 融合：Reciprocal Rank Fusion（RRF）；
- 重排：确定性规则（融合分 + 长度惩罚 + 类型加权），非 cross-encoder。
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from auraderm.rag.knowledge_base import load_knowledge_base

# 语料类型权重（确定性重排用）
TYPE_WEIGHT = {"指标定义": 1.15, "数据字典": 1.1, "数据治理规则": 1.05,
               "质量问题": 1.0, "使用说明": 0.95, "模型限制": 0.95,
               "模型卡指标行": 1.3,  # 数值行优先（数字类问题命中）
               "平台限制": 0.9, "合规边界": 0.9}

_TOKEN_RE = re.compile(r"[\w\u4e00-\u9fff]+")


def _tokenize(text: str) -> list[str]:
    """分词：英文按词；中文按 2-gram（无 jieba 依赖的中文检索方案）。"""
    out: list[str] = []
    for tok in _TOKEN_RE.findall(text.lower()):
        if any("\u4e00" <= ch <= "\u9fff" for ch in tok):
            if len(tok) == 1:
                out.append(tok)
            else:
                out.extend(tok[i:i + 2] for i in range(len(tok) - 1))
        else:
            out.append(tok)
    return out


class HybridRetriever:
    """BM25 + TF-IDF 混合检索器（构建一次，可复用）。"""

    def __init__(self, entries: list[dict] | None = None) -> None:
        self.entries = entries or load_knowledge_base()
        self._corpus = [f"{e['title']} {e['content']}" for e in self.entries]
        self._tokenized = [_tokenize(t) for t in self._corpus]
        from rank_bm25 import BM25Okapi  # noqa: PLC0415

        self._bm25 = BM25Okapi(self._tokenized)
        from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: PLC0415

        self._tfidf = TfidfVectorizer(tokenizer=_tokenize, lowercase=True, token_pattern=None)
        self._vec = self._tfidf.fit_transform(self._corpus)

    def _bm25_scores(self, query: str) -> np.ndarray:
        return np.asarray(self._bm25.get_scores(_tokenize(query)), dtype=float)

    def _vector_scores(self, query: str) -> np.ndarray:
        q = self._tfidf.transform([query])
        sims = (self._vec @ q.T).toarray().ravel()
        return sims

    def retrieve(self, query: str, top_k: int = 5, k1: float = 1.5,
                 b: float = 0.75) -> list[dict[str, Any]]:
        """混合检索：RRF 融合 + 确定性重排，返回 top_k 条目（含引用）。"""
        bm = self._bm25_scores(query)
        vec = self._vector_scores(query)
        n = len(self.entries)
        # RRF 融合
        rrf = np.zeros(n)
        for rank_list, weight in [(_argsort_desc(bm), 1.0), (_argsort_desc(vec), 1.0)]:
            for i, idx in enumerate(rank_list):
                rrf[idx] += weight / (60 + i + 1)
        # 确定性重排：融合分 + 类型权重 + 长度惩罚
        scores = rrf.copy()
        for i, e in enumerate(self.entries):
            scores[i] *= TYPE_WEIGHT.get(e.get("type", ""), 1.0)
            length = len(self._corpus[i])
            scores[i] *= min(1.0, 60.0 / max(length, 30)) ** 0.3  # 长文轻微惩罚
        order = np.argsort(-scores)[:top_k]
        out = []
        for idx in order:
            e = self.entries[idx]
            out.append({"id": e["id"], "title": e["title"], "content": e["content"][:400],
                        "source": e["source"], "type": e.get("type", ""),
                        "score": round(float(scores[idx]), 4),
                        "bm25_score": round(float(bm[idx]), 3),
                        "vector_score": round(float(vec[idx]), 4)})
        return out


def _argsort_desc(arr: np.ndarray) -> list[int]:
    return list(np.argsort(-arr))


def build_retriever() -> HybridRetriever:
    return HybridRetriever()
