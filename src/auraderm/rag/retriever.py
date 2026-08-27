"""RAG 混合检索：BM25 关键词召回 + 向量召回 + RRF 融合 + 重排。

- BM25：rank-bm25（OKAPI BM25）真实调用；
- 向量检索（默认）：sklearn TfidfVectorizer TF-IDF 向量 + cosine（本地、零模型下载）；
- 向量检索（可选 use_transformer=True）：BAAI/bge-small-zh-v1.5 embedding + cosine；
- 重排（可选）：BAAI/bge-reranker-base cross-encoder；默认确定性规则（融合分+类型权重+长度惩罚）。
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
    """BM25 + 向量混合检索器（TF-IDF 默认；use_transformer=True 时用 bge embedding + rerank）。"""

    def __init__(self, entries: list[dict] | None = None, use_transformer: bool = False) -> None:
        self.entries = entries or load_knowledge_base()
        self._corpus = [f"{e['title']} {e['content']}" for e in self.entries]
        self._tokenized = [_tokenize(t) for t in self._corpus]
        self.use_transformer = use_transformer
        self._reranker = None
        from rank_bm25 import BM25Okapi  # noqa: PLC0415

        self._bm25 = BM25Okapi(self._tokenized)
        if use_transformer:
            from sentence_transformers import CrossEncoder, SentenceTransformer  # noqa: PLC0415

            self._embed = SentenceTransformer("BAAI/bge-small-zh-v1.5")
            self._vec = self._embed.encode(self._corpus, normalize_embeddings=True)
            self._reranker = CrossEncoder("BAAI/bge-reranker-base")
        else:
            from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: PLC0415

            self._tfidf = TfidfVectorizer(tokenizer=_tokenize, lowercase=True, token_pattern=None)
            self._vec = self._tfidf.fit_transform(self._corpus)

    def _bm25_scores(self, query: str) -> np.ndarray:
        return np.asarray(self._bm25.get_scores(_tokenize(query)), dtype=float)

    def _vector_scores(self, query: str) -> np.ndarray:
        if self.use_transformer:
            q = self._embed.encode([query], normalize_embeddings=True)
            return (self._vec @ q.T).ravel()
        q = self._tfidf.transform([query])
        return (self._vec @ q.T).toarray().ravel()

    def retrieve(self, query: str, top_k: int = 5, k1: float = 1.5,
                 b: float = 0.75) -> list[dict[str, Any]]:
        """混合检索：RRF 融合 + 重排（cross-encoder 或确定性），返回 top_k 条目。"""
        bm = self._bm25_scores(query)
        vec = self._vector_scores(query)
        n = len(self.entries)
        # RRF 融合
        rrf = np.zeros(n)
        for rank_list in [_argsort_desc(bm), _argsort_desc(vec)]:
            for i, idx in enumerate(rank_list):
                rrf[idx] += 1.0 / (60 + i + 1)
        # 确定性评分：融合分 + 类型权重 + 长度惩罚（reranker 存在时仅用于候选选择）
        scores = rrf.copy()
        for i, e in enumerate(self.entries):
            scores[i] *= TYPE_WEIGHT.get(e.get("type", ""), 1.0)
            length = len(self._corpus[i])
            scores[i] *= min(1.0, 60.0 / max(length, 30)) ** 0.3
        order = np.argsort(-scores)[: max(top_k * 4, 12)]  # 候选集
        if self._reranker is not None:
            pairs = [[query, self._corpus[i]] for i in order]
            rk = self._reranker.predict(pairs)
            order = [i for _, i in sorted(zip(rk, order, strict=False), key=lambda z: -z[0])][:top_k]
        else:
            order = order[:top_k]
        out = []
        for idx in order:
            e = self.entries[idx]
            out.append({"id": e["id"], "title": e["title"], "content": e["content"][:600],
                        "source": e["source"], "type": e.get("type", ""),
                        "score": round(float(scores[idx]), 4),
                        "bm25_score": round(float(bm[idx]), 3),
                        "vector_score": round(float(vec[idx]), 4)})
        return out


def _argsort_desc(arr: np.ndarray) -> list[int]:
    return list(np.argsort(-arr))


def build_retriever(use_transformer: bool = False) -> HybridRetriever:
    return HybridRetriever(use_transformer=use_transformer)
