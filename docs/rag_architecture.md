# RAG 架构与选型（知识库问答）

## 实现：BM25 + TF-IDF 向量混合检索 + RRF 融合 + 确定性重排

```
用户问题 → 查询处理（中英分词：英文按词 / 中文 2-gram）
  → BM25 关键词召回（rank-bm25，真实调用）
  → TF-IDF 向量召回（sklearn TfidfVectorizer + cosine）
  → RRF 融合（Reciprocal Rank Fusion）
  → 确定性重排（融合分 × 类型权重 × 长度惩罚）
  → 上下文截断 → LLM / 离线模板回答 → 引用来源
```

## 知识库（本地构建，零外部下载）
数据字典（字段/枚举/脱敏，含中文别名）、23 条治理规则、指标定义、
平台文档（模型卡/合规/限制/工作流）、质量问题 FAQ —— 共 112+ 条目。

## 检索实现（两档，均可真实运行）
- **默认（TF-IDF）**：BM25 + TfidfVectorizer 向量 + RRF + 确定性重排（零模型下载）；
- **增强（transformer，已接入）**：BM25 + **BAAI/bge-small-zh-v1.5** embedding（95MB）
  + RRF + **BAAI/bge-reranker-base** cross-encoder 重排（1.1GB）；
  切换：`HybridRetriever(use_transformer=True)` / 评测脚本 `--use-transformer`。

## 对比评测（55 题，experiments/rag/eval/retriever_comparison.json 权威）
| 检索器 | hit@5 | context recall | 延迟均值 |
| --- | --- | --- | --- |
| TF-IDF（默认） | 85.5% | 63.6% | 3.1ms |
| bge embedding + rerank | **92.7%** | **72.7%** | 262ms |

- 回答必须附引用（id/标题/来源），无来源不编造；LLM 不可用时离线模板回答。
