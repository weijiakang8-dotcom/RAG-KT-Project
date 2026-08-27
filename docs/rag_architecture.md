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

## 选型说明（诚实）
- **BM25**：真实调用 rank-bm25（OKAPI）；
- **向量检索**：TF-IDF 向量（本地、零模型下载、零磁盘成本）。未使用 transformer
  embedding / bge-reranker——受本机磁盘与内存约束（16GB / 76GB 可用），且避免模型
  下载导致磁盘再次爆满；升级路线见下；
- **重排**：确定性规则（融合分+类型权重+长度惩罚），非 cross-encoder；
- 回答必须附引用（id/标题/来源），无来源不编造；LLM 不可用时离线模板回答。

## 升级路线（未实施，如实标注）
1. sentence-transformers embedding（MiniLM，约 90MB）+ bge-reranker（约 1.1GB）；
2. 需先评估磁盘（当前 hf 缓存 1.9GB，新增约 1.2GB 在可控范围，但需在磁盘 >20GB 时执行）。
