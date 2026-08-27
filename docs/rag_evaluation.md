# RAG 评测（55 题，离线确定性）

## 结果（experiments/rag/eval/report.json 权威）
| 指标 | 值 |
| --- | --- |
| 评测题数 | 55（指标/字典/规则/模型边界/使用/质量 6 类） |
| retrieval hit rate@5 | 85.5%（分类：治理 100%、使用 100%、质量 100%、字典 80%、模型限制 72.7%、指标 72.7%） |
| context recall | 63.6% |
| answer groundedness | 75%（数值题 4/4 检索命中，3/4 回答含 gold 数值） |
| 幻觉标记 | 1 |
| 延迟 | 均值 3.1ms（P95 4.7ms，本地确定性检索） |

## 评测驱动修复（真实收益）
1. 中文 2-gram 分词修复（整串 token 导致 BM25 匹配为 0）；
2. 知识库字段条目标题加中文别名（数据字典命中 26.7% → 80%）；
3. 模型卡表格行结构化解析 + 数值行权重（数值题检索命中 0 → 4/4）；
4. 规则资源路径修复（缺失一级目录，规则条目从未加载 → 治理类命中 90%）。

## 复现
```bash
AURADERM_ROOT_DIR=~/auraderm-runtime PYTHONPATH=src \
  python src/auraderm/rag/evaluation.py
```
