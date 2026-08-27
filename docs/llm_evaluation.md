# 领域评测体系（LLM Evaluation）

## 方法
- 固定评测集：数字一致性（指标题，ground truth 来自确定性计算）+ 关键词忠实度（术语/质量题）；
- 指标：数字命中率、关键词命中率、幻觉标记、格式正确率、失败率、fallback 次数、延迟（mean/p50/p95）；
- 样本级结果落盘（JSON），可审计。

## 三线对比结果（experiments/finetuned/eval/）
| 模型 | 数字命中% | 关键词% | 幻觉 | 格式% | 延迟均值ms |
| --- | --- | --- | --- | --- | --- |
| 基座 0.5B | 0.0 | 0.0 | 1 | 100 | 5571 |
| LoRA 0.5B | 0.0 | 0.0 | 1 | 100 | 2891 |
| API 模型（gpt-5.6-sol） | 100.0 | 100.0 | 0 | 100 | 3538 |

**结论（如实）**：微调后未超过基座模型——0.5B 基座能力上限 + 96 条合成数据不足以改变数字推理；
这是有效实验结论（API 模型经平台"确定性计算+LLM 润色"架构达到 100%）。LoRA 相比基座延迟下降约 48%。

## 评测驱动修复（真实收益）
评测管线抓出并修复 3 个真实 bug：
1. 意图关键词缺失（"到诊/爽约/复诊"无法路由）→ 数字命中 20% → 100%；
2. patient 意图抢占"客户满意度"路由 → 调整意图优先级（具体意图优先）；
3. 模板重复文本/数字提取误判年份 → 修复。

## 复现
```bash
AURADERM_ROOT_DIR=~/auraderm-runtime HF_HOME=~/auraderm-runtime/hf_cache PYTHONPATH=src \
  python scripts/evaluate_models.py \
  --base-model Qwen/Qwen2.5-0.5B-Instruct \
  --adapter experiments/finetuned/auraderm_qwen05/adapter
```
