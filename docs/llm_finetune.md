# LoRA 领域微调（LLM Fine-tuning）

## 状态：已完成（真实训练 + 可复现）

## 数据飞轮：指令数据构造
- 数据源：治理后的 canonical 事实层（Aura Clinic 合成数据，synthetic=true）；
- 任务模板 5 类：指标问答 / 记录解读 / 业务分类 / 质量解释 / 术语解释；
- 答案全部来自确定性计算（不依赖 LLM 生成，杜绝答案污染）；去重 + 字段校验 + 可追溯（checksum）；
- 产出：96 条 JSONL（`experiments/instruction_data/instruction_data_latest.jsonl`），
  可重复生成（`python src/auraderm/llm/instruction_data.py`）。

## 训练配置（manifest.json 权威）
| 项 | 值 |
| --- | --- |
| 基座 | Qwen/Qwen2.5-0.5B-Instruct（本地缓存，HuggingFace） |
| 数据 | 96 条指令（sha256 f29b1f66…） |
| 训练 | 3 epochs / 36 steps，loss 3.37 → 0.51 → final 1.50 |
| LoRA | r=8, alpha=16, 可训练 4.40M 参数（总 498M，0.88%） |
| 环境 | MPS（Apple Silicon），torch 2.13，约 1.5 分钟 |
| 产物 | `experiments/finetuned/auraderm_qwen05/`（adapter + manifest + loss_curve.png） |

## 复现
```bash
AURADERM_ROOT_DIR=~/auraderm-runtime HF_HOME=~/auraderm-runtime/hf_cache PYTHONPATH=src \
  python scripts/finetune.py \
  --base-model Qwen/Qwen2.5-0.5B-Instruct \
  --data experiments/instruction_data/instruction_data_latest.jsonl \
  --epochs 3 --lora-r 8 --output experiments/finetuned/auraderm_qwen05
```

## 诚实边界
- 训练数据为**合成数据**，模型仅验证流程与领域适配能力，不代表真实业务效果；
- 0.5B 基座数字推理能力有限（评测见 llm_evaluation.md）；
- 未在 16GB 内存 MacBook 上训练 1.5B（显存不可行）；量化/更大模型见 llm_inference.md。
