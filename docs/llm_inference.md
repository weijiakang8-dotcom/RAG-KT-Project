# 推理性能与量化评估（LLM Inference）

## 结果（experiments/llm_inference/ 权威，MPS / torch 2.13 / 16GB 内存）
| 模型 | 延迟均值ms | P50 | P95 | 内存增量MB | 权重大小MB |
| --- | --- | --- | --- | --- | --- |
| 基座 0.5B | 2560 | 2552 | 2650 | 186 | 942 |
| LoRA 0.5B | 2288 | 2820 | 3183 | 0（加载于基座之上） | adapter 16.8（-98.2%） |

## 量化评估结论（如实）
- bitsandbytes 4bit（QLoRA 依赖）不支持 Apple Silicon/MPS；
- GGUF/llama.cpp 需额外工具链（未安装）；
- **当前环境未执行 INT8/GGUF 量化**；路线（llama.cpp 或 MLX 量化）列为后续工作；
- 不声称"已完成量化部署"。

## 复现
```bash
AURADERM_ROOT_DIR=~/auraderm-runtime HF_HOME=~/auraderm-runtime/hf_cache PYTHONPATH=src \
  python scripts/evaluate_inference.py \
  --base-model Qwen/Qwen2.5-0.5B-Instruct \
  --adapter experiments/finetuned/auraderm_qwen05/adapter
```
