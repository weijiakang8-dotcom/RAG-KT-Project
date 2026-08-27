# 推理性能与量化评估（LLM Inference）

## 结果（experiments/llm_inference/ 权威，MPS / torch 2.13 / 16GB 内存）
| 模型 | 延迟均值ms | P50 | P95 | 内存增量MB | 权重大小MB |
| --- | --- | --- | --- | --- | --- |
| 基座 0.5B | 2560 | 2552 | 2650 | 186 | 942 |
| LoRA 0.5B | 2288 | 2820 | 3183 | 0（加载于基座之上） | adapter 16.8（-98.2%） |

## 量化：MLX 4bit 已完成（Apple 原生）
- **MLX 4bit 量化已执行**：Qwen2.5-0.5B → 276MB（原 942MB，-71%），4.5 bits/weight，
  产物 `experiments/mlx_models/qwen25-0.5b-4bit`；
- **OpenAI 兼容推理服务已运行**：`mlx_lm.server --port 8090`（127.0.0.1:8090，
  实测 chat completion 正常、生成 2.2s/64 tokens）；
- 启动：`python -m mlx_lm.server --model experiments/mlx_models/qwen25-0.5b-4bit --port 8090`。

## 未执行（如实）
- GGUF/INT8（llama.cpp 工具链未安装）；vLLM（不支持 MPS）——以 MLX 作为 Apple 原生等价方案；
- 不声称"已完成 vLLM 部署"；MLX 为替代实现。

## 复现
```bash
AURADERM_ROOT_DIR=~/auraderm-runtime HF_HOME=~/auraderm-runtime/hf_cache PYTHONPATH=src \
  python scripts/evaluate_inference.py \
  --base-model Qwen/Qwen2.5-0.5B-Instruct \
  --adapter experiments/finetuned/auraderm_qwen05/adapter
```
