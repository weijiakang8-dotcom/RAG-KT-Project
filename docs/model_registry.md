# 模型与实验登记（Model Registry）

## 实验登记（JSONL，SHA256 防覆盖）
- 路径：`experiments/registry.jsonl`；每次实验记录 task/run_id/config/data_versions/
  summary/artifact 路径/commit/时间；
- 防覆盖：同 task 同 run_id 已存在且摘要不同 → 拒绝写入；
- 汇总：`experiments/results_summary.csv`（真实影像实验权威数字，README 与之保持一致）。

## 模型清单
| 模型 | 数据 | 定位 | 登记 |
| --- | --- | --- | --- |
| EfficientNet-B0 恶性风险分层 | DermaMNIST-C（真实） | 域内验证案例（非诊断） | malignancy/* |
| 元数据 XGBoost（clean/full） | DermaMNIST-C 元数据（真实） | 消融 + 泄漏识别 | metadata_baseline_* |
| XGBoost 转化预测 | Aura Clinic（合成） | 流程演示 | xgb_conversion_demo |
| Qwen2.5-0.5B + LoRA | Aura Clinic（合成） | 领域微调研究 | experiments/finetuned/（manifest.json） |

## 产物可追溯
每个正式产物记录：数据版本 + 数据 hash（sha256）+ 代码 commit + 配置 + 模型版本 +
随机种子 + 运行时间 + 环境（manifest.json / evaluation_manifest.json）。
