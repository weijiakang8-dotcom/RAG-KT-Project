# 实验协议（Experiments）

> 目标：任何正式实验可复现、可审计、不可静默覆盖。
> 登记器实现：`src/auraderm/experiment/registry.py`（JSONL + SHA256 + git-sha + 防覆盖 CSV）。

## 1. 协议要素（每个实验必须记录）

| 要素 | 存放位置 |
| --- | --- |
| 数据集名称与版本 | run.json `data_versions`（如 dermamnist_c@2024-06-11） |
| 下载地址与 SHA256 | `data/manifests/versions.json` |
| 数据处理版本 | run.json `config`（含 data_version） |
| 代码 commit | run.json `env.git_sha`（`git rev-parse HEAD`） |
| 配置文件 | run.json `config`（完整 TrainConfig 快照） |
| 随机种子 | config.seed（多 seed 实验每个 run 独立） |
| 划分方式 | 官方 split（train/val/test 8,215/573/1,227）；病灶级泄漏审计见第 5 节 |
| 是否按患者级切分 | 图像级（官方 split 无法获得患者 ID）；泄漏审计结果随实验记录 |
| 是否按时间切分 | 不适用（静态影像数据，无采集时间字段） |
| 模型参数 | run.json config（模型名/epochs/batch/lr/…） |
| 训练时间 | summary.train_seconds |
| 最佳 checkpoint | run 目录 `best.pt`（val AUC 选优）+ config.json |
| 评估指标 | summary.test（AUC/PR-AUC/F1/P/R/Acc/Brier/ECE/混淆矩阵） |
| 置信区间 | summary.test.auc_ci / pr_auc_ci（bootstrap 1000，种子固定） |
| 运行环境 | run.json env（python/torch/mps/平台） |
| 失败实验 | 保留（run 目录不删除；`--quick` 冒烟产物与正式实验目录分离） |

## 2. 防覆盖规则

- 同一 run_id 的 `summary.json` 只能写一次（拒绝覆盖）；
- 同一 run 的 artifact 同名拒绝登记；
- 聚合 `experiments/results_summary.csv` 按 (task, run_id) 唯一，重复写入拒绝；
- 数据版本 (dataset, version) 内容不可变，`--force` 需显式并写审计；
- 质量报告同 report_id 拒绝重复持久化。

## 3. 划分与泄漏控制

1. 主实验沿用 DermaMNIST-C 官方 split（与发表基准可比）；
2. **病灶级泄漏审计**：`auraderm.ml.dataset.leak_audit` 检查同 lesion_id 是否跨 split，结果记录在实验/数据卡（HAM10000 中同一病灶多图是已知现象）；
3. 外部验证集（Fitzpatrick17k atlas）与训练数据**完全不相交**（不同数据集、不同模态）；
4. 元数据基线使用 CSV 自带 split，与图像实验同源不同制品（npz/CSV 计数差异已记录）。

## 4. 多 seed 与统计规范

- 每个正式配置 ≥3 seeds（默认 42/2024/7），报告 mean ± std；
- test 每 seed 仅评估一次（val 上选优）；
- bootstrap 95% CI（n=1000，seed=42）；
- 差异解读：仅在 CI 不重叠且差值大于噪声水平时讨论差异，否则如实报告"无显著差异"。

## 5. 消融矩阵（正式实验清单）

| 实验 | 内容 | 目的 |
| --- | --- | --- |
| `malignancy` | EfficientNet-B0（修正标签，3 seeds） | 主模型 |
| `ablation_original_labels` | 同一配置用原始标签训练 | 量化标签质量对 AUC 的影响 |
| `baseline_small_cnn` | 小 CNN from scratch（quick 验证） | 弱基线 |
| `metadata_baseline` | XGBoost（age/sex/localization/dx_type） | 证明影像信息不可替代 |
| `resolution_224` | HAM10000 全分辨率 224×224（修正标签） | 分辨率消融 |
| `external_fitzpatrick` | 主模型 → Fitzpatrick17k atlas 外部验证 | 跨域泛化 + 肤色分层 |

## 6. 复现命令

```bash
# 数据（真实）
.venv/bin/python -m auraderm.cli download && .venv/bin/python -m auraderm.cli verify
# 主实验（3 seeds）
.venv/bin/python -m auraderm.cli train --model-name efficientnet_b0 --epochs 12 --seeds 42,2024,7
# 标签消融
.venv/bin/python -m auraderm.cli ablation-labels --epochs 12 --seeds 42,2024,7
# 元数据基线
.venv/bin/python -m auraderm.cli baseline-metadata
# 外部验证（需 Fitzpatrick 图像已下载）
.venv/bin/python -m auraderm.cli external-eval <run_id>
# 查看实验
.venv/bin/python -m auraderm.cli registry list
```

## 7. 诚实原则

- 不隐藏失败实验（quick/失败 run 保留）；
- 不手工修改指标；README 数字必须与 `experiments/results_summary.csv` 一致；
- 任何新性能声明必须附带完整协议元数据。
