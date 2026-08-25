# 模型卡（Model Card）

> 配套文档：[数据卡](DATA_CARD.md)｜[实验协议](EXPERIMENTS.md)｜[合规边界](COMPLIANCE.md)

## 1. 模型概况

| 项 | 内容 |
| --- | --- |
| 任务 | 皮肤病变**恶性风险分层**（二分类：恶性 = mel+bcc+akiec；良性 = nv+bkl+df+vasc） |
| 训练数据 | DermaMNIST-C（修正版，2024-06-11，10,015 张 28×28 皮肤镜图像，官方 split） |
| 输入 | 皮肤镜图像（内部统一 resize 224×224 + ImageNet 归一化） |
| 输出 | 恶性概率 p ∈ [0,1] + 风险档位（high ≥0.6 / medium 0.3–0.6 / low <0.3）+ 复核建议 |
| 基线 | 多数类基线、像素逻辑回归、小 CNN（from scratch） |
| 强模型 | EfficientNet-B0（ImageNet 预训练 + MPS 微调，类别加权 BCEWithLogitsLoss） |
| 对照模型 | XGBoost-on-embeddings（可选）、元数据 XGBoost（age/sex/localization/dx_type） |

## 2. 使用边界（必须阅读）

- **这不是诊断系统**：输出仅作医美机构内部"咨询前/术前风险初筛"参考，提示"建议皮肤科会诊"；
- 所有预测必须由具备资质的专业人员复核后才可采取行动；
- 不面向患者输出结论；不生成治疗方案；
- 训练数据为**皮肤镜图像**（28×28 降采样），用于临床照片/手机照片等分布外输入时性能下降（见外部验证结果）；
- 肤色公平性：深肤色（V/VI 型）样本占比低，模型在该人群的性能需要单独审计（见实验）。

## 3. 评估协议摘要（完整见 EXPERIMENTS.md）

- 官方 train/val/test split；val 选优（AUC），**test 每 seed 只评估一次**；
- 每个配置 ≥3 seeds（42/2024/7），报告 mean ± std；
- bootstrap 1000 次 95% CI（固定种子）；
- 指标：ROC-AUC、PR-AUC、F1、Precision、Recall、Accuracy、Brier、ECE；
- 阈值业务分析：最大 F1 操作点、95%/99% 召回操作点；
- 外部验证：Fitzpatrick17k atlas 子集（跨域）+ Fitzpatrick 肤色 1–6 分层；
- 消融：① 修正 vs 原始标签；② 28×28 vs 224×224；③ 元数据-only 基线。

## 4. 结果（以仓库实验登记为准）

> 数字以 `experiments/runs/malignancy/*/summary.json` 与 `experiments/results_summary.csv` 为准；
> README 与实验 JSON 不一致时以 JSON 为准（结果防覆盖设计）。

**主模型（EfficientNet-B0，修正标签，3 seeds × 12 epochs，官方 split）**：

| seed | Test AUC | 95% CI | PR-AUC | F1@0.5 | ECE |
| --- | --- | --- | --- | --- | --- |
| 42 | 0.9497 | [0.9354, 0.9625] | 0.682 | 0.641 | 0.107 |
| 2024 | 0.9555 | [0.9427, 0.9668] | 0.710 | 0.695 | 0.086 |
| 7 | 0.9604 | [0.9483, 0.9710] | — | — | — |
| **mean ± std** | **0.9552 ± 0.0054** | 范围 [0.935, 0.971] | 0.696 | ~0.64–0.69 | ~0.096 |

- 阈值业务分析（seed 42）：最大 F1 操作点阈值 0.64 → F1 0.69（Precision 0.58 / Recall 0.87）；
  0.5 阈值 → 高召回（0.89）低精度（0.50），符合"初筛优先召回"的定位；
- 复现性：同配置 seed 42 重复运行两次结果完全一致（0.9497）。

**对照与消融（全部真实数据）**：

| 实验 | Test AUC | 95% CI | 结论 |
| --- | --- | --- | --- |
| 元数据 XGBoost（clean：age/sex/localization） | 0.8081 | [0.768, 0.844] | 影像信息不可替代（主模型 +0.147） |
| 元数据 XGBoost（full：+dx_type，泄漏风险） | 0.9312 | [0.916, 0.944] | dx_type 与标签泄漏关联（占 91% 重要性），已排除 |
| EfficientNet-B0 原始标签训练（seed 42） | 0.8913 | [0.875, 0.905] | **标签修正（治理）带来 +0.058 AUC** |
| EfficientNet-B0 外部验证（Fitzpatrick17k atlas 临床照片） | 0.5168 | [0.502, 0.531] | 跨域泛化失效：训练域（28×28 皮肤镜）与临床照片域差过大 |

**外部验证（肤色分层）**：全部 Fitzpatrick 肤色分组（I–VI）AUC 均 ≈0.50–0.52、0.5 阈值下 F1=0
（模型对临床照片整体判别力不足）——这是模型适用边界的实证：**模型仅适用于皮肤镜图像域**，
不能直接用于临床照片；任何部署前必须做域适配或重新训练。

## 5. 训练配置（默认）

```
model_name=efficientnet_b0, epochs=12, batch_size=64, lr=1e-3,
weight_decay=1e-4, optimizer=AdamW, scheduler=CosineAnnealing,
loss=BCEWithLogitsLoss(pos_weight=按类别频率), augment=resize224+归一化,
device=mps(Apple M1), seed=42/2024/7
```

## 6. 已知局限

1. 28×28 训练图像丢失纹理/边界细节（分辨率消融量化其影响）；
2. 数据为单一模态（皮肤镜），未覆盖医美门店手机拍摄场景；
3. 类别不平衡通过加权损失处理，但少数类（如 vasc/df）样本极少；
4. 无患者级去重保证（HAM10000 同病灶多图），官方 split 按图像划分（病灶级泄漏审计见实验记录）；
5. 模型未经过临床验证，任何指标都不能解释为临床诊断能力。

## 7. 责任与审计

- 模型产物不可变：checkpoint、配置、数据版本、git commit、评估图件全部登记在实验 run 目录；
- 推理响应携带 `model_id`、`disclaimer` 与风险档位说明；
- 模型更新走实验登记流程，旧模型产物不删除。
