# 数据卡（Data Card）

> 配套：[数据集调研报告](DATASET_RESEARCH.md)｜[实验协议](EXPERIMENTS.md)｜canonical 模型见 [canonical_data_model.md](canonical_data_model.md)

## 1. 真实公开数据（模型训练/评估）

| 数据集 | 版本 | 规模 | 用途 | 许可 | 处置 |
| --- | --- | --- | --- | --- | --- |
| DermaMNIST-C | 2024-06-11 | 10,015 张 28×28，7 类 | 影像风险分层训练/评估 | CC BY-NC 4.0 | 下载脚本+SHA256 |
| Fitzpatrick17k atlas | 2024-08 | 3,887 张（md5 校验） | 外部验证/肤色分层 | 研究用途 | 下载脚本+校验 |
| HAM10000 | 2018-11-02 | 7,818 张 | 分辨率消融 | CC BY-NC 4.0 | 下载脚本 |

校验：`data/manifests/versions.json`（逐文件 SHA256）、`auraderm verify` 全量通过；
Fitzpatrick 图像逐张 md5 与官方元数据匹配（18/3905 URL 失效已记录，见 [DATA_CARD.md](DATA_CARD.md) v1 版细节）。

## 2. 合成数据（平台演示，synthetic=true）

| 表 | 说明 |
| --- | --- |
| customers | 匿名客户主档（含缺失/重复/PII/枚举注入缺陷） |
| appointments | 预约（重复预约/外键孤儿/时间逻辑注入） |
| consultations | 咨询（枚举异常/布尔字符串注入） |
| treatments | 项目（价格区间枚举/孤儿注入） |
| follow_ups | 随访（满意度越界/时间逻辑注入） |
| staff / daily_operations | 辅助表 |

- 生成：`auraderm synth`（固定种子，manifest 含 `synthetic=true` + schema 版本 + 注入配置）；
- 治理后事实层：`data/synthetic/governed/*.parquet`（去重/掩码/枚举/日期/布尔/孤儿修复）；
- **禁止**：合成数据进入真实模型训练/评估；业务指标一律标注为演示数据。

## 3. 派生统计（可公开提交）

- 数据字典（列统计）：`data/dictionaries/*.json`；
- 质量报告快照：`data/governed/quality_reports/*.json`（合成数据）；
- 实验汇总：`experiments/results_summary.csv`（真实实验结果，README 数字与之保持一致）。

## 4. 版本与血缘

- 下载/治理/修复/训练均写审计日志 `data/manifests/audit.jsonl`（输入/输出 SHA256）；
- 版本登记防覆盖：同 (dataset, version) 内容不同拒绝（force 需显式并留审计）；
- 治理 run 快照：`data/governed/quality_runs/*.json`（防覆盖）；问题台账：`data/governed/data_quality_issues.parquet`。
