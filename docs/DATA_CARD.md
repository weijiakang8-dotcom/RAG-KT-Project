# 数据卡（Data Card）

> 配套文档：[数据集调研报告](DATASET_RESEARCH.md)｜[实验协议](EXPERIMENTS.md)
> 原则：原始数据不提交仓库；提交下载脚本、SHA256 清单、版本登记、本数据卡。

## 1. DermaMNIST-C（主数据集，真实）

| 项 | 内容 |
| --- | --- |
| 名称 | DermaMNIST-C（修正版 DermaMNIST，含原始版/扩展版对照） |
| 来源 | Nature Scientific Data 2025：*Investigating the Quality of DermaMNIST and Fitzpatrick17k Dermatological Image Datasets*（DOI [10.1038/s41597-025-04382-5](https://doi.org/10.1038/s41597-025-04382-5)） |
| 发布 | 数据：Zenodo [10.5281/zenodo.12739457](https://doi.org/10.5281/zenodo.12739457)（2024-06-11）；代码：GitHub Apache-2.0 |
| 版本 | 2024-06-11（本仓库登记的固定版本） |
| 下载 | `auraderm download`（脚本：`src/auraderm/data/download.py`） |
| 校验 | 逐文件 SHA256 登记于 `data/manifests/versions.json`；`auraderm verify` 全量校验 |
| 规模 | 10,015 张 28×28 RGB 皮肤镜图像；train 8,215 / val 573 / test 1,227（官方 split） |
| 标签 | 7 类：akiec/bcc/bkl/df/mel/nv/vasc；诊断依据 dx_type：histo（病理金标准 5,340）等 |
| 元数据 | lesion_id（7,470 个病灶）、image_id、age（缺失 57）、sex、localization（15 类）、split |
| 恶性定义 | mel + bcc + akiec = 1,954 张（19.5%）；良性 = nv + bkl + df + vasc（80.5%） |
| 已知问题 | ① 原始版存在约 12.5% 图像标签问题（论文结论），本仓库使用**修正版**标签，并保留原始版做标签质量消融；② npz 与 CSV 标签计数存在 ~0.05% 差异（同源不同制品，已记录在治理画像 `data/governed/dermamnist_c/npz_profile.json`）；③ 28×28 分辨率有限（分辨率影响见实验） |
| 许可 | 数据集 CC BY-NC 4.0（非商业）；代码 Apache-2.0；原始 HAM10000 亦为 CC BY-NC 4.0 |
| 再分发 | **不提交任何原始文件**；只提供下载脚本 + 哈希 + 数据卡 |

## 2. Fitzpatrick17k（辅助数据集，真实）

| 项 | 内容 |
| --- | --- |
| 名称 | Fitzpatrick17k（atlas 子集 + 全量元数据） |
| 来源 | CVPR ISIC 2021 论文；官方仓库 [mattgroh/fitzpatrick17k](https://github.com/mattgroh/fitzpatrick17k) |
| 规模 | 元数据 16,577 行（114 病种、9 大类、3 分法、Fitzpatrick 肤色 1–6、QC 标签）；图像源站 dermaamin.com 已暂停服务、Google Drive 不可达，**atlasdermatologico.com.br 子集 3,905 张可下载** |
| 校验 | 图像以官方元数据 md5hash 逐张命名并校验：**3,887 张校验通过，18 张（0.46%）URL 失效**（记录于下载日志 `data/raw/fitzpatrick17k_atlas/download_log.csv`） |
| 用途 | 跨域外部验证（皮肤镜→临床照片）、肤色分层公平性、多源数据治理演示 |
| 许可 | 研究用途，禁止再分发；**不提交任何图像** |

## 3. HAM10000（分辨率消融数据源，真实）

| 项 | 内容 |
| --- | --- |
| 来源 | Nature Scientific Data 2018；官方 [Dataverse](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T)（本仓库使用 HF 镜像 Nagabu/HAM10000，7,818 张内嵌全分辨率图像） |
| 用途 | 与 DermaMNIST-C 修正标签按 image_id 关联，做 28×28 vs 224×224 分辨率消融 |
| 许可 | CC BY-NC 4.0；不提交原始文件 |

## 4. 合成数据（演示专用）

| 项 | 内容 |
| --- | --- |
| 名称 | Aura Clinic 晨曦医美（虚构机构）经营数据 |
| 内容 | patients / consultations / procedures / followups / daily_operations 五张表 |
| 注入缺陷 | 缺失（电话 4%、年龄 6%）、重复患者、PII（电话/邮箱混入备注）、金额字符串化/异常值、满意度越界、日期格式 4 种混用、项目名称变体、驼峰列名 |
| 标记 | 每张表与 manifest 均含 `synthetic=true`；README/UI/报告中全程标注"演示数据" |
| 用途 | 数据治理/工作台/UI/CI 演示；**严禁进入模型训练与评估** |
| 复现 | 固定种子（默认 42），`auraderm synth` 确定性生成 |

## 5. 数据血缘与审计

- 每次下载/治理/修复/训练均写入 `data/manifests/audit.jsonl`（时间、动作、数据集、版本、输入/输出 SHA256、配置）；
- 治理产物 parquet 带 `.profile.json`（行数/列/哈希/生成时间）；
- 质量报告历史 append-only：`data/governed/quality_reports.parquet`（同 report_id 拒绝覆盖）；
- 版本登记防覆盖：同 (dataset, version) 内容不同时拒绝（force 需显式并留审计）。
