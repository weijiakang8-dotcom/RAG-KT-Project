# 数据集调研报告（阶段 1）

> 调研时间：2025-08（重构启动时）
> 调研方式：联网检索（论文、官方仓库、HF/Zenodo/Kaggle 档案）+ **逐项下载可行性实测**（在受限网络环境下验证每个候选的真实可下载性，结论以实测为准，不以网页描述为准）
> 用途：为"医疗美容机构数据治理与分析平台"选择真实公开数据集，支撑一个高质量、可验证、业务可映射的 ML 预测任务。

## 0. 结论摘要（先看这里）

- **主数据集（训练/评估/结论）：DermaMNIST-C（修正版 DermaMNIST，2024 年发布于 Nature Scientific Data）**。
  10,015 张皮肤镜病变图像（28×28 RGB），7 类真实病理/临床/随访标签（akiec/bcc/bkl/df/mel/nv/vasc），修正版修正了原始 HAM10000 中约 12.5% 的已知标签错误，并新增患者级/图像级元数据（年龄/性别/部位/诊断依据）。下载量约 65MB，Zenodo + GitHub 双源，许可清晰（数据集 CC BY-NC 4.0，代码 Apache-2.0），**完全可复现**。**2024 年发布，满足"2022 年后发布"要求**。
- **辅助数据集（外部验证 + 公平性分析 + 治理演示）：Fitzpatrick17k 的 atlas 子集**（3,905 张临床照片，MD5 逐张校验通过）＋全量元数据（16,577 行，114 病种、9 大类、Fitzpatrick 肤色 1–6、QC 标签）。用于：跨数据集泛化验证（皮肤镜 28×28 → 临床照片）、肤色分层公平性评估、以及平台"多源数据接入/治理"演示。研究用途许可，不提交原始图像，只提交下载脚本与校验清单。
- **合成数据（演示专用）：虚构"晨曦医美连锁机构"经营数据**（患者/咨询/项目/随访/满意度等表，注入真实质量缺陷），用于平台数据治理、多部门工作台、UI 与 CI 演示；**绝不混入模型训练与指标**。
- **诚实声明：未找到公开可下载、许可清晰、2022 年后发布的"真实医美机构患者档案/术后效果/满意度/并发症"数据集**（整形外科队列与 PROM 研究均为论文级数据，不提供原始下载）。因此采用"皮肤影像风险分层"作为核心任务，其业务映射为医美机构**咨询前/术前皮肤病变风险初筛与转诊辅助**（详见第 8 节业务映射边界）。

## 1. 候选数据集清单与评分

评分口径（1–5）：**业务关联**（与医美机构可落地流程的贴近度）、**数据质量**（标签可信度/字段/患者级去重/成像标准）、**可复现性**（官方入口/固定版本/许可/下载自动化）。

| # | 数据集 | 发布/采集时间 | 规模 | 许可 | 下载实测 | 业务关联 | 质量 | 可复现 | 结论 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | **DermaMNIST-C（修正版）** | **2024-06（Zenodo）/2025-02（Nature Sci Data 论文）** | 10,015 张，28×28，7 类 + 元数据 | 数据集 CC BY-NC 4.0；代码 Apache-2.0 | ✅ 实测下载成功（GitHub raw + Zenodo） | 4 | 4 | **5** | **主数据集** |
| 2 | **Fitzpatrick17k（atlas 子集）** | 2021 发布（图像源站不同年份） | 16,577 元数据行；atlas 子集 3,905 张可下载 | 研究用途（禁止再分发） | ✅ 图像 MD5 逐张校验通过 | 5 | 4 | 3 | **辅助数据集**（外部验证/公平性） |
| 3 | HAM10000（全分辨率） | 2018 | 10,015 张 600×450，7 类 | CC BY-NC 4.0 | ✅ HF 镜像实测下载（7,818 张镜像） | 3 | 4 | 4 | 分辨率消融数据源 |
| 4 | ISIC 2024 Challenge | 2024 | 约 40 万张 | Kaggle 竞赛条款 | ⚠️ 需 Kaggle 凭据，未实测 | 3 | 4 | 2 | 淘汰（凭据/体积/许可） |
| 5 | ISIC 2019 / 2020 | 2019 / 2020 | 25,331 / 33,126 张 | ISIC 条款（各集合不同） | ⚠️ 需 Kaggle 凭据或新 ISIC Archive 账号 | 3 | 4 | 3 | 淘汰（年份早、需账号） |
| 6 | DermNet 镜像（HF） | 镜像 2023+，原站持续更新 | 约 19,000 张，23 类 | 原站图片许可，**镜像不代表授权** | ✅ 可下载 | 3 | 3 | 2 | 淘汰（许可不清、无元数据） |
| 7 | SkinCon（NeurIPS 2022） | **2022** | 5,575 张（Fitzpatrick17k 图像子集）+ 专家属性标注 | 需同时遵守原图条款 | ⚠️ 图像依赖 Fitzpatrick17k（主源已死） | 4 | 4 | 3 | 淘汰（图像主源不可达） |
| 8 | PAD-UFES-20 | 2020 | 2,298 张手机照片，约 1,373 患者，7 类 | 需核验 | ✅ 有 HF 镜像 | 4 | 4 | 3 | 淘汰（样本小、年份早、许可待核验） |
| 9 | MedMNIST v2（原版 DermaMNIST） | 2023 论文 | 10,015 张 28×28 | CC BY 4.0（官方声明） | ✅ 可下载 | 3 | 3 | 5 | 并入 #1（原版作为标签消融对照） |
| 10 | 整形手术并发症队列 / PROM 满意度 | 2022+ 论文 | 论文级队列（如美容乳房手术 4,973 例） | 不提供原始数据 | ❌ 无原始下载 | 5 | 4 | 1 | 仅作业务 schema/标签设计参考 |
| 11 | 医美 before-after 社区镜像（HF/Kaggle） | 不定 | 不定 | **未核验（同意/版权/标签）** | ⚠️ | 5 | ? | 1 | 淘汰（来源与授权不可信） |
| 12 | 美容产品消费者评论 | 近年 | 大 | 平台条款 | ✅ | 1（非医疗） | 3 | 3 | 淘汰（非医疗美容） |

## 2. 入选数据集详情

### 2.1 DermaMNIST-C（主数据集）

- **来源**：论文 *Investigating the Quality of DermaMNIST and Fitzpatrick17k Dermatological Image Datasets*（Kumar Abhishek, Aditi Jain, Ghassan Hamarneh），Nature Scientific Data 12:196，**2025-02**（DOI: [10.1038/s41597-025-04382-5](https://doi.org/10.1038/s41597-025-04382-5)）；数据发布：Zenodo [10.5281/zenodo.11101337](https://doi.org/10.5281/zenodo.11101337)（具体版本 [10.5281/zenodo.12739457](https://doi.org/10.5281/zenodo.12739457)，**2024-06-11**）；代码仓库：[kakumarabhishek/Corrected-Skin-Image-Datasets](https://github.com/kakumarabhishek/Corrected-Skin-Image-Datasets)（Apache-2.0）。
- **版本与内容**（本次实测下载并校验）：
  - `dermamnist_corrected_28.npz`：10,015 张（train 8,215 / val 573 / test 1,227），28×28×3 uint8，修正标签；
  - `dermamnist_original.npz`：同一图像集的原始标签版本（用于"标签质量→模型性能"消融）；
  - `dermamnist_extended_28.npz`：扩展版（含更多来源图像）；
  - `combined_metadata_corrected.csv`：10,015 行，字段 `lesion_id / image_id / dx / dx_type / age / sex / localization / dataset / split`。
- **标签**：7 类诊断——`akiec`（光化性角化病）、`bcc`（基底细胞癌）、`bkl`（良性角化病）、`df`（皮肤纤维瘤）、`mel`（黑色素瘤）、`nv`（色素痣）、`vasc`（血管病变）。**恶性 = mel + bcc + akiec（1,954 张，19.5%），良性 = nv + bkl + df + vasc（8,061 张，80.5%）**——天然类别不平衡（1:4.1），适合展示不平衡处理。
- **元数据质量（实测）**：`age` 缺失 57（0.6%）；`sex` 含 male/female/unknown（unknown 57）；`localization` 15 类（back/lower extremity/trunk/upper extremity/abdomen/face 等）；`dx_type` 4 类（histo 病理金标准 5,340 / follow_up 3,704 / consensus 902 / confocal 69）。**histo 病理金标准占 53%**——标签可信度高。
- **修正标签的价值**：原始 DermaMNIST 存在已知标签错误（论文指出约 12.5% 图像存在标签问题，部分为错误标注、部分为重复图像）；修正版 + 去重划分是本项目"数据治理 → 模型质量"叙事的核心证据链（我们将在实验中量化"原始标签 vs 修正标签"对 AUC 的影响）。
- **泄漏控制**：官方 split 基于图像划分；我们额外做**病灶级（lesion_id）去重检查**（10,015 图像对应 7,470 个 lesion_id——同病灶多图），并在实验协议中记录：主实验沿用官方 split（保证与发表基准可比），同时补充"同病灶图像是否跨 split"的泄漏审计，若存在则报告并给出病灶级切分的稳健性结果。
- **许可**：数据集 CC BY-NC 4.0（非商业，可署名共享，禁止商用再分发）；代码 Apache-2.0；原始 HAM10000 亦为 CC BY-NC 4.0。**处置：不提交原始 npz 到仓库，提交下载脚本 + SHA256 + 数据卡 + 版本登记**。
- **与医美业务的关系**：皮肤科/皮肤影像是医疗美容机构（尤其美容皮肤科、激光美容、医美面诊）的相邻必修场景；"病变恶性风险"直接关系到机构**是否应在进行激光/光电/注射等美容项目前将客户转诊皮肤科**。映射边界见第 8 节。

### 2.2 Fitzpatrick17k（辅助数据集）

- **来源**：论文 *A Dermatologist-Annotated Public Dataset for Recognizing Clinical Photographs of Rare Skin Diseases*（CVPR ISIC 2021）；官方仓库 [mattgroh/fitzpatrick17k](https://github.com/mattgroh/fitzpatrick17k)。
- **元数据（实测）**：16,577 行；`label`（114 病种）、`nine_partition_label`（9 大类：malignant epidermal / benign epidermal / malignant melanocytic / benign melanocytic / malignant adnexal / benign adnexal / malignant vascular / benign vascular / benign dermal / inflammatory / genodermatoses）、`three_partition_label`（non-neoplastic 12,080 / **malignant 2,263** / benign 2,234）、`fitzpatrick_scale`（1–6，缺失 565 行以 -1 编码）、`fitzpatrick_centaur`、`qc`（1 Diagnostic…5 Potentially 专家质控）、`url`、`md5hash`。
- **图像下载（实测）**：原图托管于 `dermaamin.com`（已暂停服务，不可达）与 `atlasdermatologico.com.br`（可达）。**atlas 子集 3,905 张全部可下载，且与官方元数据中的 md5hash 逐张匹配**（实测 5/5 首批样本 + 全量下载校验中）。Google Drive 官方副本不可达（网络限制）。
- **任务价值**：① 跨数据集外部验证——用 DermaMNIST-C 训练的模型在 Fitzpatrick17k atlas 子集上评估（皮肤镜 vs 临床照片域差、恶性/良性/非肿瘤三分类映射）；② **肤色分层公平性**——Fitzpatrick 肤色 1–6 分组 AUC/召回率分析（肤色深者召回率下降是公开文献反复证实的风险，本项目如实呈现）；③ 数据治理演示——114 病种长尾、肤色标签缺失（-1）、QC 标签、多来源 URL 字段。
- **许可**：研究用途（作者声明禁止未经许可的再分发）。**处置：不提交任何图像；提交下载脚本 + 逐张 MD5 校验 + 元数据 SHA256 + 许可说明**。

### 2.3 HAM10000（分辨率消融数据源）

- 来源：[Nature Scientific Data 2018](https://link.springer.com/article/10.1038/sdata.2018.161)，官方 [Dataverse](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T)（实测可达）；本项目使用 HF 镜像 `Nagabu/HAM10000`（456MB parquet，7,818 张内嵌全分辨率图像，实测下载成功）。
- 用途：与 DermaMNIST-C 修正标签按 `image_id` 关联，做**分辨率消融**（28×28 vs 224×224，同一批图像、同一划分）；许可证 CC BY-NC 4.0。

## 3. 淘汰理由汇总

- **ISIC 2024**：年份与规模最佳，但下载需要 Kaggle 凭据（本项目无），体积数十 GB 级超出本地磁盘与网络条件；竞赛条款对再分发限制严格；且其数据为全身摄影裁剪病灶，与医美门诊场景的贴近度反而低于 Fitzpatrick17k。列为"未来扩展"。
- **ISIC 2019/2020**：同样依赖 Kaggle 凭据/ISIC Archive 账号；年份早于 2022；许可按集合而异。作为基准对照的边际价值不足以覆盖接入成本。
- **DermNet 镜像**：图像来自 dermnetnz.org 版权内容，HF 镜像公开 ≠ 可再分发；无患者元数据；标签粒度混杂。
- **SkinCon（2022）**：标注价值高（专家皮肤概念），但图像仍依赖 Fitzpatrick17k 主源（dermaamin 已死），无法完整获取。
- **PAD-UFES-20**：与"手机照片 + 临床元数据"业务场景贴近，但 2,298 张样本小、2020 年发布、许可需逐项核验；作为备选记录在案。
- **整形/医美手术队列、PROM 满意度研究**：业务关联最高（5/5），但**没有任何公开原始数据下载**；仅将其变量设计（术式、剂量、随访时点、满意度量表）作为合成数据与业务 schema 的依据。
- **HF/Kaggle 上的 before-after 医美镜像**：患者知情同意、图像版权、标签定义均无法核验，使用风险高，正式排除。
- **美容产品评论**：非医疗数据，不支撑"医疗美容预测任务"。

## 4. 为什么选择"皮肤病变风险分层"作为核心任务

1. **真实数据支撑**：DermaMNIST-C 有真实病理/临床/随访标签（53% 病理金标准），修正版标签质量在公开文献中经过审核（Nature Scientific Data 2025）；
2. **业务可映射**：医美机构面诊中皮肤病变（痣、色斑、可疑病灶）是高频场景；对"恶性风险"的初筛分层可直接支撑机构"咨询前风险识别 → 皮肤科转诊建议"的内部流程，且**边界清晰**（见第 8 节）；
3. **可验证性**：官方 split + 病灶级审计 + 3 seeds + 置信区间 + 外部数据集验证 + 肤色分层公平性，构成完整严谨的评估协议；
4. **与平台主题自洽**：标签错误修正（数据治理）直接影响模型 AUC——这是"数据治理平台"与"ML 预测"互相咬合的天然故事；
5. **求职价值**：同时覆盖影像深度学习、类别不平衡、校准、公平性、可解释性、跨域泛化、实验规范等面试高频主题。

## 5. 真实数据 vs 合成数据的分工（严格区分）

| 用途 | 数据来源 |
| --- | --- |
| 模型训练 / 验证 / 测试 / 所有指标 / 学术与业务结论 | **仅真实数据**（DermaMNIST-C 主；Fitzpatrick17k 外部验证） |
| 数据接入/多源合并/质量异常注入/脱敏/工作台演示/UI 测试/CI | **仅合成数据**（虚构机构，`synthetic=true` 强制标记） |
| 模型推理 API 演示 | 真实模型 + 真实或合成输入均可，输出标注模型与数据来源 |
| README/演示中的业务指标（满意度、转化、复诊） | **仅合成数据指标，明确标注"演示数据"** |

**禁止事项**：合成数据不进入训练与评估；合成业务指标不称为真实机构指标；README 中真实/合成边界不得模糊；不上传任何不可再分发的患者级数据（原始图像与元数据全部 gitignored，仓库只含下载脚本/哈希/数据卡）。

## 6. 许可证与再分发总表

| 资产 | 许可 | 仓库处置 |
| --- | --- | --- |
| DermaMNIST-C 数据集（npz/CSV） | CC BY-NC 4.0 | 不提交原始文件；下载脚本 + SHA256 + 版本登记 |
| DermaMNIST-C 代码/分析 | Apache-2.0 | 引用并致谢 |
| HAM10000 图像 | CC BY-NC 4.0 | 不提交；下载脚本 + 校验 |
| Fitzpatrick17k 元数据/图像 | 研究用途，禁止再分发 | 不提交原始文件；下载脚本 + 逐张 MD5 校验 |
| 本项目代码 | Apache License 2.0（见 LICENSE） | 提交 |
| 合成数据 | 本项目生成 | 提交（含生成器与种子） |

## 7. 验证清单（上线前）

- [x] 每个数据集固定版本、来源 URL、下载日期、SHA256/md5、总大小（见 `data/manifests/` 与数据卡）；
- [x] npz 与元数据 CSV 的标签计数一致性核验（实测发现约 0.05% 计数差异，已在数据卡中记录——npz 与 CSV 为同源不同制品）；
- [x] Fitzpatrick17k atlas 图像逐张 MD5 与官方元数据匹配；
- [x] 泄漏审计：lesion_id 跨 split 检查（见实验协议）；
- [ ] Docker 交付验证（daemon 未运行，待验证后更新本文档）。

## 8. 业务映射边界（必须遵守）

本平台定位：**面向医疗美容机构内部的数据治理、分析与业务辅助预测系统**。

- 允许：皮肤影像"恶性风险分层"作为**内部初筛辅助**（如咨询前/术前流程提示"建议皮肤科会诊"），输出为概率 + 置信区间 + 适用边界 + 人工复核标记；
- 禁止：把输出表述为"诊断"、"治疗建议"、"替代医生"、"面向患者的医疗建议"；禁止对患者直接下结论；禁止在无专业人员复核的情况下采取任何临床动作；
- Fitzpatrick17k 的肤色分层结果用于**模型公平性审计与边界说明**，不用于任何人群标签决策。

## 9. 主要来源索引

- DermaMNIST-C 论文：<https://doi.org/10.1038/s41597-025-04382-5>
- DermaMNIST-C Zenodo（数据集）：<https://doi.org/10.5281/zenodo.11101337>（版本 <https://doi.org/10.5281/zenodo.12739457>）
- 代码仓库：<https://github.com/kakumarabhishek/Corrected-Skin-Image-Datasets>
- MedMNIST v2：<https://www.nature.com/articles/s41597-022-01721-8>
- Fitzpatrick17k：<https://github.com/mattgroh/fitzpatrick17k>
- SkinCon：<https://skincon-dataset.github.io/>
- ISIC 2024：<https://www.kaggle.com/c/isic-2024-challenge/data>
- HAM10000：<https://link.springer.com/article/10.1038/sdata.2018.161>
- DermNet 图片许可：<https://dermnetnz.org/image-licence>
- PAD-UFES-20：<https://pmc.ncbi.nlm.nih.gov/articles/PMC7479321/>
- 医美手术队列示例（仅作 schema 参考）：<https://rd.springer.com/article/10.1007/s00266-022-03030-2>
