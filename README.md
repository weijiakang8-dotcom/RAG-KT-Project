# AuraDerm 🩺 医美机构数据治理与分析平台

> **A medical-aesthetics data governance & analytics platform with an honest, reproducible skin-lesion risk-stratification model.**
> 面向医疗美容机构内部的数据接入、治理、质量监控、经营分析与机器学习辅助决策的**平台原型**——
> 先把数据管好、把问题找出来，再把预测做成可验证、可解释、诚实的辅助工具。
> **不是诊断系统，不替代医生，不直接向患者提供诊断或治疗建议。**

![CI](https://img.shields.io/github/actions/workflow/status/weijiakang8-dotcom/AuraDerm/ci.yml?branch=main)
![License](https://img.shields.io/badge/license-Apache--2.0-blue)
![Python](https://img.shields.io/badge/python-3.10--3.12-blue)
![Tests](https://img.shields.io/badge/tests-96%20passed-brightgreen)
![Real Data](https://img.shields.io/badge/real%20data-DermaMNIST--C%202024-blue)
![Synthetic](https://img.shields.io/badge/demo%20data-synthetic%2C%20clearly%20marked-orange)

> ⚠️ **医疗安全声明**：本平台是**医美机构内部的数据治理与业务辅助工具**，不是医疗诊断系统。预测输出不构成诊断或治疗建议，需专业人员复核；演示数据为合成数据（synthetic=true）。详见 [docs/COMPLIANCE.md](docs/COMPLIANCE.md)。

---

## 目录

1. [一句话定位与业务背景](#1-一句话定位与业务背景)
2. [解决的问题与目标用户](#2-解决的问题与目标用户)
3. [平台架构与数据流](#3-平台架构与数据流)
4. [六角色工作台](#4-六角色工作台)
5. [数据治理闭环](#5-数据治理闭环)
6. [业务指标（合成演示）](#6-业务指标合成演示)
7. [技术栈与选型理由](#7-技术栈与选型理由)
8. [数据集与许可](#8-数据集与许可)
9. [真实数据 / 合成数据边界](#9-真实数据--合成数据边界)
10. [机器学习案例](#10-机器学习案例)
11. [数据质量指标（治理闭环）](#11-数据质量指标治理闭环)
12. [业务价值](#12-业务价值)
13. [快速开始（本地）](#13-快速开始本地)
14. [API 示例](#14-api-示例)
15. [测试 / 复现 / CI](#15-测试--复现--ci)
16. [Docker 与公网 Demo](#16-docker-与公网-demo)
17. [医疗安全边界](#17-医疗安全边界)
18. [失败、限制与未验证项](#18-失败限制与未验证项)
19. [未来计划](#19-未来计划)
20. [原 RAG-KT 迁移说明](#20-原-rag-kt-迁移说明)
21. [文档索引](#21-文档索引)


## 1. 一句话定位与业务背景

**AuraDerm** 为医疗美容机构提供"统一数据治理底座 + 六角色化工作台 + 一个真实影像验证案例 + 一个合成业务演示任务 + 多个轻量分析模块"。

医美机构的现实痛点：

- 客户/项目/回访数据分散在 CRM、Excel、门店系统中，**字段不规范、质量无人审计**；
- 经营分析依赖人工报表，**决策滞后**；
- 面诊中皮肤病变（痣、色斑、可疑病灶）高频出现，**缺乏结构化的风险初筛与转诊辅助**；
- 数据"进得来"却"管不好、用不起来"。

AuraDerm 用一条**确定性、可复现、可审计**的流水线解决以上问题：
**数据接入 → 标准化 → 质量检测 → 治理与修复 → 版本与血缘 → 指标分析 → 预测 → 解释 → 角色化工作台 → 报告导出**，
并在同一平台上提供**真实公开数据训练、严格评估**的皮肤病变恶性风险分层案例（域内验证，非诊断）。

## 2. 解决的问题与目标用户

| 角色 | 解决的问题 |
| --- | --- |
| 管理者 | 经营指标总览、数据质量趋势、模型健康度、预测名单 |
| 运营/数据人员 | 数据接入、质量报告、问题台账与修复闭环、字典、血缘审计 |
| 咨询师/客服 | 合成客户跟进、转化概率与跟进建议（仅合成演示） |
| 医生/专业人员 | 皮肤病变风险初筛（概率 + 复核建议）、模型评估、Grad-CAM |
| 技术人员 | 数据版本、实验登记、API 状态、schema、审计日志 |

## 3. 平台架构与数据流

> 截图在本地运行后生成（`auraderm dashboard`）；README 不占位假截图。
> 架构设计见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)、[docs/product_requirements.md](docs/product_requirements.md)。

```mermaid
flowchart TB
    subgraph Sources["数据源"]
        A1["DermaMNIST-C 2024（真实）"] --> D
        A2["Fitzpatrick17k atlas（真实）"] --> D
        B1["Aura Clinic 合成数据（synthetic=true）"] --> D
    end
    subgraph D["数据层"]
        DL["下载 + SHA256/md5 校验 + 版本登记"] --> GP["治理引擎 v2<br/>11 类检测 + 三级状态 + 评分/台账/血缘"]
        GP --> PA["canonical 事实层 Parquet + DuckDB"]
    end
    subgraph ML["机器学习层"]
        T["影像风险分层（真实数据）"] --> E["评估：CI/校准/阈值/外部验证/错误分析"]
        C["转化预测（合成演示）"] --> R["实验登记（防覆盖）"]
    end
    subgraph S["服务层"]
        API["FastAPI v2（治理/分析/预测/解释/模型卡）"] & UI["Streamlit 六角色工作台"] & LLM["LLM Provider（模板/OpenAI，可降级）"]
    end
    PA --> API & UI
    E --> R
    C --> R
    R --> API
    ML --> API
```
    PA --> API & UI
    R --> API
    ML --> API
```

数据流与目录结构详见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

## 4. 六角色工作台

> 实现：Streamlit 单应用多角色入口（**演示级 RBAC：登录后进入对应角色页面**）
> 详见 [docs/role_workflows.md](docs/role_workflows.md)

**演示账号（密码统一 `demo123`）**：`admin`（总览/全员）、`manager`（管理者）、`ops`（运营/数据）、
`consultant`（咨询师/客服）、`doctor`（医生/专业）、`tech`（技术/IT）。
切换角色需登出后重新登录（演示登录非生产安全机制，见 [docs/limitations.md](docs/limitations.md)）。

| 角色入口 | 页面 | 数据性质 |
| --- | --- | --- |
| 总览 Dashboard | 平台总览/治理/指标/系统状态 | 合成 + 真实摘要 |
| 数据/运营工作台 | 接入与字典、治理、前后对比、问题台账 | 合成 |
| 管理者工作台 | 业务指标、生命周期、趋势、预测名单 | 合成（标注） |
| 客服/咨询师工作台 | 合成客户跟进（转化概率 + 跟进建议） | **仅合成客户** |
| 医疗专业人员工作台 | 影像风险分层、模型评估、Grad-CAM | 真实模型 |
| 技术/IT 工作台 | 系统状态、Schema、实验登记、审计 | 系统 |

## 5. 数据治理闭环

> 详见 [docs/data_governance.md](docs/data_governance.md)

```
原始表 → 质量检测（11 类）→ 三级状态（passed/warning/failed）→ 评分（0-100）
→ 问题台账（data_quality_issues）→ 修复（确定性）→ 再评分 → 前后对比 → 血缘审计
```

- 检测：缺失/重复/主键/外键孤儿/类型/枚举/日期/时间逻辑/异常值/PII/命名；
- canonical 数据模型 v2.0.0（6 实体，主外键/枚举/脱敏，见 [docs/canonical_data_model.md](docs/canonical_data_model.md)）；
- 示例（合成数据 seed 42）：consultations 32.6 → **100**，appointments 53.5 → **100**，customers 66.8 → 99.5；
- 全部确定性实现，**零 LLM 依赖**。

### 5.1 接入你自己的真实数据（医美企业入口）

平台不是只有合成演示——支持直接导入机构真实业务数据（CSV/Excel/JSON/Parquet），
自动完成：**解析 → Schema 推断 → 字段自动映射到标准模型（支持中文列名）→ 本地入库 → 数据体检 → 字典**。

```bash
# CLI 接入（中文列名自动映射）
auraderm ingest 客户导出.csv --entity customers --name 我的客户表
auraderm uploads          # 查看已接入数据

# 或使用 API / 界面
#   POST /api/ingest/preview   上传 → 返回 schema 与映射建议
#   POST /api/ingest/confirm   确认映射 → 落盘接入
#   GET  /api/ingest/datasets  已接入列表
#   工作台「运营/数据人员 → 数据接入」三步向导
```

**数据边界与隐私**：
- 上传数据标记 `source=user.uploaded, synthetic=false`，与合成演示数据严格隔离（`data/uploads/`）；
- 数据**仅保存在本机**，不进 git、不发送任何外部服务；
- 接入后即可运行数据体检（示例：真实脏数据健康分 26.4/100，问题清单含缺失/异常年龄/枚举/日期/PII）；
- 建议上传前脱敏；平台不承诺自动识别数据归属。

## 6. 业务指标（合成演示）

| 指标 | 公式 | 数据源 |
| --- | --- | --- |
| 到诊率 | arrived / 总预约 | appointments |
| 爽约率 | noshow / 总预约 | appointments |
| 咨询转化率 | converted / 总咨询 | consultations |
| 复诊率 | revisit / 总随访 | follow_ups |
| 满意度均值 | mean(1–5) | follow_ups |
| 客户生命周期 | 客户→咨询→转化→治疗→复诊漏斗 | 四表关联 |

> 以上为"平台可支持的业务分析指标示例"，数据为合成（synthetic=true），不代表真实机构经营结果。

## 7. 技术栈与选型理由

| 组件 | 选择 | 为什么 |
| --- | --- | --- |
| 语言/包管理 | Python 3.12 + uv | 生态成熟、锁文件可复现、Mac 原生 |
| 数据处理 | Polars + DuckDB + Parquet | GB 级单机性能、SQL 直查、零服务器、现代数据工程体验 |
| Schema/质量 | Pandera + 自研声明式规则引擎 | 契约校验 + 可解释的业务规则与评分 |
| ML | scikit-learn + XGBoost + PyTorch/torchvision(EfficientNet-B0) | 基线/表格/影像全覆盖，MPS 本地可训 |
| 服务 | FastAPI + uvicorn | 类型安全、OpenAPI 自动文档、测试友好 |
| 界面 | Streamlit（角色化多页面） | 单一 Python 栈、零构建链、本地优先；API 层保持前后端可分离 |
| 实验追踪 | 自研 JSONL 登记（SHA256 + 防覆盖） | 规模匹配、可审计；不引入 MLflow 的服务器与复杂度 |
| 编排 | Typer CLI + Makefile | 规模匹配；不引入 Airflow/Prefect 的调度负担 |
| LLM | httpx OpenAI-compatible 客户端 | 无 SDK 依赖、任意兼容端点、模板降级 |
| 交付 | GitHub Actions + Docker Compose | CI 覆盖 lint/test/smoke；Docker 为交付形态 |

**明确不引入**：PostgreSQL、Kafka、K8s、Spark、Airflow/Prefect、MLflow、RAG/向量库——规模不匹配或收益不足以覆盖复杂度（完整对比与淘汰理由见 [docs/TECH_STACK.md](docs/TECH_STACK.md)）。

## 8. 数据集与许可

| 数据集 | 类型 | 规模 | 用途 | 许可 | 仓库处置 |
| --- | --- | --- | --- | --- | --- |
| DermaMNIST-C（2024，Nature Scientific Data） | 真实 | 10,015 张皮肤镜图像，7 类 | **模型训练/评估** | CC BY-NC 4.0（数据）/ Apache-2.0（代码） | 不提交原始文件；下载脚本 + SHA256 |
| Fitzpatrick17k atlas 子集 | 真实 | 3,905 张临床照片 + 16,577 行元数据 | 外部验证、肤色公平性、多源治理演示 | 研究用途，禁止再分发 | 不提交原始文件；逐张 md5 校验 |
| HAM10000（全分辨率） | 真实 | 7,818 张 | 分辨率消融 | CC BY-NC 4.0 | 不提交原始文件 |
| Aura Clinic 演示数据 | **合成** | 5 张业务表 | 工作台/治理/UI/CI 演示 | 本项目生成 | 提交（生成器 + 种子） |

数据集调研过程、候选评分与淘汰理由：**[docs/DATASET_RESEARCH.md](docs/DATASET_RESEARCH.md)**；
数据细节与校验记录：[docs/DATA_CARD.md](docs/DATA_CARD.md)。

## 9. 真实数据 / 合成数据边界

- 模型训练、验证、测试、所有指标与结论：**仅真实公开数据**；
- 工作台业务指标（满意度/转化/收入等）：**仅合成演示数据**，全程标注 `synthetic=true`；
- 业务预测模型（转化预测）：**合成演示**（AUC≈0.48 属预期——合成目标为随机注入，无真实信号）；
- 合成数据**严禁**进入真实模型训练与评估；README/UI/API 中真实与合成边界始终明确；
- 原始真实数据不提交仓库（许可证约束），提供下载脚本、SHA256、数据卡。

## 9.1 大模型能力（LLM / RAG / Agent / 微调）

| 能力 | 状态（如实） | 证据 |
| --- | --- | --- |
| 指令数据构造 | ✅ 完成 | 96 条/5 类任务，确定性答案，可复现（docs/llm_finetune.md） |
| 领域评测体系 | ✅ 完成 | 数字一致性/忠实度/幻觉标记；API 模型 100%/100%/0 幻觉（docs/llm_evaluation.md） |
| LoRA 微调 | ✅ 完成 | Qwen2.5-0.5B，36 steps，adapter + manifest + loss 曲线（16.8MB） |
| 微调三线评测 | ✅ 完成 | 基座/LoRA/API 对比：**LoRA 未超过基座**（0.5B 能力上限，有效实验结论） |
| RAG 混合检索 | ✅ 完成 | BM25 + TF-IDF 向量 + RRF + 确定性重排；55 题评测 **hit@5 85.5%**、延迟 3ms（docs/rag_architecture.md） |
| LangGraph Agent | ✅ 完成 | 客户跟进 Agent：8 白名单只读工具 + 规划/反思/人工审核 + trace（docs/agent_architecture.md） |
| 可观测性 | ✅ 完成 | Langfuse 本地部署（127.0.0.1:3010，凭据未配置→本地 JSONL 双通道）（docs/observability.md） |
| 推理评测 | ✅ 完成 | base vs LoRA 延迟/内存/大小（docs/llm_inference.md） |
| MLX 4bit 量化 | ✅ 完成 | Qwen2.5-0.5B 942→276MB（-71%）+ OpenAI 兼容服务（127.0.0.1:8090） |
| vLLM 部署 | ❌ 未实施 | 不支持 MPS；以 MLX server 为等价替代（如实标注） |
| transformer 检索增强 | ✅ 完成 | bge-small-zh embedding + bge-reranker：hit@5 **92.7%**（vs TF-IDF 85.5%）（docs/rag_architecture.md） |
| Langfuse 数据接入 | ✅ 已接入 | 凭据已配置；trace 真实写入 ClickHouse 验证通过（docs/langfuse_quickstart.md） |

## 10. 机器学习案例

### 7.1 影像风险分层（真实数据，域内验证案例）

**任务**：皮肤病变恶性风险分层（二分类）。恶性 = mel（黑色素瘤）+ bcc（基底细胞癌）+ akiec（光化性角化病）；其余为良性。

**结果（以 `experiments/results_summary.csv` 为唯一权威，README 数字与其一致）**：

| 模型 | 数据 | Test AUC | PR-AUC | ECE | 95% CI |
| --- | --- | --- | --- | --- | --- |
| 多数类基线 | 真实 | 0.500（参考） | — | — | — |
| 元数据 XGBoost（clean，无泄漏特征） | 真实（age/sex/localization） | 0.8081 | 0.372 | — | [0.768, 0.844] |
| 元数据 XGBoost（full，含 dx_type） | 真实（+dx_type，**有泄漏风险**） | 0.9312 | 0.539 | — | [0.916, 0.944] |
| 小 CNN（from scratch，quick 冒烟） | 真实（单 seed） | 0.7947 | 0.24 | 0.15 | [0.768, 0.821] |
| **EfficientNet-B0（主模型，3 seeds）** | 真实（修正标签） | **0.9552 ± 0.0054** | 0.696 | 0.096 | [0.935, 0.971] |
| EfficientNet-B0（原始标签消融，3 seeds） | 真实（原始标签） | 0.8935 ± 0.0040 | — | — | [0.875, 0.905]（seed 42） |
| EfficientNet-B0（外部验证） | Fitzpatrick17k atlas 临床照片 | 0.5168 | 0.189 | 0.029 | [0.502, 0.531] |

**关键解读（诚实呈现）**：

1. **主模型**：训练分布内 Test AUC **0.9552 ± 0.0054**（3 seeds：0.9497 / 0.9555 / 0.9604），PR-AUC 0.696，ECE 0.096；0.5 阈值 F1≈0.64（高召回低精度，符合"初筛优先召回"定位），最大 F1 操作点阈值 0.64 → F1 0.69（P 0.58 / R 0.87）；
2. **数据质量 → 模型性能**（平台核心叙事）：3 seeds 下**修正标签 0.9552 ± 0.0054 vs 原始标签 0.8935 ± 0.0040**（+0.062 AUC）——标签治理带来可量化的模型提升；
3. **影像信息不可替代**：无泄漏元数据基线 0.8081，图像模型高出 +0.147 AUC；
4. **特征泄漏识别**：dx_type（诊断依据）与标签存在泄漏关联（占 91% 特征重要性），AUC 虚高 0.9312——实验协议显式记录并排除；
5. **跨域泛化失败（诚实记录）**：模型在 Fitzpatrick17k 临床照片上 AUC 仅 0.517、全肤色分组 F1=0——28×28 皮肤镜训练域与临床照片域差异过大，**模型不能用于临床照片场景**，这是适用边界的实证而非缺陷包装；
6. **错误分析（seed 42）**：误报（FP）概率均值 0.751（高置信错误，最高 0.99）提示系统性混淆；漏报（FN）概率均值 0.268（低置信边界样本）；
7. 复现性：同配置 seed 42 重复运行结果完全一致（0.9497）。

评估协议（3 seeds、bootstrap CI、校准、阈值业务分析、混淆矩阵、错误分析、Grad-CAM、
Fitzpatrick 肤色分层公平性、跨域外部验证）详见 [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) 与 [docs/MODEL_CARD.md](docs/MODEL_CARD.md)。

> 诚实声明：28×28 输入分辨率与域差异（皮肤镜 vs 临床照片）会限制性能；外部验证可能显著低于训练分布内指标，
> 这是模型适用边界的实证，不是缺陷包装。

### 7.2 咨询转化预测（合成数据演示）

- 任务：咨询转化预测（XGBoost）；切分：时间切分（consult_date 80/20）；
- 结果：Test AUC ≈ 0.48（接近随机——**预期结果**：合成目标为随机注入，无真实信号）；
- 定位：验证平台端到端预测流程（特征构建/训练/推理/解释/版本），**不证明任何真实预测效果**；
- 命令：`auraderm train-conversion` / `auraderm predict-record`。

## 11. 数据质量指标（治理闭环）

- 11 类检测：缺失/重复/主键/外键孤儿/类型/枚举/日期/时间逻辑/异常值/PII/命名；
- 三级状态：**passed / warning / failed**；质量评分 0–100（五维度加权）；
- 演示数据治理闭环（seed 42）：customers 66.8 → 99.5、appointments 53.5 → 100、consultations 32.6 → 100（修复后）;
- 真实数据集（DermaMNIST-C / Fitzpatrick17k 元数据）质量分 **100/100**（发布数据集本身干净，检测器全通过）；
- 问题台账（data_quality_issues）记录问题类型/严重度/发现时间/修复状态；
- 全部治理能力确定性实现，**零 LLM 依赖**。

## 12. 业务价值

1. **治理**：把"脏数据"变成"可审计的数据资产"——问题台账给出修复建议，修复后可再评分验证（前后对比）；
2. **分析**：到诊/爽约/转化/复诊/满意度/生命周期指标公式化、开箱即用（DuckDB 直查，秒级响应）；
3. **预测**：皮肤病变风险初筛辅助（真实域内案例，非诊断）+ 转化预测（合成流程演示）；
4. **AI**：LLM Provider 抽象（质量解释/指标总结，无 key 也能用模板）；
5. **工程**：全链路可复现、可审计、可演示——适合作为求职作品集的核心项目。

## 13. 快速开始（本地）

要求：macOS/Linux，Python 3.10–3.12（推荐 3.12），[uv](https://docs.astral.sh/uv/)，约 6–8 GB 磁盘（含依赖与真实数据）。

```bash
# 1) 安装依赖（uv 锁文件）
uv sync --extra dev

# 2) 无需真实数据也能完整演示（合成数据 + 治理 + 分析 + 报告）
./scripts/run_demo.sh

# 3) 下载真实数据（可选，约 800MB；受网络影响）
.venv/bin/python -m auraderm.cli download
.venv/bin/python -m auraderm.cli verify

# 4) 真实数据治理与字典
.venv/bin/python -m auraderm.cli govern
.venv/bin/python -m auraderm.cli dict-all

# 5) 训练真实模型（MPS 约 1.5–2 小时；quick 冒烟可先试）
.venv/bin/python -m auraderm.cli train --model-name small_cnn --quick --seeds 42
.venv/bin/python -m auraderm.cli train --model-name efficientnet_b0 --epochs 12 --seeds 42,2024,7

# 6) 服务
.venv/bin/python -m auraderm.cli serve      # API: http://127.0.0.1:8000/docs
.venv/bin/python -m auraderm.cli dashboard  # 工作台: http://127.0.0.1:8501
```

LLM 增强（可选）：设置 `AURADERM_LLM_ENABLED/AURADERM_LLM_BASE_URL/AURADERM_LLM_API_KEY/AURADERM_LLM_MODEL` 或 `.env`；无 key 时自动降级。

## 14. React 前端（主界面）

- 主界面为 **React + Ant Design + ECharts**（`web/`），构建产物 `web/dist` 已随仓库提交：
  启动 API 后直接访问 **http://127.0.0.1:8000** 即是前端（无需 npm install）；
- 页面：角色登录 / 经营驾驶舱（KPI + 营收趋势 + 生命周期漏斗 + 预约分布）/ 数据体检中心 /
  数据接入 / AI 助手（SSE 流式）/ 皮肤评估助手；
- 开发模式：`cd web && npm install && npm run dev`（Vite 代理 /api 到 127.0.0.1:8000）；
- 重新构建：`./scripts/build_web.sh`（node_modules 在 ~/auraderm-runtime，避开 iCloud）；
- **加载性能（已实测）**：页面级 `React.lazy` 懒加载 + Vite vendor 分包 + ECharts 按需引入 +
  FastAPI gzip（主 JS 压缩至 26KB）+ 指标 TTL 缓存（overview 0.18s → 0.002s）；
- Streamlit 工作台仍可用：`auraderm dashboard`（http://127.0.0.1:8501），作为备选界面。

## 15. API 示例

```bash
# 健康检查
curl http://127.0.0.1:8000/health

# 质量报告
curl http://127.0.0.1:8000/api/v1/quality/clinic_operations/latest

# 指标（合成演示数据）
curl http://127.0.0.1:8000/api/v1/metrics/satisfaction

# 预测（真实模型；模型就绪后）
curl -F "file=@lesion.jpg" http://127.0.0.1:8000/api/v1/predict

# LLM 指标问答（无 key 时返回 template 降级）
curl -X POST http://127.0.0.1:8000/api/v1/llm/metric-question \
  -H "Content-Type: application/json" -d '{"question": "客户总数是多少？"}'
```

完整端点与错误码：[docs/API.md](docs/API.md)。

## 15. 测试 / 复现 / CI

```bash
make lint        # ruff：0 错误
make test        # 78 项单元/集成/UI/API 测试
make smoke       # 端到端冒烟（合成数据 + 小模型）
make train       # 真实数据 3 seeds 实验（复现命令）
make demo        # 一键演示

# 真实数据端到端压测（默认 20 轮）
AURADERM_ROOT_DIR=~/auraderm-runtime PYTHONPATH=src \
  ~/.venv-auraderm/bin/python scripts/stress_test.py --rounds 20
```

- **压测结果（已执行）**：20/20 + 加强版 30/30，累计 50 轮全绿；每轮含 8 张 Fitzpatrick17k
  真实临床照片推理、批量预测、指标确定性、治理闭环、业务预测、Schema、模型列表——累计 400 次真实图像推理 + 350 项检查，零失败；
- CI（GitHub Actions）：lint → test → smoke，全部使用合成数据，**不在 CI 下载真实数据**；
- 实验复现协议与防覆盖规则：[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)。

## 16. Docker 与公网 Demo

```bash
docker compose up --build      # api(8000) + dashboard(8501)
# 国内网络可参数化镜像源：
BASE_IMAGE=docker.m.daocloud.io/library/python:3.12-slim \
PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
docker compose up --build
```

- **状态：本机 Docker daemon 未运行，镜像构建与 compose 启动未实测**（按最佳实践编写，如实标注）；
- 公网 Demo：无云资源，不部署；提供本地一键演示（`make demo`）与演示手册 [docs/DEMO.md](docs/DEMO.md)；
- 容器内真实数据集与模型需通过 volume 挂载（许可证约束，不随镜像分发）。

## 17. 医疗安全边界

- 定位为内部数据治理与业务辅助，**不是**诊断/治疗/患者建议系统；
- 预测输出带免责声明与"建议皮肤科会诊"式流程提示，必须专业人员复核；
- 不展示个人敏感信息；PII 检测与确定性掩码内置；
- LLM 只处理聚合指标与规则文本，不接触患者级数据，输出带来源标记；
- 完整边界与合规说明：[docs/COMPLIANCE.md](docs/COMPLIANCE.md)。

## 18. 失败、限制与未验证项

**模型/数据**：
- 28×28 低分辨率训练图像限制性能上限（分辨率消融量化）；
- 皮肤镜 ↔ 临床照片域差：外部验证指标可能明显低于训练分布内指标（如实呈现）；
- 深肤色（V/VI 型）样本占比低，公平性审计结果单独报告；
- 无患者级去重保证（数据无 patient_id），病灶级泄漏审计结果随实验记录。

**工程**：
- Docker 构建/启动未实测（daemon 未运行）；GitHub Actions CI 未在远端实跑（配置按规范编写）；
- LLM 增强未对具体供应商实测（无 key），降级路径有单测覆盖；
- 公网 Demo 未部署。

完整清单：[docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md)。

## 19. 未来计划

1. **身份认证生产化**：演示登录替换为真实身份认证（OIDC/LDAP/企业 SSO）+ 后端鉴权中间件；
2. **机构知识库问答（按需演进）**：若接入真实机构知识库（SOP/政策/项目说明），引入 BM25 检索问答；
   语料超过数百文档再评估 MiniLM 向量检索（本地轻量存储，不引入外部向量库）；
3. React/Next.js 版前端（API 层已解耦，可直接替换）；
4. 224×224 分辨率正式实验 + 更多预训练骨干（ResNet50/EfficientNet-B1）；
5. 引入 ISIC 2024（Kaggle 凭据就绪后）作为大规模外部验证；
6. 规则库扩展（跨表一致性、分布漂移监控）；
7. Docker 实测与公网 Demo 部署（条件允许时）。

## 20. 原 RAG-KT 迁移说明

- 原项目：教育领域知识追踪（DKT/RAG-DKT，ASSISTments 2009）——RAG-DKT 与 DKT 无统计显著差异（0.8104 ± 0.0072 vs 0.8104 ± 0.0075），BM25 未进入训练路径，属诚实记录的负面结论；
- 旧代码与测试归档至 `legacy/rag_kt_v1/`（可独立复现）；旧实验证据保留在 `experiments/results/ASSIST2009/`；
- 本重构不是"RAG 有效的包装"，而是方向转移：数据治理 + 真实医学影像任务；
- 详见 [docs/MIGRATION.md](docs/MIGRATION.md)。

## 21. 文档索引

**平台产品文档（v2）**：

| 文档 | 内容 |
| --- | --- |
| [docs/product_requirements.md](docs/product_requirements.md) | 产品需求与定位（v2） |
| [docs/canonical_data_model.md](docs/canonical_data_model.md) | Canonical 医美数据模型（6 实体/ER/枚举/脱敏） |
| [docs/data_governance.md](docs/data_governance.md) | 数据治理设计（11 类检测/三级状态/指标公式） |
| [docs/role_workflows.md](docs/role_workflows.md) | 六角色工作流 |
| [docs/technical_choices.md](docs/technical_choices.md) | 技术选型说明（v2） |
| [docs/api.md](docs/api.md) | API 文档（v2 端点） |
| [docs/demo_runbook.md](docs/demo_runbook.md) | 演示运行手册 |
| [docs/data_card.md](docs/data_card.md) | 数据卡（v2 汇总） |
| [docs/MODEL_CARD.md](docs/MODEL_CARD.md) | 模型卡（v2 汇总 + 错误分析） |
| [docs/COMPLIANCE.md](docs/COMPLIANCE.md) | 医疗安全与合规总纲 |
| [docs/llm_finetune.md](docs/llm_finetune.md) | LoRA 微调（指令数据/训练/复现） |
| [docs/llm_evaluation.md](docs/llm_evaluation.md) | 领域评测（三线对比/评测驱动修复） |
| [docs/rag_architecture.md](docs/rag_architecture.md) | RAG 架构与选型（BM25+向量+重排） |
| [docs/rag_evaluation.md](docs/rag_evaluation.md) | RAG 评测（55 题/85.5% 命中） |
| [docs/agent_architecture.md](docs/agent_architecture.md) | 客户跟进 Agent（LangGraph） |
| [docs/observability.md](docs/observability.md) | 可观测性（Langfuse 本地/双通道 trace） |
| [docs/llm_inference.md](docs/llm_inference.md) | 推理性能与量化评估 |
| [docs/model_registry.md](docs/model_registry.md) | 模型与实验登记 |
| [docs/security_and_compliance.md](docs/security_and_compliance.md) | 安全与合规边界 |
| [docs/limitations.md](docs/limitations.md) | 已知限制与未验证项（v2） |
| [docs/migration_from_rag_kt.md](docs/migration_from_rag_kt.md) | RAG-KT 迁移说明（招聘者版） |
| [docs/job_interview_story.md](docs/job_interview_story.md) | 求职项目介绍（面试版） |

**研究/工程文档（v1 保留）**：

| 文档 | 内容 |
| --- | --- |
| [docs/AUDIT_REPORT.md](docs/AUDIT_REPORT.md) | 阶段 0 仓库审计与迁移保护 |
| [docs/DATASET_RESEARCH.md](docs/DATASET_RESEARCH.md) | 数据集调研（候选/评分/淘汰/实测） |
| [docs/TECH_STACK.md](docs/TECH_STACK.md) | 技术选型对比与决策（调研版） |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | 架构设计与数据流 |
| [docs/DATA_CARD.md](docs/DATA_CARD.md) | 数据卡（v1 完整校验细节） |
| [docs/MODEL_CARD.md](docs/MODEL_CARD.md) | 模型卡（v1 完整实验表） |
| [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) | 实验协议与复现 |
| [docs/DEMO.md](docs/DEMO.md) | 演示手册（v1） |
| [docs/COMPLIANCE.md](docs/COMPLIANCE.md) | 医疗安全与合规（v1 详细版） |
| [docs/JOB_PORTFOLIO.md](docs/JOB_PORTFOLIO.md) | 求职项目介绍（v1 详细版） |
| [docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md) | 已知限制与未验证项（v1 详细版） |
| [docs/MIGRATION.md](docs/MIGRATION.md) | RAG-KT 迁移说明（详细版） |

## 许可证

- 本项目代码：Apache License 2.0（见 [LICENSE](LICENSE)）；
- 数据集与上游代码许可：见 [docs/DATA_CARD.md](docs/DATA_CARD.md)（DermaMNIST-C 数据 CC BY-NC 4.0、代码 Apache-2.0；Fitzpatrick17k 研究用途；HAM10000 CC BY-NC 4.0）；
- 本项目不提交任何受许可约束的原始数据文件。
