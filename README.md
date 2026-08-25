# AuraDerm 🩺 医美机构数据治理与分析平台

> **A medical-aesthetics data governance & analytics platform with an honest, reproducible skin-lesion risk-stratification model.**
> 面向医疗美容机构内部的数据治理、经营分析与业务辅助预测系统——先把数据管好、把问题找出来，再把预测做成可验证的辅助工具。

![CI](https://img.shields.io/github/actions/workflow/status/weijiakang8-dotcom/RAG-KT-Project/ci.yml?branch=main)
![License](https://img.shields.io/badge/license-MIT-blue)
![Python](https://img.shields.io/badge/python-3.10--3.12-blue)
![Tests](https://img.shields.io/badge/tests-41%20passed-brightgreen)
![Real Data](https://img.shields.io/badge/real%20data-DermaMNIST--C%202024-blue)
![Synthetic](https://img.shields.io/badge/demo%20data-synthetic%2C%20clearly%20marked-orange)

> ⚠️ **医疗安全声明**：本平台是**医美机构内部的数据治理与业务辅助工具**，不是医疗诊断系统。预测输出不构成诊断或治疗建议，需专业人员复核；演示数据为合成数据。详见 [docs/COMPLIANCE.md](docs/COMPLIANCE.md)。

---

## 目录

1. [一句话定位与业务背景](#1-一句话定位与业务背景)
2. [解决的问题与目标用户](#2-解决的问题与目标用户)
3. [系统截图与架构图](#3-系统截图与架构图)
4. [技术栈与选型理由](#4-技术栈与选型理由)
5. [数据集与许可](#5-数据集与许可)
6. [真实数据 / 合成数据边界](#6-真实数据--合成数据边界)
7. [预测任务与模型结果](#7-预测任务与模型结果)
8. [数据质量指标](#8-数据质量指标)
9. [业务价值](#9-业务价值)
10. [快速开始（本地）](#10-快速开始本地)
11. [API 示例](#11-api-示例)
12. [测试 / 复现 / CI](#12-测试--复现--ci)
13. [Docker 与公网 Demo](#13-docker-与公网-demo)
14. [医疗安全边界](#14-医疗安全边界)
15. [失败、限制与未验证项](#15-失败限制与未验证项)
16. [未来计划](#16-未来计划)
17. [原 RAG-KT 迁移说明](#17-原-rag-kt-迁移说明)
18. [文档索引](#18-文档索引)

---

## 1. 一句话定位与业务背景

**AuraDerm** 为医疗美容机构提供"统一数据治理底座 + 角色化工作台 + 一个深度预测任务 + 多个轻量分析模块"。

医美机构的现实痛点：

- 客户/项目/回访数据分散在 CRM、Excel、门店系统中，**字段不规范、质量无人审计**；
- 经营分析依赖人工报表，**决策滞后**；
- 面诊中皮肤病变（痣、色斑、可疑病灶）高频出现，**缺乏结构化的风险初筛与转诊辅助**；
- 数据"进得来"却"管不好、用不起来"。

AuraDerm 用一条**确定性、可复现、可审计**的流水线解决以上问题：接入 → 检测 → 评分 → 修复 → 血缘，
并在同一平台上提供一个**真实公开数据训练、严格评估**的皮肤病变恶性风险分层模型。

## 2. 解决的问题与目标用户

| 角色 | 解决的问题 |
| --- | --- |
| 管理者 | 经营指标总览、数据质量趋势、模型健康度 |
| 运营/数据人员 | 数据接入、质量报告、问题台账与修复、字典、血缘审计 |
| 咨询师/客服 | 客户统计、满意度、转化分析、自然语言指标问答 |
| 医生/专业人员 | 皮肤病变风险初筛（概率 + 复核建议）、模型评估与公平性报告 |
| 技术人员 | 数据版本、实验登记、API 状态、LLM 降级状态 |

## 3. 系统截图与架构图

> 截图在本地运行后生成（`auraderm dashboard`）；README 不占位假截图。

```mermaid
flowchart TB
    subgraph Sources["数据源"]
        A1["DermaMNIST-C 2024（真实）"] --> D
        A2["Fitzpatrick17k atlas（真实）"] --> D
        B1["合成医美机构数据（演示）"] --> D
    end
    subgraph D["数据层"]
        DL["下载 + SHA256/md5 校验 + 版本登记"] --> GP["治理引擎<br/>缺失/重复/类型/范围/异常值/类别/日期/PII<br/>评分/台账/血缘"]
        GP --> PA["治理后 Parquet + DuckDB"]
    end
    subgraph ML["机器学习层（真实数据）"]
        T["恶性风险分层<br/>EfficientNet-B0 + 基线"] --> E["评估：CI/校准/阈值/公平性/外部验证"]
        E --> R["实验登记（防覆盖）"]
    end
    subgraph S["服务层"]
        API["FastAPI"] & UI["Streamlit 角色工作台"] & LLM["LLM 增强（可降级）"]
    end
    PA --> API & UI
    R --> API
    ML --> API
```

数据流与目录结构详见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

## 4. 技术栈与选型理由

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

## 5. 数据集与许可

| 数据集 | 类型 | 规模 | 用途 | 许可 | 仓库处置 |
| --- | --- | --- | --- | --- | --- |
| DermaMNIST-C（2024，Nature Scientific Data） | 真实 | 10,015 张皮肤镜图像，7 类 | **模型训练/评估** | CC BY-NC 4.0（数据）/ Apache-2.0（代码） | 不提交原始文件；下载脚本 + SHA256 |
| Fitzpatrick17k atlas 子集 | 真实 | 3,905 张临床照片 + 16,577 行元数据 | 外部验证、肤色公平性、多源治理演示 | 研究用途，禁止再分发 | 不提交原始文件；逐张 md5 校验 |
| HAM10000（全分辨率） | 真实 | 7,818 张 | 分辨率消融 | CC BY-NC 4.0 | 不提交原始文件 |
| Aura Clinic 演示数据 | **合成** | 5 张业务表 | 工作台/治理/UI/CI 演示 | 本项目生成 | 提交（生成器 + 种子） |

数据集调研过程、候选评分与淘汰理由：**[docs/DATASET_RESEARCH.md](docs/DATASET_RESEARCH.md)**；
数据细节与校验记录：[docs/DATA_CARD.md](docs/DATA_CARD.md)。

## 6. 真实数据 / 合成数据边界

- 模型训练、验证、测试、所有指标与结论：**仅真实公开数据**；
- 工作台业务指标（满意度/转化/收入等）：**仅合成演示数据**，全程标注 `synthetic=true`；
- 合成数据**严禁**进入训练与评估；README/UI/API 中真实与合成边界始终明确；
- 原始真实数据不提交仓库（许可证约束），提供下载脚本、SHA256、数据卡。

## 7. 预测任务与模型结果

**任务**：皮肤病变恶性风险分层（二分类）。恶性 = mel（黑色素瘤）+ bcc（基底细胞癌）+ akiec（光化性角化病）；其余为良性。

**基线**：多数类 / 小 CNN（from scratch）/ 元数据 XGBoost（age/sex/localization/dx_type）。

**结果（以 `experiments/results_summary.csv` 为唯一权威，README 数字与其一致）**：

| 模型 | 数据 | Test AUC | PR-AUC | ECE | 95% CI |
| --- | --- | --- | --- | --- | --- |
| 多数类基线 | 真实 | 0.500（参考） | — | — | — |
| 元数据 XGBoost（clean，无泄漏特征） | 真实（age/sex/localization） | 0.8081 | 0.372 | — | [0.768, 0.844] |
| 元数据 XGBoost（full，含 dx_type） | 真实（+dx_type，**有泄漏风险**） | 0.9312 | 0.539 | — | [0.916, 0.944] |
| 小 CNN（from scratch，quick 冒烟） | 真实（单 seed） | 0.7947 | 0.24 | 0.15 | [0.768, 0.821] |
| **EfficientNet-B0（主模型，3 seeds）** | 真实（修正标签） | **0.9552 ± 0.0054** | 0.696 | 0.096 | [0.935, 0.971] |
| EfficientNet-B0（原始标签消融） | 真实（原始标签，seed 42） | 0.8913 | — | — | [0.875, 0.905] |
| EfficientNet-B0（外部验证） | Fitzpatrick17k atlas 临床照片 | 0.5168 | 0.189 | 0.029 | [0.502, 0.531] |

**关键解读（诚实呈现）**：

1. **主模型**：训练分布内 Test AUC **0.9552 ± 0.0054**（3 seeds：0.9497 / 0.9555 / 0.9604），PR-AUC 0.696，ECE 0.096；0.5 阈值 F1≈0.64（高召回低精度，符合"初筛优先召回"定位），最大 F1 操作点阈值 0.64 → F1 0.69（P 0.58 / R 0.87）；
2. **数据质量 → 模型性能**（平台核心叙事）：同配置下**修正标签 0.9497 vs 原始标签 0.8913**（+0.058 AUC）——标签治理带来可量化的模型提升；
3. **影像信息不可替代**：无泄漏元数据基线 0.8081，图像模型高出 +0.147 AUC；
4. **特征泄漏识别**：dx_type（诊断依据）与标签存在泄漏关联（占 91% 特征重要性），AUC 虚高 0.9312——实验协议显式记录并排除；
5. **跨域泛化失败（诚实记录）**：模型在 Fitzpatrick17k 临床照片上 AUC 仅 0.517、全肤色分组 F1=0——28×28 皮肤镜训练域与临床照片域差异过大，**模型不能用于临床照片场景**，这是适用边界的实证而非缺陷包装；
6. 复现性：同配置 seed 42 重复运行结果完全一致（0.9497）。

评估协议（3 seeds、bootstrap CI、校准、阈值业务分析、混淆矩阵、错误分析、Grad-CAM、
Fitzpatrick 肤色分层公平性、跨域外部验证）详见 [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) 与 [docs/MODEL_CARD.md](docs/MODEL_CARD.md)。

> 诚实声明：28×28 输入分辨率与域差异（皮肤镜 vs 临床照片）会限制性能；外部验证可能显著低于训练分布内指标，
> 这是模型适用边界的实证，不是缺陷包装。

## 8. 数据质量指标

- 质量评分：0–100（完整性/唯一性/有效性/一致性/隐私 5 维度加权，规则级可解释）；
- 演示数据（注入缺陷后）→ 修复前 ~63 分 → 修复后 **85.05 分**（示例，见治理报告）；
- 真实数据集（DermaMNIST-C / Fitzpatrick17k 元数据）质量分 **100/100**（发布数据集本身干净，检测器全通过）；
- 检测覆盖：缺失、重复、类型错误、范围错误、IQR 异常值、类别枚举、日期格式、命名规范、PII（电话/身份证/邮箱/银行卡）。

## 9. 业务价值

1. **治理**：把"脏数据"变成"可审计的数据资产"——问题台账给出修复建议，修复后可再评分验证；
2. **分析**：客户/项目/满意度/转化/趋势指标开箱即用（DuckDB 直查，秒级响应）；
3. **预测**：皮肤病变风险初筛辅助 → "建议皮肤科会诊"的流程提示（非诊断）；
4. **AI**：自然语言问指标、质量解释（可选 LLM，无 key 也能用模板）；
5. **工程**：全链路可复现、可审计、可演示——适合作为求职作品集的核心项目。

## 10. 快速开始（本地）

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

## 11. API 示例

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

## 12. 测试 / 复现 / CI

```bash
make lint        # ruff：0 错误
make test        # 41 项单元/集成测试（合成数据，无网络）
make smoke       # 端到端冒烟（合成数据 + 小模型）
make train       # 真实数据 3 seeds 实验（复现命令）
make demo        # 一键演示
```

- CI（GitHub Actions）：lint → test → smoke，全部使用合成数据，**不在 CI 下载真实数据**；
- 实验复现协议与防覆盖规则：[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)。

## 13. Docker 与公网 Demo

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

## 14. 医疗安全边界

- 定位为内部数据治理与业务辅助，**不是**诊断/治疗/患者建议系统；
- 预测输出带免责声明与"建议皮肤科会诊"式流程提示，必须专业人员复核；
- 不展示个人敏感信息；PII 检测与确定性掩码内置；
- LLM 只处理聚合指标与规则文本，不接触患者级数据，输出带来源标记；
- 完整边界与合规说明：[docs/COMPLIANCE.md](docs/COMPLIANCE.md)。

## 15. 失败、限制与未验证项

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

## 16. 未来计划

1. React/Next.js 版前端（API 层已解耦，可直接替换）；
2. 224×224 分辨率正式实验 + 更多预训练骨干（ResNet50/EfficientNet-B1）；
3. 引入 ISIC 2024（Kaggle 凭据就绪后）作为大规模外部验证；
4. 规则库扩展（跨表一致性、分布漂移监控）；
5. Docker 实测与公网 Demo 部署（条件允许时）。

## 17. 原 RAG-KT 迁移说明

- 原项目：教育领域知识追踪（DKT/RAG-DKT，ASSISTments 2009）——RAG-DKT 与 DKT 无统计显著差异（0.8104 ± 0.0072 vs 0.8104 ± 0.0075），BM25 未进入训练路径，属诚实记录的负面结论；
- 旧代码与测试归档至 `legacy/rag_kt_v1/`（可独立复现）；旧实验证据保留在 `experiments/results/ASSIST2009/`；
- 本重构不是"RAG 有效的包装"，而是方向转移：数据治理 + 真实医学影像任务；
- 详见 [docs/MIGRATION.md](docs/MIGRATION.md)。

## 18. 文档索引

| 文档 | 内容 |
| --- | --- |
| [docs/AUDIT_REPORT.md](docs/AUDIT_REPORT.md) | 阶段 0 仓库审计与迁移保护 |
| [docs/DATASET_RESEARCH.md](docs/DATASET_RESEARCH.md) | 数据集调研（候选/评分/淘汰/实测） |
| [docs/TECH_STACK.md](docs/TECH_STACK.md) | 技术选型对比与决策 |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | 架构设计与数据流 |
| [docs/DATA_CARD.md](docs/DATA_CARD.md) | 数据卡（版本/校验/许可） |
| [docs/MODEL_CARD.md](docs/MODEL_CARD.md) | 模型卡（边界/协议/结果） |
| [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) | 实验协议与复现 |
| [docs/API.md](docs/API.md) | API 文档 |
| [docs/DEMO.md](docs/DEMO.md) | 演示手册 |
| [docs/COMPLIANCE.md](docs/COMPLIANCE.md) | 医疗安全与合规 |
| [docs/JOB_PORTFOLIO.md](docs/JOB_PORTFOLIO.md) | 求职项目介绍 |
| [docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md) | 已知限制与未验证项 |
| [docs/MIGRATION.md](docs/MIGRATION.md) | RAG-KT 迁移说明 |

## 许可证

- 本项目代码：MIT（见 [LICENSE](LICENSE)）；
- 数据集与上游代码许可：见 [docs/DATA_CARD.md](docs/DATA_CARD.md)（DermaMNIST-C 数据 CC BY-NC 4.0、代码 Apache-2.0；Fitzpatrick17k 研究用途；HAM10000 CC BY-NC 4.0）；
- 本项目不提交任何受许可约束的原始数据文件。
