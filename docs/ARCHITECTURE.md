# 架构设计文档（阶段 2）

> 平台名称：**AuraDerm（医美数据治理与分析平台）**
> 一句话定位：面向医疗美容机构的数据治理、经营分析与业务辅助预测平台——先把数据管好、把问题找出来、再把预测做成可验证的辅助工具。

## 1. 设计目标与原则

1. **本地优先**：全部核心功能在 MacBook（Apple Silicon，Python 3.12）上开箱可运行，不依赖 Docker、云服务或任何外部 API；
2. **确定性与诚实**：核心路径（治理、分析、预测、评估）完全确定性、可复现；LLM 只做增强，失败可降级；结果不可静默覆盖；
3. **真实/合成严格分离**：模型训练与指标只用真实公开数据；合成数据只用于演示与测试，强制标记；
4. **医疗安全边界**：定位"内部业务辅助"而非"诊断/治疗"；所有预测输出带免责声明与人工复核要求；
5. **工程规范**：类型标注、日志、异常处理、测试、CI、Docker、文档、实验登记齐备；
6. **不堆砌技术**：每个技术选型都要回答"为什么需要它"（见 [TECH_STACK.md](TECH_STACK.md)）。

## 2. 整体架构

```mermaid
flowchart TB
    subgraph Sources["数据源"]
        A1["DermaMNIST-C 2024<br/>(真实, CC BY-NC 4.0)"] --> D
        A2["Fitzpatrick17k atlas 子集<br/>(真实, 研究用途)"] --> D
        A3["HAM10000 全分辨率<br/>(真实, 消融用)"] --> D
        B1["合成医美机构数据<br/>(演示/测试, synthetic=true)"] --> D
    end
    subgraph D["数据层 data/"]
        DL["下载脚本 + SHA256/md5 校验<br/>+ 版本登记 (data/manifests)"]
        DV["数据版本登记<br/>versions.json (防覆盖)"]
        GP["治理层: 缺失/重复/类型/范围/异常值<br/>类别规范化/日期统一/命名规范/PII 识别<br/>质量评分/问题台账/血缘审计"]
        DIC["数据字典 + Pandera Schema"]
        PA["治理后 Parquet 事实层 (DuckDB 可查)"]
    end
    DL --> DV --> GP --> PA
    subgraph ML["机器学习层 (真实数据)"]
        T1["任务: 皮肤病变恶性风险分层<br/>(mel+bcc+akiec vs 其余)"]
        M1["baseline: 多数类/逻辑回归/小 CNN"]
        M2["强模型: EfficientNet-B0 迁移学习 (MPS)"]
        M3["XGBoost on embeddings + 元数据基线"]
        E1["评估: AUC/PR-AUC/F1/校准/混淆矩阵/CI"]
        E2["消融: 原始vs修正标签 / 28px vs 224px / 元数据only"]
        E3["外部验证: Fitzpatrick17k + 肤色分层公平性"]
        R["实验登记 (JSONL, 防覆盖, git-sha 锁定)"]
    end
    PA --> T1 --> M1 & M2 & M3 --> E1 & E2 & E3 --> R
    subgraph S["服务与界面"]
        API["FastAPI: 质量/指标/字典/预测/报告/健康检查"]
        UI["Streamlit 角色化工作台<br/>管理者/运营/咨询师/医生/技术"]
        LLM["LLM 增强 (可选, 模板降级)"]
    end
    PA --> API & UI
    R --> API
    M2 --> API
    LLM --> UI & API
    subgraph Ops["交付"]
        C1["GitHub Actions CI (lint+test+smoke)"]
        C2["Dockerfile + docker-compose (api+ui)"]
        DOC["README/架构/数据卡/模型卡/合规文档"]
    end
```

## 3. 数据流

1. `auraderm download`：从 Zenodo/GitHub/HF 镜像/atlas 下载真实数据，逐文件 SHA256/md5 校验，写入 `data/manifests/` 与版本登记（幂等、可断点续传）；
2. `auraderm govern`：对治理后的 parquet 执行声明式质量规则 → 质量评分（0–100，按完整性/唯一性/有效性/一致性/准确性代理维度）+ 问题台账（含行级样本与修复建议）+ 血缘审计（输入/输出哈希）；
3. `auraderm synth`：生成带种子、带质量缺陷的合成医美机构数据（患者/咨询/项目/随访/满意度），供工作台与测试使用；
4. `auraderm train/evaluate`：真实数据 → 严格切分（官方 split + 病灶级泄漏审计 + 3 seeds）→ 训练 → 全指标 + 图表 + 实验登记（不可变）；
5. `auraderm serve / dashboard`：FastAPI + Streamlit 提供角色化工作台；LLM 模块可选开启，失败自动降级为模板输出。

## 4. 核心预测任务定义

**任务**：皮肤病变恶性风险分层（二分类）——输入 28×28 RGB 皮肤镜图像，输出"恶性"概率。

| 项 | 定义 |
| --- | --- |
| 正类 | 恶性 = mel（黑色素瘤）+ bcc（基底细胞癌）+ akiec（光化性角化病） |
| 负类 | 良性 = nv + bkl + df + vasc |
| 数据 | DermaMNIST-C 修正版（2024），官方 train/val/test split |
| 基线 | 多数类基线、像素逻辑回归、小型 CNN（from scratch） |
| 强模型 | EfficientNet-B0（ImageNet 预训练，MPS 微调）+ XGBoost-on-embeddings |
| 元数据基线 | XGBoost（age/sex/localization/dx_type → 恶性）——用于证明"影像信息不可替代" |
| 消融 | ① 原始 vs 修正标签（数据质量→AUC）；② 28×28 vs 224×224（分辨率）；③ 无预训练 vs 预训练 |
| 评估 | ROC-AUC / PR-AUC / F1 / Precision / Recall / 混淆矩阵 / ECE 校准 / 阈值-业务操作点 / bootstrap 95% CI / 3 seeds |
| 外部验证 | Fitzpatrick17k atlas 子集（跨域泛化 + Fitzpatrick 肤色 1–6 分层公平性） |
| 可解释性 | Grad-CAM 热力图（测试集样例）+ 元数据基线特征重要性 |
| 错误分析 | 逐类混淆、失败样例图集、与 dx_type（病理金标准 vs 随访）交叉分析 |

**业务使用边界**：咨询师/医生工作台展示"风险概率 + 置信区间 + 模型适用条件 + 人工复核标记"；高风险提示"建议皮肤科会诊"；**不输出诊断、不输出治疗方案、不面向患者**（详见 [COMPLIANCE.md](COMPLIANCE.md)）。

## 5. 角色化工作台（Streamlit）

| 角色 | 关注点 | 页面内容 |
| --- | --- | --- |
| 管理者 | 全局视图 | 经营指标总览、数据质量趋势、模型健康度 |
| 运营/数据 | 数据治理 | 接入、质量报告、问题台账、修复、字典、血缘 |
| 咨询师/客服 | 客户流程 | 客户画像（脱敏）、满意度、咨询转化、风险初筛演示 |
| 医生/专业 | 预测辅助 | 图像风险分层、Grad-CAM、模型卡、公平性报告 |
| 技术 | 系统 | 数据版本、实验登记、API 状态、LLM 降级状态 |

同一前端不同页面，不实现复杂权限系统（文档注明）。

## 6. 技术栈（摘要，详见 TECH_STACK.md）

- 语言/包管理：Python 3.12 + uv（锁文件）
- 数据：Polars（ETL）+ DuckDB（SQL 分析）+ Parquet（事实层）+ PyArrow
- 质量：Pandera（schema 契约）+ 自研声明式规则/评分/审计
- ML：scikit-learn + XGBoost + PyTorch/torchvision（EfficientNet-B0，MPS）
- 服务：FastAPI + uvicorn；界面：Streamlit；CLI：Typer + Makefile
- 实验：自研 JSONL 登记（防覆盖 + SHA256 + git-sha）
- 增强：LLM（OpenAI-compatible httpx，可降级）
- 交付：GitHub Actions（lint+test+smoke）、Dockerfile/docker-compose
- 明确不引入：PostgreSQL、Airflow/Prefect/Dagster、MLflow、Kafka、K8s、RAG/向量库（理由见 TECH_STACK.md）

## 7. 目录结构

```text
.
├── src/auraderm/
│   ├── config.py            # pydantic-settings 配置
│   ├── cli.py               # Typer CLI（download/govern/train/serve...）
│   ├── data/                # 下载、校验、版本、schema、字典、预处理
│   ├── governance/          # 规则引擎、检测器、标准化、评分、审计
│   ├── synthetic/           # 合成医美机构数据生成器
│   ├── analytics/           # DuckDB 指标与报告
│   ├── ml/                  # 数据集、模型、训练、评估、可解释性、推理
│   ├── experiment/          # 实验登记（不可变）
│   ├── api/                 # FastAPI 应用与路由
│   ├── llm/                 # LLM 客户端（可降级）
│   └── ui/                  # Streamlit 角色化工作台
├── tests/                   # 单元/集成/API/smoke
├── scripts/                 # 下载与实验脚本
├── data/                    # 原始数据（gitignored）+ manifests + 合成数据
├── experiments/             # 结果（不可变）+ 旧 ASSIST2009 结果（保留）
├── models/                  # checkpoint（gitignored）
├── docs/                    # 全部文档
├── legacy/rag_kt_v1/        # 旧项目归档（可独立复现）
├── Dockerfile / docker-compose.yml
└── .github/workflows/ci.yml
```

## 8. 配置管理

- `pyproject.toml`：依赖 + 工具配置（ruff/pytest）；
- `.env`（可选）+ 环境变量：`AURADERM_*` 前缀（数据目录、种子、LLM、API 等），pydantic-settings 校验；
- 实验配置：每次训练将完整配置快照写入实验目录（JSON），与结果绑定；
- 数据版本：`data/manifests/versions.json` 登记来源/哈希/时间/许可，防覆盖（同名条目拒绝写入）。

## 9. 未验证项（诚实标注）

- Docker 构建与 compose 启动：本地 Docker daemon 未运行，配置按最佳实践编写但**未实测**，README 标注"未验证"；
- 公网 Demo：无云资源，不部署；提供本地 Demo 脚本；
- LLM 增强：接口按 OpenAI-compatible 标准实现，未对具体供应商实测（无 key）；降级路径有单测覆盖；
- CI 流水线：按 GitHub Actions 规范编写，**未在 GitHub 上实跑**（推送尝试见交付报告）。
