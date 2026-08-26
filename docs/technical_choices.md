# 技术选型说明（Technical Choices）

> 详细对比见 [TECH_STACK.md](TECH_STACK.md)（调研与淘汰理由）；本文为平台 v2 的最终选型与新增组件说明。

## 1. 核心选型（v1 沿用）

| 组件 | 选择 | 理由（一句话） |
| --- | --- | --- |
| 包管理 | uv + pyproject | 锁文件可复现、Mac 原生 |
| 数据处理 | Polars + DuckDB + Parquet | 单机 GB 级、SQL 直查、零服务器 |
| 治理 | 自研声明式规则引擎 + Pandera | 规则可解释、三级状态、审计闭环 |
| ML | scikit-learn + XGBoost + PyTorch/torchvision | 表格/影像全覆盖，MPS 本地可训 |
| API | FastAPI + uvicorn | 类型安全、OpenAPI、测试友好 |
| UI | Streamlit（六角色入口） | 单一 Python 栈、零构建链、本地优先 |
| 实验 | 自研 JSONL 登记（防覆盖） | 规模匹配、可审计 |
| LLM | Provider 抽象（模板/OpenAI 兼容） | 可离线测试、核心路径不依赖 |

## 2. v2 新增组件与理由

| 新增 | 选择 | 为什么需要 |
| --- | --- | --- |
| canonical 数据模型 | 自研 6 实体 schema v2.0.0 | 统一医美业务字段与主外键，支撑跨表治理与指标 |
| 业务预测 | XGBoost 转化预测（合成演示） | 验证端到端预测流程；真实数据缺口见 product_requirements |
| 问题台账 | data_quality_issues parquet | 治理问题的可追踪生命周期（open→fixed） |
| 治理 run 快照 | quality_runs/*.json | API 可按 run_id 查询、防覆盖 |
| 预测记录 | predictions.jsonl（append-only） | /api/explanations 与审计需要 |
| LLM Provider | OfflineTemplateProvider / OpenAICompatibleProvider | 可插拔、离线测试、降级明确 |

## 3. 被淘汰/不引入（v2 维持）

- PostgreSQL/Kafka/K8s/Spark/Airflow/MLflow/RAG：规模不匹配或收益不覆盖复杂度；
- 复杂 RBAC：第一版以产品结构体现角色工作流；
- 向量检索：无文档检索需求。

## 4. 已验证 / 未验证

- **已验证**：本地 CLI/API/UI 全链路；63 项测试；MPS 训练；合成数据治理闭环；离线 LLM 降级；
- **未验证**：Docker 构建（daemon 未运行）、GitHub Actions 远端执行、公网部署、真实 LLM 供应商对接。

## 5. 环境特有问题（本机）

项目位于 iCloud 同步目录导致大文件蒸发 → 使用 `~/.venv-auraderm` + `~/auraderm-runtime`
运行；torch/xgboost 双 libomp 冲突已用 `install_name_tool` 修复（详见 [limitations.md](limitations.md)）。
