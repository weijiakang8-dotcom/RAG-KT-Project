# 医疗美容数据治理与分析平台技术选型调研（2024–2025）

> 目标：Python 3.12、Apple Silicon 本地优先、GB 级以内、零云成本、可部署且具备求职展示价值。版本以 2025 年公开资料为基准；搜索结果无法确认的精确发布日期标为“待验证”。医疗场景仅用于工程演示，不能替代临床验证或医疗决策。

## 结论先行

推荐采用 **uv + Polars/Pandas + DuckDB + Parquet + Pandera + scikit-learn/XGBoost（可加 CatBoost）+ PyTorch/torchvision（可选影像）+ JSONL 实验登记 + FastAPI + React/Next.js（或 MVP Streamlit）+ Typer/Makefile + 可选 OpenAI-compatible httpx + GitHub Actions + Docker Compose**。不引入 Airflow/Prefect/Dagster、PostgreSQL、完整 MLflow 或 RAG，除非项目需求实际增长。

## 1. 数据处理与本地数据库

### 现状摘要

- **Polars**：Rust 实现、Apache-2.0、惰性执行、列式内存模型和并行处理，适合 CSV/Parquet 的批量转换与 GB 级数据。PyPI/GitHub 在 2025 年持续发布；公开记录可核验 `py-1.23.0`，具体发布日期以官方 release 页面为准（[release 记录](https://www.gitclear.com/open_repos/pola-rs/polars/release/py-1.23.0)）。Python 生态已成熟，但部分 Pandas 专用 API 和第三方扩展仍需适配。Apple Silicon 可通过 Python wheels 本地运行。
- **Pandas**：BSD-3-Clause，行业覆盖最广，统计、可视化、科学计算生态和团队认知成本最低；2.x 系列在 2025 年仍维护（公开依赖升级记录显示 2.3.3，[记录](https://dependabot.ecosyste.ms/hosts/GitHub/repositories/Ishaan-Wadhwa%2Fgen-ai-first-repo/issues/53#1)）。单机 GB 级可用，但内存复制和性能通常弱于 Polars。
- **DuckDB**：MIT、嵌入式 OLAP，直接查询 Parquet/CSV，适合本地分析和 API 后端的指标查询；2025 年持续维护，官方后续 LTS 公告说明其发行节奏（[DuckDB LTS 公告](https://duckdb.org/2025/12/09/announcing-duckdb-143)，日期超出本报告窗口，精确 2025 版本需按项目锁定时核验）。Apple Silicon Python 包可运行。
- **SQLite**：公有领域/宽松许可、零配置、内置 Python，适合元数据、用户、任务状态和小型事务；不是列式 OLAP，复杂分析与 Parquet 联查体验不如 DuckDB。
- **PostgreSQL**：成熟、社区和生产采用广泛，功能强、并发和权限完善；本地部署需服务进程、迁移和运维，零云成本下对 GB 级单机项目偏重。
- **Parquet**：Apache 项目开放列式存储格式，支持压缩、谓词下推和跨工具互操作（[Apache Parquet overview](https://parquet.incubator.apache.org/docs/overview/_print/)）。是治理后的事实层和可复现实验输入的合适格式。

### 本项目推荐方案

以 **Parquet 作为数据湖文件层，Polars 负责清洗/转换，DuckDB 负责 SQL 指标和审计查询，SQLite 负责应用元数据**；保留 Pandas 作为兼容层、统计/绘图库输入和面试者熟悉的 API。统一 schema、时区、缺失值和文件命名；通过 SHA256、数据版本和运行 ID 保证可追溯。

### 淘汰方案与理由

- 仅用 Pandas：不淘汰，但不作为唯一处理引擎，避免大表内存峰值。
- PostgreSQL 首选：淘汰为默认方案，除非需要多人并发、复杂权限或真实生产迁移。
- SQLite 做分析主库：淘汰，保留作事务/元数据。
- 非 Parquet 专有二进制：淘汰，降低互操作和公开项目复现能力。

## 2. Schema 与数据质量

### 现状摘要

- **Pandera**：面向 DataFrame 的声明式 schema、检查、类型和假设；开源且持续维护，公开 PyPI 记录有 `0.27.0`（[release 记录](https://newreleases.io/project/pypi/pandera/release/0.27.0)）。与 Pandas/Polars 的适配需按版本确认。
- **Great Expectations**：功能完整，数据 docs、验证和生态成熟；1.x 仍有活跃版本，例如 `1.9.1`（[GitHub release](https://github.com/great-expectations/great_expectations/releases/tag/1.9.1)）。配置、目录和运行时概念较多，单项目接入成本高。
- **自研声明式规则引擎**：可用 YAML/JSON 规则描述 null、范围、唯一性、正则、跨列关系，再由 Polars/DuckDB 执行并产出统一质量评分。需要自行维护规则版本、错误分类、报告格式和测试。

### 本项目推荐方案

**Pandera + 少量自研规则/评分层**。Pandera 负责结构和类型契约；自研层负责质量维度、严重级别、行级问题样本、可解释分数和历史趋势。规则文件保持声明式并纳入 Git。

### 淘汰方案与理由

- 完整 GX：不是能力不足，而是对 GB 级、单团队、求职级项目引入过多框架面；可作为未来企业化升级路线。
- 纯自研：淘汰为唯一校验器，重复实现类型、DataFrame 检查和错误报告；仅保留业务评分部分。

## 3. ML 模型与影像

### 现状摘要

- **scikit-learn**：BSD、API 稳定、Pipeline/交叉验证/指标/预处理完整；1.6 文档有正式变更记录（[1.6 what's new](https://scikit-learn.org/1.6/whats_new/v1.6.html)）。最适合基线、可解释性和 tabular 任务。
- **XGBoost**：Apache-2.0，行业采用广、梯度提升性能强；3.0.0 有官方变更记录（[3.0 changes](https://xgboost.readthedocs.io/en/latest/_sources/changes/v3.0.0.rst.txt)）。Apple Silicon 可用，但需验证本地 wheel/编译配置。
- **LightGBM**：MIT、速度和大表效率强；4.6.0 release 可核验（[GitHub release](https://github.com/lightgbm-org/LightGBM/releases/tag/v4.6.0#1)）。macOS 安装偶尔涉及 OpenMP/编译问题，发布前应在目标机器 CI 验证。
- **CatBoost**：Apache-2.0，对类别特征和少量调参友好；1.2.8 release 记录可核验（[GitHub discussion/release](https://github.com/catboost/catboost/discussions/2855#1)）。CPU 本地体验好，适合作为第二个强基线。
- **PyTorch + torchvision**：BSD-style 开源生态，影像迁移学习、预训练模型和数据增强成熟。Apple MPS 后端由 PyTorch/Apple 支持（[Apple Metal/PyTorch](https://developer.apple.com/metal/pytorch/)；[MPS 文档](https://docs.pytorch.ac.cn/docs/2.13/notes/mps.html)）。EfficientNet/ResNet 在 MPS 上可训练，但算子覆盖、显存统一内存、数值差异和调试体验不等同 CUDA；小模型、小 batch、冻结 backbone 更稳。

### 本项目推荐方案

Tabular 预测先用 **scikit-learn Pipeline + Logistic/RandomForest/HistGradientBoosting**，再用 **XGBoost** 做强模型；若类别字段很多，可增加 CatBoost。LightGBM 作为可选 benchmark。影像任务采用 **PyTorch/torchvision + ResNet18 或 EfficientNet-B0 迁移学习**，默认 CPU/MPS 可切换，并记录 seed、数据 hash、训练配置、指标和模型卡。

### 淘汰方案与理由

- 只展示深度模型：淘汰，缺乏可解释基线和医疗数据小样本下的稳健性。
- 四个 boosting 库全部作为生产依赖：淘汰，依赖膨胀；保留 XGBoost 主模型、CatBoost/LightGBM benchmark。
- 在 MPS 上承诺大规模训练：淘汰，Apple GPU 适合本地原型与迁移学习，不是云 GPU 替代。

## 4. 实验追踪

### 现状摘要

**MLflow** 仍是成熟的开源实验、模型和 artifact 管理平台，3.3.0 release 可核验（[release](https://github.com/mlflow/mlflow/releases/tag/v3.3.0#1)），但本地部署通常带 UI、tracking backend、artifact 目录和更多依赖。对于 GB 级单机项目，**JSONL + SHA256 + 防覆盖** 已足以实现可审计的参数、数据版本、指标、环境和模型路径登记。

### 本项目推荐方案

自研轻量登记器：每次运行生成不可变 `run_id`，记录 Git SHA、lockfile hash、输入文件 SHA256、配置、指标、模型 artifact；同名路径禁止覆盖。提供 `list/show/compare` CLI，并写测试。

### 淘汰方案与理由

默认 MLflow：淘汰为首选，不是淘汰其技术价值；当团队协作、模型注册、远程 artifact 或多环境部署出现时再引入。

## 5. API 服务

### 现状摘要

**FastAPI** 是现代 Python API 的主流选择，类型注解、OpenAPI、异步支持和 Pydantic 集成完善；2025 年仍活跃，例如公开记录的 `0.116.2`（[release record](https://newreleases.io/project/pypi/fastapi/release/0.116.2#1)）。MIT、Python 3.12 和本地 uvicorn 运行成熟。

### 本项目推荐方案

FastAPI 提供上传、profiling、质量报告、指标查询、预测和权限边界；Pydantic request/response schema；后台长任务用进程/任务表，避免在请求内阻塞训练。OpenAPI 文档和 pytest API 测试纳入 CI。

### 淘汰方案与理由

Flask/Django：不是不能用，但 Flask 需要自行补 schema/docs，Django 对轻量 API 过重；本项目不选作默认。

## 6. Web 界面

### 现状摘要

- **Streamlit**：开源、Python-only、数据应用迭代快，2025 有持续 release notes（[2025 release notes](https://docs.streamlit.io/develop/quick-reference/release-notes/2025)）。最适合 MVP 和内部分析工具，但细粒度角色路由、复杂状态和长期前端工程能力有限。
- **Gradio**：开源、模型 demo 和交互组件强，5.x 仍活跃（[升级记录](https://dependabot.ecosyste.ms/hosts/GitHub/repositories/YaronKoresh/definers/issues/39#1)）。适合预测/影像 demo，不适合完整治理后台。
- **React/Next.js**：前端生态和招聘市场认可度高，Next.js 15 有官方发布说明（[Next.js 15](https://nextjs.org/blog/next-15)）。需要 Node 工具链、前后端 API 契约和更多开发工作；本地运行仍可免费。

### 本项目推荐方案

求职级最终形态选择 **React/Next.js + FastAPI**，实现登录/角色视图（admin、analyst、reviewer）、数据集/质量/指标/模型页面；若时间有限先 Streamlit 做可运行 MVP，并明确迁移边界。Gradio 仅作为独立影像推理 demo，不作为主 UI。

### 淘汰方案与理由

纯 Gradio 主后台：淘汰，治理工作流和角色化导航不足。Streamlit 作为最终求职级前端：当交互复杂、需要稳定路由和多角色时淘汰；作为第一阶段仍推荐。

## 7. 编排与 CLI

### 现状摘要

Airflow、Prefect、Dagster 都持续活跃：Prefect 3 已 GA（[公告](https://www.prefect.io/blog/prefect-3-generally-available-september-3)），Dagster 2025 release 仍在更新（[release](https://github.com/dagster-io/dagster/releases/tag/1.12.5)），Airflow 3 在 2025 宣布演进（[Apache Airflow 3 slides](https://airflowsummit.org/slides/2025/introducing-apache-airflow-3-the-next-evolution-in-orchestration.pdf)）。但它们通常带 scheduler、metadata DB、worker/executor 和部署运维。

### 本项目推荐方案

用 **Typer CLI + Makefile + Python pipeline functions + SQLite/JSONL run state**：命令覆盖 ingest、validate、profile、train、report、serve；失败可重跑、每步显式输入输出。Typer 2025 仍维护，`0.19.2` 可核验（[release](https://newreleases.io/project/pypi/typer/release/0.19.2)）。

### 淘汰方案与理由

默认引入 Airflow/Prefect/Dagster：淘汰为过度设计；当出现定时、多数据源、依赖 DAG、重试/告警和多人运维时再升级。

## 8. LLM 与 RAG

### 现状摘要

OpenAI-compatible API 可用 `httpx` 或官方 `openai` SDK；官方 SDK 2025 changelog 有持续版本记录（[changelog](https://github.com/openai/openai-python/blob/f16fbbd2/CHANGELOG.md?plain=1#7)）。httpx 更轻、可接任意兼容 endpoint；SDK 提供更高层 API。LLM 不应成为质量评分或核心预测的单点依赖。

RAG 适合需要基于文档检索并生成带上下文答案的场景（[Microsoft RAG 概念](https://learn.microsoft.com/zh-cn/azure/foundry/concepts/retrieval-augmented-generation?view=foundry-classic)），但医疗平台若没有稳定的 SOP、字段字典、数据治理规范文档，引入 embedding/vector DB 会扩大复杂度和隐私风险。

### 本项目推荐方案

抽象 `LLMProvider`，默认关闭；可选 OpenAI-compatible `httpx` provider，超时、重试、预算/长度限制、脱敏和日志审计；失败或无 key 时回退到确定性的 template 输出。第一版只做“质量问题解释/报告摘要”。RAG 暂不引入，先用版本化 Markdown 字典和关键词检索；需求明确后再加本地 embedding/index。

### 淘汰方案与理由

强制云 LLM：淘汰，违背零云成本和医疗隐私约束。第一版 RAG：淘汰，收益不足以抵消索引、评估和数据泄露面。

## 9. CI

### 现状摘要

GitHub Actions 是公开项目主流 CI；GitHub 官方 Python workflow 文档覆盖 setup、测试和矩阵（[Python CI](https://docs.github.com/en/enterprise-cloud@latest/actions/tutorials/build-and-test-code/python)）。uv 官方指南支持 GitHub Actions 安装和缓存（[uv + GitHub Actions](https://docs.astral.sh/uv/guides/integration/github/)）；锁定与同步由 `uv.lock` 保证（[uv locking/syncing](https://docs.astral.sh/uv/concepts/projects/sync/)）。

### 本项目推荐方案

Actions 使用固定 Python 3.12、`astral-sh/setup-uv`、提交 `uv.lock`、缓存 uv、`uv sync --locked`；执行 ruff/format check、mypy（若采用）、pytest、覆盖率、构建 Docker。依赖和 action 使用可审计版本，PR 与 main 分支分开。

### 淘汰方案与理由

不锁依赖、每次 `pip install -U`：淘汰，导致不可复现。只在本地测试：淘汰，公开项目无法证明可安装和可部署。

## 10. Docker

### 现状摘要

`python:3.12-slim` 是常见小型 Python 运行时基底；多阶段构建可把编译/构建工具留在 builder，降低运行镜像体积。Docker 官方文档将 Compose 用于多容器应用（[multi-container apps](https://docs.docker.com/get-started/docker-concepts/running-containers/multi-container-applications/)；[Compose guide](https://docs.docker.com/guides/docker-compose/)）。Apple Silicon 本地应确认基础镜像和 ML wheels 的架构兼容；MPS 训练通常在宿主机而非 Linux 容器内展示。

### 本项目推荐方案

两服务 Compose：`api`（FastAPI/uvicorn）+ `ui`（Next.js production server 或静态 nginx）；共享只读/可写数据卷，健康检查，`.env.example`，非 root 用户，builder/runtime 多阶段，固定 lockfile。影像训练保留宿主机 profile，API 镜像只含推理依赖。

### 淘汰方案与理由

把 notebook、训练环境和生产 API 全塞进一个镜像：淘汰，体积和启动复杂度高。默认 Kubernetes：淘汰，超出本地零成本目标。

## 11. 包管理

### 现状摘要

**uv** 是 Rust 实现的快速 Python 包/项目工具，支持 lockfile、同步和缓存；官方文档明确 `uv.lock` 的锁定/同步流程（[项目 lockfile](https://docs.astral.sh/uv/concepts/projects/layout/)）。2025 年在新项目中采用度高，但传统部署和团队可能仍熟悉 pip。

**pip + requirements.txt** 最广泛、最保守、工具链兼容性最高，但原生锁定、开发/生产依赖分组和跨平台复现需要额外工具（pip-tools、constraints 等）。

### 本项目推荐方案

使用 **uv + pyproject.toml + uv.lock**；CI 和 Docker 使用 `uv sync --locked`，必要时导出 requirements 供外部系统兼容。提交 lockfile，按 macOS arm64/Linux x86_64 测试依赖解析。

### 淘汰方案与理由

pip 并非淘汰，而是作为兼容出口；不建议将未锁定 `requirements.txt` 作为唯一依赖真相。

## 关键风险与验证清单

1. 在 Apple Silicon clean venv 验证 Polars、DuckDB、LightGBM、CatBoost、PyTorch 轮子和 Python 3.12 兼容性。
2. 对 Pandera 的 Polars 适配、PyTorch MPS 算子覆盖、LightGBM OpenMP 做安装/最小训练 CI。
3. 医疗数据默认脱敏、最小权限、审计日志；影像任务记录数据划分、防止患者级泄漏、敏感性/特异性和校准指标。
4. 所有外部版本在项目初始化时以 `uv.lock` 固化；本报告中无法从可靠官方页面确认的具体补丁号标为待验证，不应直接复制成强制版本。

## 最终技术栈表

| 组件 | 选择 | 一句话理由 | 来源 |
|---|---|---|---|
| 运行时/包管理 | Python 3.12 + uv | 快速、锁定、可复现 | [uv locking](https://docs.astral.sh/uv/concepts/projects/sync/) |
| ETL | Polars + Pandas 兼容层 | Polars 性能，Pandas 生态 | [Polars release](https://www.gitclear.com/open_repos/pola-rs/polars/release/py-1.23.0), [Pandas record](https://dependabot.ecosyste.ms/hosts/GitHub/repositories/Ishaan-Wadhwa%2Fgen-ai-first-repo/issues/53#1) |
| 分析数据库 | DuckDB | 本地嵌入式 OLAP，直接查 Parquet | [DuckDB](https://duckdb.org/2025/12/09/announcing-duckdb-143) |
| 元数据 | SQLite | 零配置事务存储 | [SQLite](https://www.sqlite.org/) |
| 文件层 | Parquet | 开放列式、压缩、互操作 | [Apache Parquet](https://parquet.apache.org/docs/_print/) |
| Schema/质量 | Pandera + 自研评分规则 | 复用校验能力，保留业务解释 | [Pandera](https://newreleases.io/project/pypi/pandera/release/0.27.0), [GX](https://github.com/great-expectations/great_expectations/releases/tag/1.9.1) |
| Tabular ML | scikit-learn + XGBoost | 可解释基线 + 强模型 | [sklearn](https://scikit-learn.org/1.6/whats_new/v1.6.html), [XGBoost](https://xgboost.readthedocs.io/en/latest/_sources/changes/v3.0.0.rst.txt) |
| 类别特征 benchmark | CatBoost | 小调参成本、类别字段友好 | [CatBoost](https://github.com/catboost/catboost/discussions/2855#1) |
| 影像可选 | PyTorch + torchvision ResNet18/EfficientNet-B0 | 迁移学习，MPS 可本地训练 | [Apple Metal](https://developer.apple.com/metal/pytorch/) |
| 实验追踪 | JSONL + SHA256 | 小规模下低依赖、可审计 | [MLflow release](https://github.com/mlflow/mlflow/releases/tag/v3.3.0#1) |
| API | FastAPI + Pydantic | OpenAPI、类型校验、成熟 | [FastAPI](https://newreleases.io/project/pypi/fastapi/release/0.116.2#1) |
| UI | React/Next.js；MVP Streamlit | 角色化求职展示；快速原型 | [Next.js 15](https://nextjs.org/blog/next-15), [Streamlit](https://docs.streamlit.io/develop/quick-reference/release-notes/2025) |
| 编排 | Typer + Makefile | 对单机 DAG 足够且透明 | [Typer](https://newreleases.io/project/pypi/typer/release/0.19.2) |
| LLM | 可选 httpx OpenAI-compatible + template fallback | 可降级、零云成本默认 | [OpenAI SDK changelog](https://github.com/openai/openai-python/blob/f16fbbd2/CHANGELOG.md?plain=1#7) |
| RAG | 暂不引入 | 文档规模和收益尚不足 | [RAG concept](https://learn.microsoft.com/zh-cn/azure/foundry/concepts/retrieval-augmented-generation?view=foundry-classic) |
| CI | GitHub Actions + uv cache + `uv sync --locked` | 可复现且公开项目标准 | [GitHub Python CI](https://docs.github.com/en/enterprise-cloud@latest/actions/tutorials/build-and-test-code/python), [uv Actions](https://docs.astral.sh/uv/guides/integration/github/) |
| 容器 | `python:3.12-slim` 多阶段 + Compose | 小镜像、api/ui 可部署 | [Docker Compose](https://docs.docker.com/guides/docker-compose/) |

## 版本说明

本报告刻意区分“官方可核验版本”和“搜索结果中的发行记录”。截至报告生成时，部分搜索结果来自 PyPI/GitHub 聚合页面，具体发布日期、Apple arm64 wheel 和 Python 3.12 支持应在项目锁定依赖时通过官方 PyPI/GitHub release 页面再次验证；不要把未核验版本号写入生产约束。

---

## 最终决策（项目负责人拍板，2025-08）

调研报告给出推荐框架；本项目的最终决策在"本地优先、可交付、规模匹配"约束下收敛如下：

| 组件 | 最终选择 | 与报告的差异说明 |
| --- | --- | --- |
| 数据处理 | **Polars + DuckDB + Parquet**（Pandas 仅作兼容/统计层） | 一致 |
| Schema/质量 | **Pandera + 自研声明式规则/评分/审计层** | 一致 |
| ML | **scikit-learn + XGBoost + PyTorch/torchvision（EfficientNet-B0）** | 不引入 LightGBM/CatBoost（避免依赖膨胀，XGBoost 足够） |
| 实验追踪 | **自研 JSONL 登记器**（防覆盖 + SHA256 + git-sha） | 一致，不引入 MLflow |
| API | **FastAPI + uvicorn** | 一致 |
| 界面 | **Streamlit 角色化工作台（v1）** | 与报告"最终形态 React/Next.js"不同：v1 以本地可运行、单一语言栈、零构建链为优先；API 层保持前后端可分离，React 版本作为后续路线图 |
| 编排 | **Typer CLI + Makefile** | 一致，不引入编排平台 |
| LLM | **httpx OpenAI-compatible 客户端，模板降级** | 一致，不引入 RAG |
| 数据库 | **DuckDB（分析）+ Parquet（事实层）+ JSONL（审计）** | 报告建议 SQLite 做应用元数据；本项目规模下 DuckDB 同时承担，减少组件 |
| CI | **GitHub Actions + uv（lint/test/smoke）** | 一致 |
| Docker | **python:3.12-slim 多阶段 + compose（api+ui）** | 一致；**未实测**（本地 daemon 未运行），文档如实标注 |

### 为什么这些选择适配本项目

1. GB 级数据、单机、零云成本：Polars/DuckDB/Parquet 组合提供现代数据工程体验且无服务器负担；
2. 核心任务是医学影像二分类：torchvision 迁移学习在 MPS 上成熟可靠；XGBoost 提供"传统 ML on 深度学习特征"对照；
3. Streamlit 让 5 个角色视图在一个 Python 栈内快速交付，求职演示零环境摩擦；React 保留为演进方向；
4. 自研实验登记比 MLflow 更轻、更可控，且"防覆盖/哈希校验"本身就是可讲的工程质量；
5. 每个被淘汰方案（PostgreSQL/Airflow/MLflow/Kafka/K8s/RAG）都有明确的"规模不匹配"理由，避免技术堆砌。
