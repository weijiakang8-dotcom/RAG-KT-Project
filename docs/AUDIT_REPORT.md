# 阶段 0：仓库审计报告

> 日期：2025-08（重构启动时）
> 对象：`/Users/weijiakang/Desktop/my-rag-kt-project-main`（GitHub: `weijiakang8-dotcom/RAG-KT-Project`）
> 目的：记录重构前仓库状态、环境事实、可复用资产与迁移保护策略，作为后续所有决策的可追溯基线。

## 1. 仓库状态

| 项目 | 状态 |
| --- | --- |
| 本地 HEAD | `159e019 fix: restore 3-seed DKT 100% result CSVs; drop stale mock dashboard note` |
| 远端 main | `2c4d174`（与本地提交历史不同，但树哈希一致，文件内容一致） |
| 工作树 | 干净（审计开始时） |
| 分支 | `main`（单分支） |
| 历史策略 | 不 force push、不破坏既有历史；远端提交通过普通 fetch/merge 方式整合 |

## 2. 既有测试

审计开始时运行：

```bash
PYTHONPATH=src .venv/bin/python -m pytest -q
```

结果：**21 个测试全部通过**（覆盖数据加载、模型、切分、实验登记、API、CLI、解释器、端到端 smoke）。这些测试属于旧 RAG-KT 项目，随项目归档至 `legacy/rag_kt_v1/tests/`，不再作为新项目测试运行。

## 3. 环境事实

| 项目 | 事实 |
| --- | --- |
| 系统 | macOS，Apple Silicon（M1），16GB RAM，磁盘剩余约 13GB（审计时） |
| Python | 3.12.14（`.venv`，uv 管理，无 pip 命令，用 `uv pip` / `uv run`） |
| 包管理 | `uv 0.12.5` 可用；`pypi.org`、清华/阿里镜像均可达 |
| 模型加速 | `torch 2.13.0`，`torch.backends.mps.is_available() == True` |
| 已有依赖 | torch/numpy/pandas 3.0.5/scikit-learn/streamlit/fastapi/uvicorn/httpx/matplotlib/seaborn/pytest/ruff/typer/pydantic/pyarrow/altair/sentence-transformers |
| 新增依赖 | polars 1.44 / duckdb 1.5.5 / pandera 0.32 / xgboost 3.4 / torchvision 0.28 / openpyxl / pydantic-settings / python-multipart / pillow（已装入 `.venv`） |
| 网络 | `huggingface.co` 直连不通；`hf-mirror.com` 可达；`api.github.com`/`raw.githubusercontent.com`/`zenodo.org`/`www.kaggle.com` 可达；`pypi.org` 可达；`drive.google.com` 不可达；`dermaamin.com` 已暂停服务；`atlasdermatologico.com.br` 可达 |
| Docker | daemon 未运行（交付物中的 Docker 配置需标注验证状态） |
| HF 缓存 | `~/.cache/huggingface` 1.2GB（MiniLM 等模型缓存） |

## 4. 原项目结构与可复用资产

原项目（RAG-KT，v1.0.0）：

```
src/rag_kt/            # 可安装包：DKT/RAG-DKT 模型、ASSIST2009 加载器、BM25/语义检索、CLI/API/实验登记
tests/                 # 21 个测试
app/dashboard.py       # Streamlit 诊断面板
scripts/               # 数据下载、知识库构建
experiments/           # 配置、结果 JSON/CSV、checkpoints/figures（部分入库）
docs/                  # ATTRIBUTION、REPRODUCIBILITY
archive/               # 更早的 v1 原型（已历史化）
data/ASSIST2009        # 真实数据（gitignored，83MB）
ckpts/                 # 旧 checkpoint（gitignored）
```

**可复用的工程经验**（保留并延续到新项目）：

1. 实验协议：按实体（用户）切分、多 seed、val 选优、test 只评一次、结果 JSON/CSV 入库且随仓库提交；
2. 实验登记表：每次运行的配置/seed/数据校验和/指标落盘，`--quick` 冒烟模式；
3. API（FastAPI）+ 真实模型输出、无 mock 回退的设计原则；
4. 结果不可静默覆盖、失败实验不隐藏的纪律；
5. 数据下载脚本 + SHA256 校验 + 许可证说明的规范；
6. `--quick` 模式、Makefile、Dockerfile 参数化镜像源、CI 工作流结构。

**应归档而非复用的部分**：DKT/RAG-DKT 模型、ASSIST2009 数据加载器、BM25/语义检索、知识库 JSON、旧 dashboard。

## 5. 旧项目核心结论（保留为负面证据）

旧项目 README 明确记录（本重构不修改这些历史事实）：

- DKT（baseline）与 RAG-DKT 在 ASSIST2009 上 Test AUC 分别为 `0.8104 ± 0.0075` 与 `0.8104 ± 0.0072`，**无统计显著差异**；
- BM25 实际未进入训练路径；20% 训练用户下的"冷启动增益"处于噪声范围；
- 结论："本仓库不会把噪声差当作 RAG 显著提升的证据"。

这些诚实结论是新项目选型的重要依据：**不再围绕教育知识追踪做无意义迭代**，将研究价值转移到"数据治理 + 真实医学影像任务"方向。

## 6. 迁移保护策略（已执行）

| 动作 | 结果 |
| --- | --- |
| 旧包 `src/rag_kt` → `legacy/rag_kt_v1/src/rag_kt/` | git mv（历史保留） |
| 旧测试 → `legacy/rag_kt_v1/tests/` | git mv |
| 旧 dashboard/scripts/docs → `legacy/rag_kt_v1/` | git mv |
| 旧 README/pyproject/Dockerfile/docker-compose 副本 → `legacy/rag_kt_v1/` | 副本保留 |
| `archive/`、`experiments/results/ASSIST2009`、`ckpts/`、`data/ASSIST2009` | **不动、不删** |
| 旧实验证据（JSON/CSV/图） | 保持原位，随仓库保留 |

新项目全部使用新的包名与目录（`src/auraderm/`），与旧项目完全隔离；旧项目可通过 `legacy/rag_kt_v1/` 内的 README 与独立 pyproject 独立复现。

## 7. 审计结论

1. 原项目工程规范合格、结论诚实，但研究价值有限（RAG-DKT 无显著增益），符合重构前提；
2. 本地环境完全支持新的技术栈（Python 3.12 + uv + MPS + 全部新增依赖已验证安装）；
3. 网络条件支持真实数据下载（HF 镜像、Zenodo、GitHub raw、atlasdermatologico），但部分原始站点（dermaamin、Google Drive）不可达——数据集选择必须基于"实际可下载性"验证，详见 [DATASET_RESEARCH.md](DATASET_RESEARCH.md)；
4. 旧项目证据完整归档，历史可追溯，不删除任何研究产出。
