# RAG-KT: Retrieval-Augmented Knowledge Tracing

![CI](https://img.shields.io/github/actions/workflow/status/weijiakang8-dotcom/RAG-KT-Project/ci.yml?branch=main)
![License](https://img.shields.io/badge/license-MIT-blue)
![Python](https://img.shields.io/badge/python-3.10--3.12-blue)
![Reproducibility](https://img.shields.io/badge/reproducibility-3%20seeds%20%C2%B7%20user--level%20split%20%C2%B7%20committed%20results-brightgreen)

GitHub：<https://github.com/weijiakang8-dotcom/RAG-KT-Project>

**可解释知识追踪（Knowledge Tracing）**：以 Deep Knowledge Tracing (DKT) 为序列
基线，通过 BM25 词法检索 + sentence-transformer 语义编码把技能的先验知识注入模型，
提升冷启动（稀疏交互）场景下“下一题答对概率”预测的稳健性，并为预测提供可追溯的
教学语义理由。面向求职展示与可复现研究，代码、实验协议与文档一起交付。

> **诚实声明**：本项目基线代码与数据加载器源自
> [hcnoh/knowledge-tracing-collection-pytorch](https://github.com/hcnoh/knowledge-tracing-collection-pytorch)
> （MIT 协议，版权归 Hyungcheol Noh），数据来自 ASSISTments 2009-2010 Skill
> Builder 官方公开数据集。本项目不声称上述部分为原创，仅在基线之上增加 RAG
> 架构与生产化工程。详见 [docs/ATTRIBUTION.md](docs/ATTRIBUTION.md)。

## 架构

```mermaid
flowchart LR
    subgraph Data["Data pipeline"]
        CSV["ASSIST2009 skill_builder_data.csv<br/>(SHA256 pinned)"] --> LOADER["ASSIST2009 loader"]
        LOADER --> SEQ["Per-user interaction sequences"]
    end
    subgraph KB["Knowledge module"]
        KBJSON["math_knowledge_base.json"] --> BM25["BM25 lexical retriever"]
        KBJSON --> ENC["all-MiniLM-L6-v2 encoder"]
        ENC --> VEC["384-d per-skill vectors<br/>(cached per training run)"]
    end
    SEQ --> SPLIT["User-level train / val / test split"]
    SPLIT --> TRAIN["DKT baseline<br/>or RAG-DKT"]
    VEC --> RAGIN["Feature fusion"]
    BM25 --> RAGIN
    RAGIN --> TRAIN
    TRAIN --> METRICS["AUC / loss<br/>JSON + CSV, committed"]
    METRICS --> DASH["Streamlit diagnostic dashboard<br/>(real model output, Phase 3)"]
```

## 仓库结构

```text
.
├── src/rag_kt/            # 可安装的 Python 包（models / data_loaders / retriever / cli）
├── tests/                 # pytest 单元测试 + 端到端训练 smoke
├── scripts/               # 数据下载、知识库构建等可复现脚本
├── app/                   # Streamlit 诊断 dashboard
├── experiments/           # 配置、结果指标（JSON/CSV 入库）、checkpoints/figures（忽略）
├── docs/                  # 归属说明、复现协议
├── archive/               # v1 原型与旧脚本（历史保留，非当前结果）
├── data/                  # 数据集（git 忽略，下载脚本 + SHA256 校验）
├── Dockerfile / docker-compose.yml
└── .github/workflows/ci.yml   # lint + test + smoke
```

## 快速开始

要求：Python 3.10+（推荐 3.12），[uv](https://docs.astral.sh/uv/)，约 4-8 GB
磁盘用于依赖与数据集。

```bash
# 1. 安装依赖（含 matplotlib/seaborn 与开发工具）
uv sync --extra dev

# 2. 下载 ASSIST2009（约 79 MB，自动校验 SHA256）
uv run python scripts/download_data.py

# 3. 快速冒烟训练（1 epoch、限制用户数）
uv run rag-kt train --model_name dkt --quick --max-users 200

# 4. 查看环境与数据状态
uv run rag-kt info
```

运行测试与代码检查：

```bash
make lint
make test
make smoke
```

Docker 一键运行：

```bash
docker compose up --build
```

如果 Docker Hub 不可达（如国内网络），可用镜像源参数化构建，无需改任何文件：

```bash
BASE_IMAGE=docker.m.daocloud.io/library/python:3.12-slim \
PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
docker compose up --build
```

API 容器会复用宿主机 Hugging Face 模型缓存
（`${HF_HOME:-~/.cache/huggingface}`），避免每次重建都重新下载 MiniLM。

本地开发模式（两终端）：

```bash
uv run rag-kt serve          # 终端 1：推理 API http://127.0.0.1:8000
uv run rag-kt dashboard      # 终端 2：Streamlit http://127.0.0.1:8501
```

dashboard 只渲染 API 的真实输出：模型元数据（含 val/test AUC）、指定学生的逐题
预测曲线与单步诊断（目标技能 + MiniLM 最近邻技能）。API/checkpoint 缺失时页面
直接报错，不存在 mock 回退。

## 复现协议

实验基线在 Phase 1 落地并受测试约束，协议写在
[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md)，要点：

- 按 **user_id** 划分 train/val/test，用户序列永不跨集合；
- 固定全局 seed，每个配置至少 **3 个 seed**，报告 mean ± std；
- 用 **val** 选模型/早停，**test 每 seed 只评估一次**；
- 每次运行的配置、seed、数据校验和与指标写入
  `experiments/results/.../*.json`（CSV 聚合表一并提交）；
- `--quick` 用于冒烟，全量实验前必须先通过 quick 模式。

## 结果（Phase 1 可信基线）

协议：ASSIST2009 按 user_id 划分 70/15/15；每个配置 3 个种子
（42/2024/7）；训练 40 epochs；按 **val AUC** 选最优 epoch；**test 每 seed
仅评估一次**；设备 Apple MPS。完整逐 seed 记录见
`experiments/results/ASSIST2009/<model>/`（JSON + CSV，已随仓库提交）。

| 模型 | 数据比例 | Test AUC (mean ± std) | Test Loss (mean ± std) | 最佳 epoch 范围 |
| --- | --- | --- | --- | --- |
| DKT (baseline) | 100% | 0.8104 ± 0.0075 | 0.5104 ± 0.0015 | 23–29 |
| RAG-DKT | 100% | 0.8104 ± 0.0072 | 0.5133 ± 0.0035 | 18–27 |

> 说明：这些是当前仓库能诚实交付的数字；任何新的性能声明都必须附带相同的
> 协议元数据（split、seeds、设备、epoch），仓库内不保留“48,000x”这类未经
> 完整基准定义的表述。

## Phase 2 研究增量：冷启动与可解释性

### 数据稀疏消融

`--data_ratio` 只保留训练集中一定比例的用户（val/test 用户不变），模拟训练
数据稀缺场景。下表为 test AUC（mean ± std，3 seeds × 40 epochs，同一协议）。

| 模型 | 100% 数据 | 50% 训练用户 | 20% 训练用户 |
| --- | --- | --- | --- |
| DKT | 0.8104 ± 0.0075 | 0.8012 ± 0.0074 | 0.7870 ± 0.0083 |
| RAG-DKT | 0.8104 ± 0.0072 | 0.8018 ± 0.0076 | 0.7873 ± 0.0089 |

**诚实结论**：当前 RAG-DKT（仅语义向量融合，训练路径未使用 BM25）在三个数据
规模下与 DKT 均无统计显著差异；20% 训练用户 + 纯冷启动桶（p0）的小幅领先
（0.7925 vs 0.7897）处于噪声范围内。这是当前实现的真实局限，也是后续研究的
方向，本仓库不会把噪声差当作“RAG 显著提升”的证据。

### 冷启动前缀分析

在唯一一次 test 评估中，按“预测前已观测交互数”分桶计算 AUC：`p0`（纯冷启动，
零历史）、`p1_5`、`p6_10`、`p11_20`、`p21_50`、`p51_plus`。单类别桶报 NaN，
不编造。逐 seed 数据见各 `ratio_<x>/cold_start.csv`。

| 模型 | ratio | p0 | p1_5 | p6_10 | p11_20 | p21_50 | p51+ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DKT | 1.0 | 0.8034 | 0.7935 | 0.8137 | 0.8091 | 0.8155 | 0.8108 |
| RAG-DKT | 1.0 | 0.8026 | 0.7954 | 0.8148 | 0.8095 | 0.8157 | 0.8089 |
| DKT | 0.2 | 0.7897 | 0.7762 | 0.7925 | 0.7900 | 0.7914 | 0.7852 |
| RAG-DKT | 0.2 | 0.7925 | 0.7739 | 0.7904 | 0.7863 | 0.7925 | 0.7851 |

（3 seeds 均值；完整逐 seed 记录在仓库内 JSON/CSV。）

### 可解释性产物（真实模型/嵌入输出）

- `experiments/results/ASSIST2009/kb/nearest_skills.json`：110 个技能在
  MiniLM 语义空间中的 top-5 最近邻（余弦相似度）；
- `rag-kt explain --model_name dkt --seed 42 --user-id <id> --top-k 3 --out ...`
  对指定学生逐 step 输出真实预测概率 + 最近邻技能，供 dashboard 展示。

## 已知局限

- 数据集是 2010 年前的初中数学技能数据，领域迁移需要替换知识库与数据加载器；
- 语义编码使用 `all-MiniLM-L6-v2`，首次运行需从 Hugging Face 下载（约 90 MB）；
- 当前 dashboard 为旧版 mock 界面，Phase 3 将替换为真实模型输出（禁止假 demo）；
- `archive/` 中的旧脚本与旧图只作历史记录，不代表当前结果；
- CPU 上全量训练较慢，推荐 Apple Silicon / CUDA 机器，并先用 `--quick`。

## 归属与许可

- 上游代码：[hcnoh/knowledge-tracing-collection-pytorch](https://github.com/hcnoh/knowledge-tracing-collection-pytorch)
  (MIT, Copyright (c) 2022 Hyungcheol Noh)，许可文本保留于根目录
  [LICENSE](LICENSE)，详细归属见 [docs/ATTRIBUTION.md](docs/ATTRIBUTION.md)。
- 数据集：ASSISTments 2009-2010 Skill Builder（官方公开数据，使用需遵守
  [ASSISTments 数据条款](https://sites.google.com/site/assistmentsdata/)）。
- 本项目在 MIT 许可下发布。
