# Demo 运行手册（Demo Runbook）

> 目标：10 分钟内完成"数据治理 → 分析 → 预测 → API/UI"端到端演示。
> 环境：本机（~/.venv-auraderm，见 [limitations.md](limitations.md) 环境说明）。

## 0. 一键演示（推荐）

```bash
cd /Users/weijiakang/Desktop/my-rag-kt-project-main
PY=~/.venv-auraderm/bin/python ./scripts/run_demo.sh
```

脚本依次完成：
1. 生成合成 Aura Clinic 数据（canonical v2，synthetic=true）；
2. 执行数据治理闭环（before → 修复 → after → 对比）；
3. 生成质量报告；
4. 计算业务指标（到诊/爽约/转化/复诊/满意度/生命周期）；
5. 训练转化预测模型（合成演示）并执行单条推理；
6. API 冒烟（health + quality/run + predict/record + LLM 降级）。

## 1. 手动分步

```bash
PY=~/.venv-auraderm/bin/python

# 数据与治理
$PY -m auraderm.cli synth --seed 42
$PY -m auraderm.cli govern --rule-set clinic_canonical   # 治理闭环（before→after）
$PY -m auraderm.cli quality customers --rule-set clinic_canonical   # 单实体质量报告
$PY -m auraderm.cli report                                # 经营分析报告

# 业务预测（合成演示）
$PY -m auraderm.cli train-conversion --seed 42
$PY -m auraderm.cli predict-record

# 服务
$PY -m auraderm.cli serve        # 终端 1：http://127.0.0.1:8000/docs
$PY -m auraderm.cli dashboard    # 终端 2：http://127.0.0.1:8501
```

## 2. 演示动线（面试 10 分钟版）

| 步骤 | 动作 | 讲点 |
| --- | --- | --- |
| 1 | `run_demo.sh` | 端到端确定性闭环，核心零 LLM 依赖 |
| 2 | 打开 Dashboard → 平台总览 | 数据源/质量分/待处理问题/模型状态 |
| 3 | 数据治理页 → customers before/after | 三级状态、问题台账、治理前后分数对比 |
| 4 | 管理者 → 业务指标/生命周期 | 指标公式化、合成数据标注 |
| 5 | 客服 → 合成客户跟进 | 转化概率 + 跟进建议（仅合成） |
| 6 | 医疗专业 → 影像风险分层 | 真实模型 + 免责声明 + 非诊断定位 |
| 7 | 技术 → 系统状态/实验登记 | 审计血缘、模型版本 |
| 8 | API：`curl /api/quality/run` | REST 能力 + OpenAPI |

## 3. LLM 增强演示（可选）

```bash
export AURADERM_LLM_ENABLED=true
export AURADERM_LLM_BASE_URL=https://api.deepseek.com/v1
export AURADERM_LLM_API_KEY=sk-xxx
```
- 无 key 时：`OfflineTemplateProvider` 确定性降级（响应 `source: template`）；
- LLM 只润色聚合指标/规则文本，不参与治理、评分与预测。

## 4. 真实数据（可选）

```bash
$PY -m auraderm.cli download && $PY -m auraderm.cli verify
$PY -m auraderm.cli train --model-name efficientnet_b0 --epochs 12 --seeds 42,2024,7
$PY -m auraderm.cli registry list
```
