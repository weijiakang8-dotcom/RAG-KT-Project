# 演示手册（Demo）

## 1. 演示目标（求职面试用）

1. **数据工程与治理**：接入多源数据 → 质量检测（缺失/重复/类型/范围/异常值/类别/日期/PII）→ 评分 → 修复 → 再评分 → 血缘审计；
2. **分析能力**：DuckDB 直查指标（客户/项目/满意度/转化/趋势）+ 报告生成；
3. **机器学习**：真实数据训练的恶性风险分层模型 + 严谨评估（CI/校准/阈值/公平性/外部验证）；
4. **AI 应用**：LLM 指标问答与质量解释（可降级演示：拔掉 key 看模板回退）；
5. **工程规范**：CLI、API、测试、CI、Docker、实验登记、文档。

## 2. 快速演示路径（5 分钟，离线）

```bash
./scripts/run_demo.sh
```
依次演示：合成数据生成 → 治理评分 → 质量报告 → 指标 → 报告 → API 冒烟。

## 3. 完整演示路径（30 分钟，需真实数据已下载）

```bash
# 0) 状态
.venv/bin/python -m auraderm.cli info
.venv/bin/python -m auraderm.cli verify            # 数据完整性

# 1) 数据治理演示
.venv/bin/python -m auraderm.cli quality clinic_operations          # 脏数据问题台账
.venv/bin/python -m auraderm.cli govern --rule-set clinic_operations # 修复+再评分
.venv/bin/python -m auraderm.cli dict-all                            # 数据字典

# 2) 分析演示
.venv/bin/python -m auraderm.cli report

# 3) 模型演示（已训练时）
.venv/bin/python -m auraderm.cli registry list                       # 实验登记
.venv/bin/python -m auraderm.cli predict data/raw/fitzpatrick17k_atlas/images/<md5>.jpg

# 4) 服务演示
.venv/bin/python -m auraderm.cli serve        # 终端1: http://127.0.0.1:8000/docs
.venv/bin/python -m auraderm.cli dashboard    # 终端2: http://127.0.0.1:8501
```

## 4. 角色化工作台导览（Streamlit）

| 角色 | 看什么 |
| --- | --- |
| 管理者 | 首页概览、分析指标（月度趋势/满意度） |
| 运营/数据 | 数据治理（问题台账、质量分）、数据字典、标准化演示 |
| 咨询师/客服 | 分析指标（客户/转化）、LLM 助手（指标问答） |
| 医生/专业 | 风险预测（上传图像）、模型评估（ROC/校准/公平性） |
| 技术 | 系统状态（数据版本/审计/实验/环境） |

## 5. LLM 增强演示（可选）

```bash
export AURADERM_LLM_ENABLED=true
export AURADERM_LLM_BASE_URL=https://api.deepseek.com/v1   # 任意 OpenAI-compatible
export AURADERM_LLM_API_KEY=sk-xxx
export AURADERM_LLM_MODEL=deepseek-chat
```
- 无 key 时：LLM 助手自动显示"未启用 → 确定性模板"，问答仍可用；
- 有 key 时：响应 `source: "llm"`，内容仅润色聚合指标，不接触原始数据。

## 6. 演示话术要点（诚实表达）

- "这是数据治理 + 分析 + 预测的完整闭环，核心路径完全确定性、离线可跑"；
- "预测任务使用真实公开数据（Nature Scientific Data 2025 发布的修正版数据集），严格 3 seeds + 置信区间 + 外部验证"；
- "合成数据只用于工作台演示，训练与指标只用真实数据"；
- "Docker/公网部署为交付形态，本机未实测 Docker（如实说明）"；
- "任何输出都不是诊断，需专业人员复核（这是合规红线，也是加分项）"。
