# 数据治理设计（Data Governance）

> 实现：`src/auraderm/governance/`（rules / detectors / engine / fixes / scoring / audit）
> 全部治理能力为确定性代码，**零 LLM 依赖**。

## 1. 治理闭环（发现 → 修复 → 再评分）

```
原始表（raw，含注入缺陷）
  → QualityEngine.run(phase=before)      # 检测 + 三级状态 + 评分 + 台账
  → run_standardization()                # 确定性修复（去重/日期/枚举/布尔/PII/孤儿/派生）
  → QualityEngine.run(phase=after)       # 再评分
  → compare_runs(before, after)          # 治理前后对比（分数/修复规则数）
  → 质量报告导出（Markdown/JSON）
```

## 2. 检测能力（11 类）

| 检测 | 说明 | 示例规则 |
| --- | --- | --- |
| missing_rate | 缺失率 | 电话缺失 ≤5% |
| unique_subset / pk | 重复/主键冲突 | 客户/预约主键唯一 |
| fk_orphan | 外键孤儿（跨表） | consultant_id 必须存在于 staff |
| type_number | 类型错误 | converted 必须可解析为布尔 |
| range | 数值范围 | 年龄 0–120、满意度 1–5 |
| outlier_iqr | IQR 异常值 | 金额 3 倍 IQR |
| category_in | 枚举异常 | 同意状态 ∈ {granted,withdrawn,pending} |
| date_format | 日期格式 | ISO 统一 |
| time_logic | 时间逻辑 | 到诊不早于预约 |
| pii | 敏感信息 | 电话/身份证/邮箱/银行卡 |
| naming | 命名规范 | snake_case |

规则集：`src/auraderm/resources/quality_rules/clinic_canonical.json`（23 条，按实体前缀路由）。

## 3. 三级状态（passed / warning / failed）

| 规则结果 | 状态 |
| --- | --- |
| 无违规 | passed |
| high 严重度违规 | failed |
| medium/low 严重度违规 | warning |

总体状态 = 任一 failed → failed；否则任一 warning → warning；否则 passed。

## 4. 质量评分

0–100 分，五维度加权：completeness(0.25) / uniqueness(0.20) / validity(0.25) /
consistency(0.15) / privacy(0.15)；规则按严重度加权（high×2 / medium×1.5 / low×1），
违规率衰减（1 − min(1, rate×10)）。详见 `governance/scoring.py`。

## 5. 问题台账与修复记录

- 每次 run 的 failed/warning 问题写入 `data/governed/data_quality_issues.parquet`
  （issue_id 唯一，防覆盖；status=open）；
- 每条问题含：来源/表/字段/类型/严重度/发现时间/建议修复；
- 修复动作记录在审计日志（输入/输出 SHA256 + 行数变化）。

## 6. 质量报告要素（可视化报告）

- 总记录数；字段完整率；重复率；异常率；规则通过率（passed/warning/failed 计数）；
- 高风险问题数（failed 规则数）；治理前后变化（score_delta、修复规则清单）；
- 导出：Markdown（CLI/API）+ 台账表（UI）+ JSON 快照（quality_runs/）。

## 7. 指标口径（公式）

| 指标 | 公式 | 数据源 |
| --- | --- | --- |
| 到诊率 | arrived 预约数 / 总预约数 | appointments |
| 爽约率 | noshow 预约数 / 总预约数 | appointments |
| 取消率 | cancelled 预约数 / 总预约数 | appointments |
| 咨询转化率 | converted=true 咨询数 / 咨询总数 | consultations |
| 复诊率 | revisit=true 随访数 / 随访总数 | follow_ups |
| 满意度均值 | mean(satisfaction)（1–5） | follow_ups |
| 不良反应率 | adverse_flag=true 随访数 / 随访总数 | follow_ups |
| 客户生命周期 | 客户→咨询→转化→治疗→复诊 各阶段 distinct 客户数 | 四表关联 |

> 所有指标为"平台可支持的业务分析指标示例"，数据为合成演示（synthetic=true）。

## 8. 验证（测试）

- 三级状态映射、外键孤儿/时间逻辑检测器、治理前后对比：`tests/test_engine_synthetic.py`；
- 指标公式（手工构造 4 条预约验证 50%/25%/25%）：`tests/test_analytics.py::test_metric_formulas`；
- API 端到端（quality run → issues → report）：`tests/test_api_v2.py`。
