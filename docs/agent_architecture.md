# 客户跟进 Agent（LangGraph）

## 状态：真实运行（LangGraph StateGraph）

```
用户需求 → planner（LLM 生成工具计划 / 离线模板计划）
  → executor（白名单只读工具，参数 schema 校验，单工具失败可恢复）
  → reflector（结果完整性检查 + 缺失提示）
  → finalizer（跟进建议 + 【人工审核】提示）
  → trace 落盘（Langfuse / 本地 JSONL 双通道）
```

## 边界（合规）
- 仅内部运营/咨询演示；仅合成 Aura Clinic 数据（synthetic=true）；
- 工具全部只读白名单（不允许任意 SQL、不允许写库、不允许改预测结果）；
- 输出不构成诊断/治疗建议；执行前需人工审核；
- LLM 不可用时离线模板跑通全流程。

## 8 个白名单工具
customer_profile / appointments / arrival_stats / followups / treatment_prefs /
satisfaction / quality_issues / metrics（白名单指标）

## Trace 字段
trace_id / session_id / input / plan / tool_calls / tool_results / reflection /
final_output / provider / model / fallback_status / created_at

## 验证
- 端到端：LLM 自主规划 3 工具 → 3/3 成功 → 反思 → 专业建议 + 人工审核提示；
- 5 项自动化测试（白名单/参数校验/失败恢复/API/审计）；离线路径全绿。

## 复现
```bash
AURADERM_ROOT_DIR=~/auraderm-runtime PYTHONPATH=src python -c "
from auraderm.agent.core import run_followup_agent
print(run_followup_agent('查看客户 C00001 的到诊和满意度，给出建议')['final_output'])"
```
