#!/usr/bin/env bash
# AuraDerm 一键演示脚本（本地、离线、确定性）。
# 覆盖：合成数据 → 数据治理闭环 → 质量报告 → 业务指标 → 业务预测 → API/UI 冒烟。
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-.venv/bin/python}"   # 可用 PY=/path/to/python 覆盖（如 iCloud 托管目录导致的卡顿环境）

echo "==> [1/8] 生成合成 Aura Clinic 数据（canonical v2，synthetic=true）"
${PY:-.venv/bin/python} -m auraderm.cli synth --seed 42

echo "==> [2/8] 数据治理闭环（before → 修复 → after → 对比）"
${PY:-.venv/bin/python} -m auraderm.cli govern --rule-set clinic_canonical

echo "==> [3/8] 质量报告（含问题台账）"
${PY:-.venv/bin/python} -m auraderm.cli quality customers --rule-set clinic_canonical > /tmp/auraderm_quality.md 2>/dev/null || true
head -22 /tmp/auraderm_quality.md

echo "==> [4/8] 业务指标（DuckDB 直查，合成演示）"
${PY:-.venv/bin/python} - <<'EOF'
from auraderm.analytics.metrics import appointments_summary, conversion_summary, followups_summary, customer_lifecycle
for name, fn in [("预约(到诊/爽约)", appointments_summary), ("转化", conversion_summary),
                 ("随访(复诊/满意度)", followups_summary)]:
    r = fn()
    print(f"[{name}] " + str({k: v for k, v in r.items() if k not in ('synthetic', 'status_distribution', 'by_clinic', 'by_department', 'satisfaction_distribution', 'by_result', 'by_consult_type', 'by_focus_area')})[:160])
print("[生命周期] " + str([(s['stage'], s['rate']) for s in customer_lifecycle().get('funnel', [])])[:160])
EOF

echo "==> [5/8] 业务预测（合成演示：转化预测，synthetic=true）"
${PY:-.venv/bin/python} -m auraderm.cli train-conversion --seed 42 2>&1 | grep -E '"auc"|synthetic' | head -3
${PY:-.venv/bin/python} -m auraderm.cli predict-record 2>&1 | grep -E 'probability|risk_level|disclaimer' | head -3

echo "==> [6/8] 生成经营分析报告"
${PY:-.venv/bin/python} -m auraderm.cli report

echo "==> [7/8] API v2 冒烟（quality/run + analytics + predict/record + LLM 降级）"
${PY:-.venv/bin/python} - <<'EOF'
from auraderm.api.app import create_app
from fastapi.testclient import TestClient
c = TestClient(create_app())
print("health:", c.get("/health").json().get("status"))
qr = c.post("/api/quality/run", json={"entity": "customers", "rule_set": "clinic_canonical", "phase": "before"})
print("quality/run:", qr.status_code, "score=", qr.json().get("score"), "status=", qr.json().get("status"))
print("analytics/overview:", c.get("/api/analytics/overview").json().get("total_records"))
rr = c.post("/api/predict/record", json={"record": {"age_group": "26-35", "gender": "female", "source_channel": "微信",
    "consent_status": "granted", "consult_type": "初诊", "focus_area": "面部", "n_appointments": 2,
    "n_arrived": 2, "n_noshow": 0, "n_treatments": 1, "risk_flags": None, "need_tags": "祛斑"}})
print("predict/record:", rr.status_code, "prob=", rr.json().get("probability"), "synthetic=", rr.json().get("synthetic"))
llm = c.post("/api/v1/llm/metric-question", json={"question": "满意度如何？"})
print("LLM fallback:", llm.json().get("source"))
EOF

echo "==> [8/8] 目录与产物清单"
ls data/synthetic/governed/ | head -6
ls data/governed/quality_runs/ | tail -3
echo "测试：${PY:-.venv/bin/python} -m pytest -q（当前 $(ls tests/test_*.py | wc -l | tr -d ' ') 个测试文件）"

echo ""
echo "✅ 演示完成。下一步："
echo "   ${PY:-.venv/bin/python} -m auraderm.cli dashboard   # 六角色工作台 (http://127.0.0.1:8501)"
echo "   ${PY:-.venv/bin/python} -m auraderm.cli serve       # REST API (http://127.0.0.1:8000/docs)"
echo "   ${PY:-.venv/bin/python} -m auraderm.cli train       # 真实影像模型训练（需先 download）"
echo "   演示手册：docs/demo_runbook.md"
