#!/usr/bin/env bash
# AuraDerm 一键演示脚本（本地、离线、确定性）。
# 覆盖：合成数据 → 治理 → 修复 → 质量报告 → 指标 → 报告 → API 冒烟。
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-.venv/bin/python}"   # 可用 PY=/path/to/python 覆盖（如 iCloud 托管目录导致的卡顿环境）


echo "==> [1/6] 生成合成演示数据（synthetic=true）"
${PY:-.venv/bin/python} -m auraderm.cli synth --seed 42

echo "==> [2/6] 治理：修复 + 标准化 + 质量评分"
${PY:-.venv/bin/python} -m auraderm.cli govern --rule-set clinic_operations

echo "==> [3/6] 质量报告（含问题台账）"
${PY:-.venv/bin/python} -m auraderm.cli quality clinic_operations > /tmp/auraderm_quality.md 2>/dev/null || true
head -30 /tmp/auraderm_quality.md

echo "==> [4/6] 分析指标（DuckDB 直查）"
${PY:-.venv/bin/python} - <<'EOF'
from auraderm.analytics.metrics import patient_summary, procedure_summary, satisfaction_summary, conversion_summary
for name, fn in [("患者", patient_summary), ("项目", procedure_summary),
                 ("满意度", satisfaction_summary), ("转化", conversion_summary)]:
    r = fn()
    print(f"[{name}] " + str({k: v for k, v in r.items() if k != 'synthetic'})[:160])
EOF

echo "==> [5/6] 生成经营分析报告"
${PY:-.venv/bin/python} -m auraderm.cli report

echo "==> [6/6] API 冒烟（health + 指标）"
${PY:-.venv/bin/python} - <<'EOF'
import uvicorn, threading, time, urllib.request, json
from auraderm.api.app import create_app
app = create_app()
from fastapi.testclient import TestClient
c = TestClient(app)
print("health:", c.get("/health").json())
print("metrics/patient:", c.get("/api/v1/metrics/patient").json().get("total_patients"))
print("LLM fallback:", c.post("/api/v1/llm/metric-question", json={"question": "满意度如何？"}).json().get("source"))
EOF

echo ""
echo "✅ 演示完成。下一步："
echo "   ${PY:-.venv/bin/python} -m auraderm.cli dashboard   # 角色化工作台"
echo "   ${PY:-.venv/bin/python} -m auraderm.cli serve       # REST API (http://127.0.0.1:8000/docs)"
echo "   ${PY:-.venv/bin/python} -m auraderm.cli train       # 真实数据训练（需先 download）"
