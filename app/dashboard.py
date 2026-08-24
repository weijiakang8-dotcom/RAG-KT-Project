"""RAG-KT diagnostic dashboard (real model/API output only).

Every number rendered here comes from the inference API
(``rag-kt serve`` / ``docker compose up``), which loads a real checkpoint
trained by the experiment protocol. If the API is unreachable or the
checkpoint is missing, the dashboard shows an explicit error - there is no
mocked fallback.
"""

from __future__ import annotations

import os

import httpx
import pandas as pd
import streamlit as st

API_URL = os.environ.get("RAG_KT_API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="RAG-KT Diagnostic Dashboard",
    page_icon="🎓",
    layout="wide",
)


@st.cache_data(ttl=30, show_spinner=False)
def api_get(path: str, params: dict | None = None):
    resp = httpx.get(f"{API_URL}{path}", params=params, timeout=30)
    resp.raise_for_status()
    return resp.json()


st.title("🎓 RAG-KT: White-box Educational Diagnostic Engine")
st.caption(f"API: `{API_URL}` — 所有数字均来自真实模型输出")

try:
    meta = api_get("/api/metadata")
except Exception as exc:  # noqa: BLE001 - surface any connectivity problem
    st.error(
        f"无法连接推理 API（{API_URL}）。\n\n"
        "请先启动服务：`uv run rag-kt serve`，或 `docker compose up`。\n\n"
        f"错误详情：{exc}"
    )
    st.stop()

experiment = meta.get("experiment") or {}
st.sidebar.header("Model")
st.sidebar.write(f"**Model:** `{meta['model']}` (seed {meta['seed']}, ratio {meta['data_ratio']})")
st.sidebar.write(f"**Dataset:** ASSIST2009 · {meta['num_users']} users · {meta['num_skills']} skills")
st.sidebar.write(f"**Checkpoint:** `{meta['checkpoint']}`")
if experiment:
    st.sidebar.write(
        f"**val AUC:** {experiment['best_val_auc']:.4f} @ epoch {experiment['best_epoch']}"
    )
    st.sidebar.write(f"**test AUC (single eval):** {experiment['test']['auc']:.4f}")

st.sidebar.header("Student")
users = api_get("/api/users", {"limit": 5000})
user_id = st.sidebar.selectbox(
    "Student ID",
    users,
    index=None,
    placeholder="Search a real student id...",
)
top_k = st.sidebar.slider("Top-K related skills", 1, 10, 3)

if not user_id:
    st.info("从左侧选择一个真实学生 ID，查看基于已训练 checkpoint 的逐题预测。")
    st.stop()

try:
    explanation = api_get(
        "/api/predict",
        {"user_id": user_id, "top_k": top_k, "num_steps": 60},
    )
except httpx.HTTPStatusError as exc:
    st.error(f"预测失败（HTTP {exc.response.status_code}）：{exc.response.text}")
    st.stop()

steps = pd.DataFrame(explanation["steps"])
steps["correct_label"] = steps["correct"].map({0: "wrong", 1: "correct"})

col1, col2 = st.columns([1.3, 1])
with col1:
    st.subheader(f"📈 逐题掌握度预测（user {user_id}，真实模型输出）")
    chart = steps.set_index("step")[["predicted_prob"]]
    st.line_chart(chart, color="#1f77b4")
    st.caption(
        f"共解释 {explanation['num_explained_steps']} 步（该学生共 "
        f"{explanation['num_observed_interactions']} 次交互）。"
    )

with col2:
    st.subheader("🎯 单步诊断")
    step_idx = st.selectbox("Step", steps["step"].tolist(), format_func=lambda s: f"step {s}")
    row = steps.loc[steps["step"] == step_idx].iloc[0]
    st.metric(
        f"P(correct) · {row['skill_name']}",
        f"{row['predicted_prob']:.1%}",
        delta="真实结果: " + ("✓" if row["correct"] == 1 else "✗"),
    )
    if "top_skills" in row and row["top_skills"]:
        st.markdown("**语义最近邻技能（MiniLM 余弦相似度）**")
        for item in row["top_skills"]:
            st.markdown(
                f"- {item['skill_name']} · similarity {item['similarity']:.3f}"
            )

st.subheader("📋 预测明细（真实输出）")
st.dataframe(
    steps[
        [
            "step",
            "skill_id",
            "skill_name",
            "correct_label",
            "predicted_prob",
        ]
    ],
    width="stretch",
    hide_index=True,
)

st.divider()
st.caption(
    f"数据校验和：{meta['dataset_sha256'][:16]}… · RAG-KT v{meta['version']} · "
    "复现协议见 docs/REPRODUCIBILITY.md"
)
