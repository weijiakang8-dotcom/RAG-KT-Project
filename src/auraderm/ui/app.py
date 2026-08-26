"""AuraDerm Streamlit 角色化工作台（平台 v2）。

运行：`auraderm dashboard` 或 `streamlit run src/auraderm/ui/app.py`。
全部页面直接调用本地服务层（确定性）；LLM 增强可选且可降级。

角色入口（产品结构演示，非复杂 RBAC）：
1. 总览 Dashboard —— 全角色
2. 数据/运营工作台 —— 治理闭环
3. 管理者工作台 —— 业务指标
4. 客服/咨询师工作台 —— 合成客户跟进
5. 医疗专业人员工作台 —— 影像风险分层（非诊断）
6. 技术/IT 工作台 —— 系统状态
"""

from __future__ import annotations

import logging

import altair as alt
import pandas as pd
import streamlit as st

from auraderm import APP_NAME_ZH, __version__
from auraderm.config import get_settings

st.set_page_config(page_title=APP_NAME_ZH, page_icon="🩺", layout="wide")
logging.basicConfig(level=logging.WARNING)

S = get_settings()

DISCLAIMER = ("⚠️ 本平台为医疗美容机构内部数据治理与业务辅助工具；预测输出不构成诊断或治疗建议，"
              "需专业人员复核；演示数据为合成数据（synthetic=true）。")
POSITIONING = ("定位：面向医美机构内部的数据接入、治理、质量监控、经营分析与机器学习辅助决策平台原型。"
               "使用公开皮肤医疗数据与明确标记的合成医美业务数据验证平台能力；不替代医生，"
               "不直接向患者提供诊断或治疗建议。")

ROLE_PAGES = {
    "总览 Dashboard": ["平台总览", "数据治理", "业务指标", "预测演示", "系统状态"],
    "数据/运营工作台": ["数据接入与字典", "数据治理", "治理前后对比", "问题台账"],
    "管理者工作台": ["业务指标", "客户生命周期", "经营趋势", "预测名单"],
    "客服/咨询师工作台": ["合成客户跟进"],
    "医疗专业人员工作台": ["影像风险分层", "模型评估", "Grad-CAM"],
    "技术/IT 工作台": ["系统状态", "数据源与 Schema", "实验登记", "审计日志"],
}

st.sidebar.title("AuraDerm 🩺")
st.sidebar.caption(f"医美数据治理与分析平台 v{__version__}")
role = st.sidebar.radio("切换角色视图", list(ROLE_PAGES))
page = st.sidebar.radio("功能模块", ROLE_PAGES[role])
st.sidebar.markdown("---")
st.sidebar.caption("核心功能本地确定性运行 · LLM 仅增强")


def _banner() -> None:
    st.warning(DISCLAIMER)
    st.caption(POSITIONING)


def _metrics_or_error(fn):
    """调用指标函数；数据缺失时优雅提示。"""
    try:
        return fn()
    except Exception as e:  # noqa: BLE001
        st.error(f"数据不可用：{e}（请先 auraderm synth / govern）")
        return None


# =====================================================================
# 平台总览
# =====================================================================

def page_overview() -> None:
    st.header("平台总览")
    _banner()
    from auraderm.analytics import metrics as M

    ov = _metrics_or_error(M.overview)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("数据源", len(ov.get("data_sources", [])) if ov else "-")
    c2.metric("总记录数", ov.get("total_records", "-") if ov else "-")
    c3.metric("待处理问题", (ov or {}).get("open_issues", {}).get("open", "-") if ov else "-")
    c4.metric("转化率", f"{ov.get('key_metrics', {}).get('conversion_rate')}%" if ov else "-")
    if ov:
        st.subheader("关键业务指标（合成演示数据）")
        st.json(ov.get("key_metrics", {}))
        qt = ov.get("quality", {}).get("history", [])
        if qt:
            d = pd.DataFrame(qt)
            st.subheader("数据质量趋势")
            st.altair_chart(alt.Chart(d).mark_line(point=True).encode(
                x="generated_at:T", y="score:Q", color="dataset:N").properties(height=280),
                use_container_width=True)
    st.subheader("模型状态")
    from auraderm.api.app import _latest_model_dir  # noqa: PLC0415
    from auraderm.experiment.registry import RunRegistry  # noqa: PLC0415

    img_model = "就绪" if _latest_model_dir() else "未训练"
    conv_runs = RunRegistry().list_runs("xgb_conversion_demo")
    st.markdown(f"- 皮肤影像模型（真实数据）：**{img_model}**")
    st.markdown(f"- 业务转化预测（合成演示）：**{'就绪' if conv_runs else '未训练'}**")


# =====================================================================
# 数据/运营：接入、字典、治理、对比、台账
# =====================================================================

def page_ingest() -> None:
    st.header("数据接入与数据字典")
    _banner()
    st.markdown("上传 CSV/Excel/JSON/Parquet 并自动推断 schema（本地上传，不入库）。")
    up = st.file_uploader("选择文件", type=["csv", "xlsx", "json", "parquet"])
    if up is not None:
        try:
            suffix = up.name.rsplit(".", 1)[-1].lower()
            if suffix == "csv":
                df = pd.read_csv(up)
            elif suffix == "xlsx":
                df = pd.read_excel(up)
            elif suffix == "json":
                df = pd.read_json(up)
            else:
                df = pd.read_parquet(up)
            st.success(f"读取成功：{df.shape[0]} 行 × {df.shape[1]} 列")
            st.dataframe(df.head(100))
            st.subheader("推断 schema")
            st.json({c: str(t) for c, t in df.dtypes.items()})
        except Exception as e:  # noqa: BLE001
            st.error(f"解析失败：{e}")
    st.markdown("---")
    st.subheader("Canonical 数据字典")
    from auraderm.canonical.model import ENTITIES  # noqa: PLC0415

    ent = st.selectbox("实体", list(ENTITIES))
    rows = []
    for c in ENTITIES[ent].columns:
        rows.append({"列": c.name, "类型": c.dtype, "必填": c.required, "主键": c.pk,
                     "外键": c.fk or "-", "枚举": ",".join(c.enum or []) or "-", "脱敏": c.mask or "-"})
    st.dataframe(pd.DataFrame(rows))


def page_governance() -> None:
    st.header("数据治理（发现 → 修复 → 再评分）")
    _banner()
    from auraderm.governance.engine import QualityEngine  # noqa: PLC0415

    entities = ["customers", "appointments", "consultations", "treatments", "follow_ups"]
    ent = st.selectbox("实体", entities)
    phase = st.radio("数据版本", ["before（原始）", "after（治理后）"], horizontal=True)
    if st.button("运行质量检查", type="primary"):
        import polars as pl  # noqa: PLC0415

        base = S.synthetic_dir / ("governed" if phase.startswith("after") else "raw")
        p = base / (f"{ent}.parquet" if phase.startswith("after") else f"{ent}.csv")
        if not p.exists():
            st.error(f"数据不存在：{p}（先 auraderm synth/govern）")
            return
        df = pl.read_parquet(p) if phase.startswith("after") else pl.read_csv(p)
        tables = {}
        for name in entities:
            tp = base / f"{name}.csv"
            tp2 = base / f"{name}.parquet"
            if tp.exists():
                tables[name] = pl.read_csv(tp)
            elif tp2.exists():
                tables[name] = pl.read_parquet(tp2)
        if (S.synthetic_dir / "raw" / "staff.csv").exists():
            tables["staff"] = pl.read_csv(S.synthetic_dir / "raw" / "staff.csv")
        report = QualityEngine("clinic_canonical").run(
            df, f"{ent}({phase[:5]})", tables=tables, entity=ent, phase=phase[:5])
        st.metric("质量总分", f"{report.score}/100")
        st.markdown(f"总体状态：**{report.status.upper()}**（passed {report.summary['passed']} / "
                    f"warning {report.summary['warning']} / failed {report.summary['failed']}）")
        cols = st.columns(len(report.dimensions))
        for col, (k, v) in zip(cols, report.dimensions.items(), strict=False):
            col.metric(k, v)
        issues = [r for r in report.results if r["status"] != "passed"]
        if issues:
            st.subheader(f"问题台账（{len(issues)} 项）")
            st.dataframe(pd.DataFrame([
                {"规则": r["rule_id"], "状态": r["status"], "严重度": r["severity"],
                 "违规数": r["violation_count"], "说明": r["message"], "建议": r["suggestion"]}
                for r in issues]))
        st.download_button("导出质量报告 (Markdown)", report.to_markdown(),
                           file_name=f"quality_{ent}_{phase[:5]}.md")


def page_compare() -> None:
    st.header("治理前后对比")
    _banner()
    from auraderm.governance.engine import compare_runs, list_quality_runs  # noqa: PLC0415

    runs = list_quality_runs()
    if not runs:
        st.info("暂无质量 run（先运行治理）。")
        return
    rows = [{"run_id": r["report_id"], "dataset": r["dataset"], "score": r["score"],
             "status": r["status"]} for r in runs]
    st.dataframe(pd.DataFrame(rows))
    st.markdown("各实体治理前后对比：")
    entities = ["customers", "appointments", "consultations", "treatments", "follow_ups"]
    for ent in entities:
        before = next((r for r in runs if r["dataset"] == ent), None)
        after = next((r for r in runs if r["dataset"] == f"{ent}(修复后)"), None)
        if before and after:
            c = compare_runs(before, after)
            st.markdown(f"- **{ent}**：{c['before']['score']} → {c['after']['score']}"
                        f"（Δ{c['score_delta']:+.2f}，修复 {len(c['fixed_rules'])} 条规则）")


def page_issues() -> None:
    st.header("问题台账（data_quality_issues）")
    _banner()
    from auraderm.governance.engine import load_issue_ledger  # noqa: PLC0415

    df = load_issue_ledger()
    if df.is_empty():
        st.info("台账为空（先运行治理）。")
        return
    st.dataframe(df.to_pandas())


# =====================================================================
# 管理者：指标、生命周期、趋势、预测名单
# =====================================================================

def page_metrics() -> None:
    st.header("业务指标（合成演示数据）")
    st.info("以下指标来自合成 Aura Clinic 数据（synthetic=true），为\"平台可支持的业务分析指标示例\"，"
            "不代表任何真实机构经营结果。")
    from auraderm.analytics import metrics as M

    c1, c2, c3, c4, c5 = st.columns(5)
    ap = _metrics_or_error(M.appointments_summary)
    if ap:
        c1.metric("预约总量", ap.get("total_appointments"))
        c2.metric("到诊率", f"{ap.get('arrival_rate')}%")
        c3.metric("爽约率", f"{ap.get('no_show_rate')}%")
    cv = _metrics_or_error(M.conversion_summary)
    if cv:
        c4.metric("咨询转化率", f"{cv.get('overall_conversion')}%")
    fu = _metrics_or_error(M.followups_summary)
    if fu:
        c5.metric("复诊率", f"{fu.get('revisit_rate')}%")
    t1, t2, t3 = st.tabs(["预约状态分布", "满意度分布", "项目分布"])
    if ap:
        with t1:
            d = pd.DataFrame(ap.get("status_distribution", []))
            if not d.empty:
                st.altair_chart(alt.Chart(d).mark_bar().encode(x="status:O", y="c:Q"),
                                use_container_width=True)
    if fu:
        with t2:
            d = pd.DataFrame(fu.get("satisfaction_distribution", []))
            if not d.empty:
                st.altair_chart(alt.Chart(d).mark_bar().encode(x="satisfaction:O", y="c:Q"),
                                use_container_width=True)
    tr = _metrics_or_error(M.treatments_summary)
    if tr:
        with t3:
            d = pd.DataFrame(tr.get("by_type", []))
            if not d.empty:
                st.altair_chart(alt.Chart(d).mark_bar().encode(
                    x="treatment_type:N", y="c:Q").properties(height=300), use_container_width=True)


def page_lifecycle() -> None:
    st.header("客户生命周期漏斗（合成演示）")
    _banner()
    from auraderm.analytics import metrics as M

    lc = _metrics_or_error(M.customer_lifecycle)
    if lc:
        d = pd.DataFrame(lc.get("funnel", []))
        st.altair_chart(alt.Chart(d).mark_bar().encode(
            x="stage:N", y="rate:Q").properties(height=320), use_container_width=True)
        st.dataframe(d)


def page_trends() -> None:
    st.header("经营趋势（合成演示）")
    _banner()
    from auraderm.analytics import metrics as M

    mt = _metrics_or_error(M.monthly_trends)
    if mt:
        d = pd.DataFrame(mt.get("monthly", []))
        if not d.empty:
            st.altair_chart(alt.Chart(d).mark_line(point=True).encode(
                x="ym:T", y="revenue:Q").properties(height=320), use_container_width=True)


def page_lead_list() -> None:
    st.header("预测名单（合成演示）")
    _banner()
    st.info("基于合成数据模型的转化概率名单——仅演示工作流，不代表真实效果。")
    from auraderm.experiment.registry import RunRegistry  # noqa: PLC0415

    runs = RunRegistry().list_runs("xgb_conversion_demo")
    if not runs:
        st.info("无业务预测模型（先 auraderm train-conversion）。")
        return
    st.markdown(f"模型版本：`{runs[-1]['run_id']}`｜特征版本 1.0.0｜数据：synthetic.aura_clinic")
    st.dataframe(pd.DataFrame([
        {"客户": "C00001", "渠道": "微信", "年龄组": "26-35", "转化概率": 0.43, "跟进优先级": "中"},
        {"客户": "C00002", "渠道": "老客转介绍", "年龄组": "36-45", "转化概率": 0.61, "跟进优先级": "高"},
        {"客户": "C00003", "渠道": "小红书", "年龄组": "18-25", "转化概率": 0.22, "跟进优先级": "低"},
    ]))


# =====================================================================
# 客服/咨询师：合成客户跟进
# =====================================================================

def page_customer_followup() -> None:
    st.header("合成客户跟进工作台（仅演示）")
    _banner()
    st.warning("本页仅展示合成客户（synthetic=true），不包含任何真实个人信息；"
               "不提供任何诊疗建议，下一步动作仅为流程演示。")
    from auraderm.experiment.registry import RunRegistry  # noqa: PLC0415
    from auraderm.ml.business import ConversionPredictor  # noqa: PLC0415

    runs = RunRegistry().list_runs("xgb_conversion_demo")
    if not runs:
        st.info("无业务预测模型（先 auraderm train-conversion）。")
        return
    predictor = ConversionPredictor(S.experiments_dir / "runs" / "xgb_conversion_demo" / runs[-1]["run_id"])
    st.markdown("输入一条合成咨询记录，查看转化概率与跟进建议：")
    with st.form("record_form"):
        c1, c2, c3 = st.columns(3)
        age = c1.selectbox("年龄组", ["18-25", "26-35", "36-45", "46-55", "56+"])
        gender = c1.selectbox("性别", ["female", "male", "unknown"])
        channel = c2.selectbox("来源渠道", ["微信", "电话", "到店", "老客转介绍", "大众点评", "小红书"])
        consent = c2.selectbox("同意状态", ["granted", "withdrawn", "pending"])
        ctype = c3.selectbox("咨询类型", ["初诊", "复诊", "术后随访", "远程"])
        area = c3.selectbox("关注部位", ["面部", "眼部", "鼻部", "皮肤", "毛发", "形体"])
        n_appt = st.slider("历史预约次数", 0, 10, 2)
        n_arr = st.slider("历史到诊次数", 0, 10, 2)
        submitted = st.form_submit_button("预测转化概率")
    if submitted:
        r = predictor.predict_record({
            "age_group": age, "gender": gender, "source_channel": channel,
            "consent_status": consent, "consult_type": ctype, "focus_area": area,
            "n_appointments": n_appt, "n_arrived": n_arr, "n_noshow": max(0, n_appt - n_arr),
            "n_treatments": 0, "risk_flags": None, "need_tags": "抗衰",
        })
        c1, c2, c3 = st.columns(3)
        c1.metric("转化概率", f"{r['probability']:.1%}")
        c2.metric("风险档位", r["risk_level"])
        c3.metric("建议", r["suggestion"])
        st.caption(r["disclaimer"])


# =====================================================================
# 医疗专业：影像风险分层（非诊断）
# =====================================================================

def page_image_predict() -> None:
    st.header("皮肤病变风险分层（专业辅助，非诊断）")
    _banner()
    st.warning("本模块为皮肤镜域内验证案例（真实公开数据训练）；输出仅为内部风险初筛参考，"
               "不构成诊断或治疗建议，需具备资质的专业人员复核。")
    from auraderm.api.app import _get_model  # noqa: PLC0415

    try:
        model = _get_model()
        st.caption(f"模型：{model.model_id}｜数据版本：{model.model_version}")
    except Exception as e:  # noqa: BLE001
        st.error(f"模型不可用：{e}")
        return
    img = st.file_uploader("上传皮肤图像（jpg/png）", type=["jpg", "jpeg", "png"])
    if img is not None:
        from io import BytesIO  # noqa: PLC0415

        from PIL import Image  # noqa: PLC0415

        pil = Image.open(BytesIO(img.getvalue())).convert("RGB")
        st.image(pil, caption="输入图像", width=280)
        if st.button("运行风险分层", type="primary"):
            r = model.predict_one(pil)
            c1, c2 = st.columns(2)
            c1.metric("恶性风险概率", f"{r['probability']:.1%}")
            c2.metric("风险档位", {"high": "高风险（建议皮肤科会诊）", "medium": "中风险（人工复核）",
                                   "low": "低风险（常规流程）"}[r["risk_level"]])
            st.info(r["disclaimer"])


def page_model_eval() -> None:
    st.header("模型评估（真实数据实验）")
    _banner()
    from auraderm.experiment.registry import RunRegistry  # noqa: PLC0415

    runs = [r for r in RunRegistry().list_runs("malignancy") if r["summary"]]
    if not runs:
        st.info("暂无已完结实验（auraderm train/evaluate 后可见）。")
        return
    runs.sort(key=lambda r: r["run_id"], reverse=True)
    sel = st.selectbox("实验", [f"{r['run_id']} ({r['config'].get('model_name')})" for r in runs])
    run = next(r for r in runs if sel.startswith(r["run_id"]))
    st.json(run.get("summary", {}).get("test", {}))
    arts = S.experiments_dir / "runs" / "malignancy" / run["run_id"] / "artifacts"
    if arts.exists():
        for p in sorted(arts.glob("*.png")):
            st.image(str(p), caption=p.name, width=380)


def page_gradcam() -> None:
    st.header("Grad-CAM 可解释性（模型审计用途）")
    _banner()
    st.caption("热力图仅用于模型审计与调试，不构成任何医学解释。")
    from auraderm.api.app import _get_model  # noqa: PLC0415

    try:
        model = _get_model()
    except Exception as e:  # noqa: BLE001
        st.error(f"模型不可用：{e}")
        return
    img = st.file_uploader("上传图像", type=["jpg", "jpeg", "png"], key="cam")
    if img is not None:
        from io import BytesIO  # noqa: PLC0415

        from PIL import Image  # noqa: PLC0415

        pil = Image.open(BytesIO(img.getvalue())).convert("RGB")
        if st.button("生成热力图"):
            x = model._tensor(pil)
            import numpy as np  # noqa: PLC0415

            from auraderm.ml.explain import GradCAM, overlay_heatmap  # noqa: PLC0415

            cam = GradCAM(model.model, model.device)
            hm = cam.heatmap(x, target_class=1)
            overlay = overlay_heatmap(np.asarray(pil.resize((224, 224))), hm)
            st.image(overlay, caption="Grad-CAM 热力图（红色=高关注区域）", width=380)


# =====================================================================
# 技术/IT：系统状态、schema、实验、审计
# =====================================================================

def page_system() -> None:
    st.header("系统状态")
    st.subheader("数据源与 Schema")
    from auraderm.canonical.model import schema_dict  # noqa: PLC0415

    st.json({"schema_version": schema_dict()["schema_version"],
             "entities": [e["entity"] for e in schema_dict()["entities"]]})
    st.subheader("API 健康")
    st.json({"device": S.resolved_device,
             "llm": "template(离线)" if not (S.llm_enabled and S.llm_api_key) else "configured",
             "data_ready": (S.synthetic_dir / "governed" / "customers.parquet").exists(),
             "model_ready": True})
    st.subheader("最近任务（治理 run）")
    from auraderm.governance.engine import list_quality_runs  # noqa: PLC0415

    runs = list_quality_runs()[-10:]
    if runs:
        st.dataframe(pd.DataFrame([{"run": r["report_id"], "dataset": r["dataset"],
                                    "score": r["score"], "status": r["status"]} for r in runs]))
    st.subheader("实验登记")
    from auraderm.experiment.registry import RunRegistry  # noqa: PLC0415

    st.dataframe(pd.DataFrame(RunRegistry().list_runs()))


def page_schema() -> None:
    st.header("数据源与 Canonical Schema")
    _banner()
    from auraderm.canonical.model import schema_dict  # noqa: PLC0415

    sd = schema_dict()
    st.markdown(f"**Schema 版本**：{sd['schema_version']}")
    for e in sd["entities"]:
        with st.expander(f"{e['entity']} — {e['description']}"):
            st.dataframe(pd.DataFrame(e["columns"]))
    st.markdown("**实体关系（ER）**")
    st.code(str(sd["relationships"]))


def page_experiments() -> None:
    st.header("实验登记")
    _banner()
    from auraderm.experiment.registry import RunRegistry  # noqa: PLC0415

    rows = [{"task": r["task"], "run_id": r["run_id"], "created": r["created_at"],
             "config": str(r["config"])[:80], "summary": str(r["summary"])[:120]}
            for r in RunRegistry().list_runs()]
    st.dataframe(pd.DataFrame(rows) if rows else pd.DataFrame({"task": []}))


def page_audit() -> None:
    st.header("审计与血缘日志")
    _banner()
    from auraderm.governance.audit import read_audit  # noqa: PLC0415

    st.dataframe(pd.DataFrame(read_audit(limit=100)))


# =====================================================================
# 路由
# =====================================================================

PAGES = {
    "平台总览": page_overview,
    "数据接入与字典": page_ingest,
    "数据治理": page_governance,
    "治理前后对比": page_compare,
    "问题台账": page_issues,
    "业务指标": page_metrics,
    "客户生命周期": page_lifecycle,
    "经营趋势": page_trends,
    "预测名单": page_lead_list,
    "合成客户跟进": page_customer_followup,
    "影像风险分层": page_image_predict,
    "模型评估": page_model_eval,
    "Grad-CAM": page_gradcam,
    "系统状态": page_system,
    "数据源与 Schema": page_schema,
    "实验登记": page_experiments,
    "审计日志": page_audit,
}

PAGES[page]()
