"""AuraDerm Streamlit 角色化工作台。

运行：`auraderm dashboard` 或 `streamlit run src/auraderm/ui/app.py`。
全部页面直接调用本地服务层（确定性）；LLM 增强可选且可降级。
"""

from __future__ import annotations

import logging
from pathlib import Path

import altair as alt
import pandas as pd
import polars as pl
import streamlit as st

from auraderm import APP_NAME_ZH, __version__
from auraderm.config import get_settings
from auraderm.governance.engine import QualityEngine

st.set_page_config(page_title=APP_NAME_ZH, page_icon="🩺", layout="wide")
logging.basicConfig(level=logging.WARNING)

S = get_settings()

ROLES = ["管理者", "运营/数据人员", "咨询师/客服", "医生/专业人员", "技术人员"]
DISCLAIMER = ("⚠️ 本平台为医疗美容机构内部数据治理与业务辅助工具；预测结果不构成诊断或治疗建议，"
              "需专业人员复核；演示数据为合成数据（synthetic=true）。")

st.sidebar.title("AuraDerm 🩺")
st.sidebar.caption(f"医美数据治理与分析平台 v{__version__}")
role = st.sidebar.radio("切换角色视图", ROLES)
page = st.sidebar.radio("功能模块", [
    "首页概览", "数据接入", "数据治理", "数据字典", "标准化演示",
    "分析指标", "风险预测", "模型评估", "LLM 助手", "系统状态",
])
st.sidebar.markdown("---")
st.sidebar.caption("核心功能本地确定性运行 · LLM 仅增强")


def _banner() -> None:
    st.warning(DISCLAIMER)


def page_home() -> None:
    st.header("首页概览")
    _banner()
    c1, c2, c3 = st.columns(3)
    from auraderm.data.versioning import load_versions  # noqa: PLC0415

    versions = load_versions()
    c1.metric("已登记数据集版本", len(versions))
    synth = (S.synthetic_dir / "manifest.json").exists()
    c2.metric("合成演示数据", "就绪" if synth else "未生成")
    from auraderm.api.app import _latest_model_dir  # noqa: PLC0415

    c3.metric("预测模型", "就绪" if _latest_model_dir() else "未训练")
    st.markdown("""
- **数据治理**：缺失/重复/类型/范围/异常值/类别/日期/PII 检测 → 质量评分 → 问题台账 → 修复建议 → 血缘审计；
- **分析指标**：客户、项目、满意度、转化、月度趋势（DuckDB 直查 Parquet）；
- **预测任务**：皮肤病变恶性风险分层（真实公开数据训练，含校准/公平性/外部验证）；
- **AI 增强**：自然语言指标问答与质量解释（可选 LLM，失败自动降级模板）。
""")


def page_ingest() -> None:
    st.header("数据接入")
    _banner()
    st.markdown("上传 CSV / Excel / JSON / Parquet，自动推断 schema 并登记版本。")
    up = st.file_uploader("选择文件", type=["csv", "xlsx", "json", "parquet"])
    if up is not None:
        try:
            name = Path(up.name).suffix.lower()
            if name == ".csv":
                df = pd.read_csv(up)
            elif name == ".xlsx":
                df = pd.read_excel(up)
            elif name == ".json":
                df = pd.read_json(up)
            else:
                df = pd.read_parquet(up)
            st.success(f"读取成功：{df.shape[0]} 行 × {df.shape[1]} 列")
            st.dataframe(df.head(200))
            st.caption(f"列：{list(df.columns)}")
            if st.button("登记为上传数据集并生成字典"):
                S.uploads_dir.mkdir(parents=True, exist_ok=True)
                target = S.uploads_dir / up.name
                target.write_bytes(up.getvalue())
                from auraderm.data.dictionary import build_data_dictionary  # noqa: PLC0415

                build_data_dictionary(df, f"upload_{Path(up.name).stem}", out_dir=S.dictionary_dir)
                st.success("已登记；可在「数据字典」查看。")
        except Exception as e:  # noqa: BLE001
            st.error(f"解析失败：{e}")


def page_governance() -> None:
    st.header("数据治理")
    _banner()
    st.markdown("对合成演示表或真实数据元数据执行声明式质量规则。")
    dataset = st.selectbox("选择数据集（质量规则集）", [
        ("clinic_operations（合成医美经营表）", "clinic_operations"),
        ("dermamnist_metadata（真实 DermaMNIST-C 元数据）", "dermamnist_metadata"),
        ("fitzpatrick_metadata（真实 Fitzpatrick17k 元数据）", "fitzpatrick_metadata"),
    ], format_func=lambda x: x[0])
    label, rule_set = dataset
    if st.button("运行质量检查", type="primary"):
        try:
            df = _load_dataset_for_governance(rule_set)
            engine = QualityEngine(rule_set=rule_set)
            report = engine.run(df, label.split("（")[0])
            st.metric("质量总分", f"{report.score}/100")
            cols = st.columns(len(report.dimensions))
            for col, (k, v) in zip(cols, report.dimensions.items(), strict=False):
                col.metric(k, v)
            issues = [r for r in report.results if not r["passed"]]
            st.subheader(f"问题台账（{len(issues)} 项）")
            if issues:
                rows = []
                for r in issues:
                    rows.append({
                        "规则": r["rule_id"], "类别": r["category"], "严重度": r["severity"],
                        "违规数": r["violation_count"], "违规率": f"{r['violation_rate']:.2%}",
                        "说明": r["message"], "建议": r["suggestion"],
                    })
                st.dataframe(pd.DataFrame(rows))
                with st.expander("查看行级样本"):
                    for r in issues[:5]:
                        st.markdown(f"**{r['rule_id']}**：{r['samples'][:3]}")
            else:
                st.success("全部规则通过。")
            st.download_button("下载报告 (Markdown)", report.to_markdown(),
                               file_name=f"quality_{rule_set}.md")
        except FileNotFoundError as e:
            st.error(f"{e}（请先运行 auraderm download / synth）")


def _load_dataset_for_governance(rule_set: str) -> pl.DataFrame:
    if rule_set == "clinic_operations":
        p = S.synthetic_dir / "raw" / "patients.csv"
        if not p.exists():
            raise FileNotFoundError("合成数据未生成（auraderm synth）")
        return pl.read_csv(p)
    if rule_set == "dermamnist_metadata":
        p = S.governed_dir / "dermamnist_c" / "metadata.parquet"
        if not p.exists():
            raise FileNotFoundError("治理元数据不存在（auraderm govern）")
        return pl.from_pandas(pd.read_parquet(p))
    p = S.governed_dir / "fitzpatrick17k" / "metadata.parquet"
    if not p.exists():
        raise FileNotFoundError("治理元数据不存在（auraderm govern）")
    df = pl.from_pandas(pd.read_parquet(p))
    if "url_domain" not in df.columns:
        df = df.with_columns(
            pl.col("url").str.split("/").list.get(2).alias("url_domain"))
    return df


def page_dictionary() -> None:
    st.header("数据字典")
    _banner()
    names = sorted(p.name.replace("_dictionary.parquet", "") for p in S.dictionary_dir.glob("*_dictionary.parquet"))
    if not names:
        st.info("暂无字典，请先在「数据接入」或运行 auraderm govern 生成。")
        return
    name = st.selectbox("数据集", names)
    dic = pd.read_parquet(S.dictionary_dir / f"{name}_dictionary.parquet")
    st.dataframe(dic)


def page_standardization() -> None:
    st.header("标准化演示")
    _banner()
    from auraderm.governance.standardization import (  # noqa: PLC0415
        mask_value,
        normalize_category,
        normalize_date,
    )
    st.markdown("**类别归一**：医美项目名称变体 → 规范名")
    from auraderm.synthetic.generator import PROCEDURE_ALIASES  # noqa: PLC0415

    variants = list(PROCEDURE_ALIASES.keys())[:8]
    sample = pd.DataFrame({
        "原始名称": variants,
        "规范名称": [normalize_category(v, PROCEDURE_ALIASES) for v in variants],
    })
    st.dataframe(sample)
    st.markdown("**日期统一**")
    for d in ["2024-03-15", "2024/3/15", "20240315", "2024年3月15日", "15/03/2024", "未知格式"]:
        st.markdown(f"- `{d}` → `{normalize_date(d)}`")
    st.markdown("**PII 掩码（确定性脱敏）**")
    st.markdown(f"- `13812345678` → `{mask_value('13812345678')}`")


def page_analytics() -> None:
    st.header("分析指标（演示数据）")
    st.info("以下指标来自合成演示数据（synthetic=true），仅用于平台能力展示。")
    from auraderm.analytics.metrics import (  # noqa: PLC0415
        conversion_summary,
        monthly_trends,
        patient_summary,
        procedure_summary,
        satisfaction_summary,
    )
    try:
        pm = patient_summary()
        pr = procedure_summary()
        sa = satisfaction_summary()
        cv = conversion_summary()
        mt = monthly_trends()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("客户总数", pm.get("total_patients"))
        c2.metric("项目总数", pr.get("total_procedures"))
        c3.metric("平均满意度", sa.get("avg_satisfaction"))
        c4.metric("咨询转化率", f"{cv.get('overall_conversion')}%")
        t1, t2 = st.tabs(["月度趋势", "满意度分布"])
        with t1:
            d = pd.DataFrame(mt.get("monthly", []))
            if not d.empty:
                st.altair_chart(alt.Chart(d).mark_line(point=True).encode(
                    x="month:T", y="revenue:Q").properties(height=320), use_container_width=True)
            else:
                st.info("无数据")
        with t2:
            d2 = pd.DataFrame(sa.get("distribution", []))
            if not d2.empty:
                st.altair_chart(alt.Chart(d2).mark_bar().encode(
                    x="satisfaction:O", y="c:Q").properties(height=320), use_container_width=True)
            else:
                st.info("无数据")
        st.subheader("TOP 项目")
        st.dataframe(pd.DataFrame(pr.get("top_procedures", [])))
        st.subheader("渠道转化")
        st.dataframe(pd.DataFrame(cv.get("by_channel", [])))
    except Exception as e:  # noqa: BLE001
        st.error(f"指标计算失败：{e}（请先 auraderm synth）")


def page_predict() -> None:
    st.header("皮肤病变风险分层（预测辅助）")
    _banner()
    st.markdown("上传皮肤照片，模型输出恶性风险概率与风险档位（**内部初筛辅助，非诊断**）。")
    from auraderm.api.app import _get_model  # noqa: PLC0415

    try:
        model = _get_model()
        st.caption(f"模型：{model.model_id}｜数据版本：{model.model_version}")
    except Exception as e:  # noqa: BLE001
        st.error(f"模型不可用：{e}")
        return
    img = st.file_uploader("上传图像（jpg/png）", type=["jpg", "jpeg", "png"])
    if img is not None:
        from io import BytesIO  # noqa: PLC0415

        from PIL import Image  # noqa: PLC0415

        pil = Image.open(BytesIO(img.getvalue())).convert("RGB")
        st.image(pil, caption="输入图像", width=300)
        if st.button("运行预测", type="primary"):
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
    summary = run["summary"]
    st.json(summary.get("test", {}))
    arts = S.experiments_dir / "runs" / "malignancy" / run["run_id"] / "artifacts"
    if arts.exists():
        for p in sorted(arts.glob("*.png")):
            st.image(str(p), caption=p.name, width=420)


def page_llm() -> None:
    st.header("LLM 助手（可选增强，可降级）")
    _banner()
    from auraderm.llm.client import make_client  # noqa: PLC0415

    client = make_client(S)
    st.caption(f"LLM 状态：{'已启用（' + client.model + '）' if client.enabled else '未启用 → 使用确定性模板'}")
    q = st.text_input("用自然语言查询指标（如：客户总数是多少？满意度如何？转化率呢？）")
    if q:
        from auraderm.analytics import metrics as M  # noqa: PLC0415

        all_m = {"patient": M.patient_summary(), "procedure": M.procedure_summary(),
                 "satisfaction": M.satisfaction_summary(), "conversion": M.conversion_summary(),
                 "monthly": M.monthly_trends(), "quality": M.quality_trend()}
        ans = client.answer_metric_question(q, all_m)
        st.markdown(ans["text"])
        st.caption(f"来源：{ans['source']}｜{ans['disclaimer']}")


def page_system() -> None:
    st.header("系统状态")
    st.subheader("数据版本登记")
    from auraderm.data.versioning import load_versions  # noqa: PLC0415

    versions = load_versions()
    for ds, vmap in versions.items():
        for ver, raw in vmap.items():
            st.markdown(f"- **{ds}@{ver}**：{len(raw['files'])} 个文件，"
                        f"{round(sum(f.get('size', 0) or 0 for f in raw['files']) / 1e6, 1)} MB")
    st.subheader("审计日志（血缘）")
    from auraderm.governance.audit import read_audit  # noqa: PLC0415

    st.dataframe(pd.DataFrame(read_audit(limit=50)))
    st.subheader("实验登记")
    from auraderm.experiment.registry import RunRegistry  # noqa: PLC0415

    st.dataframe(pd.DataFrame(RunRegistry().list_runs()))
    st.subheader("环境")
    st.json({"device": S.resolved_device, "python": __import__("sys").version.split()[0],
             "llm_enabled": bool(S.llm_enabled and S.llm_api_key and S.llm_base_url)})


PAGES = {
    "首页概览": page_home,
    "数据接入": page_ingest,
    "数据治理": page_governance,
    "数据字典": page_dictionary,
    "标准化演示": page_standardization,
    "分析指标": page_analytics,
    "风险预测": page_predict,
    "模型评估": page_model_eval,
    "LLM 助手": page_llm,
    "系统状态": page_system,
}

PAGES[page]()
