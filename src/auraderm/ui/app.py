"""AuraDerm 医美机构数据平台 · 可视化工作台（v3，面向非技术用户）。

设计原则（基于医疗/医美数字化平台调研）：
1. 业务语言：客户档案/预约/咨询/项目/随访，而非 实体/规则集/评分；
2. KPI 卡片 + 大数字 + 状态色（绿/黄/红），一眼看懂；
3. 图表优先（漏斗/趋势/分布），明细表格收入"查看明细"折叠区；
4. 引导式操作：数据体检 = 一键体检 → 问题清单 → 一键修复 → 复检报告；
5. 每个指标附"业务含义"一句话解释；
6. 医学界面：图像上传 → 大数字概率 + 彩色档位 + 热力图并排 + 免责声明。

运行：`auraderm dashboard` 或 `streamlit run src/auraderm/ui/app.py`。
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

DISCLAIMER = ("本平台为医美机构内部数据治理与业务辅助工具：预测结果不构成诊断或治疗建议，"
              "需专业人员复核；界面中的经营数据均为演示数据，不代表任何真实机构。")

# 业务名称映射（实体 → 中文业务名 + 一句话说明）
BIZ = {
    "customers": ("客户档案", "客户的基本信息：年龄、性别、来源渠道、到店时间、同意状态"),
    "appointments": ("预约记录", "客户的预约与到诊情况：是否按时到店、是否爽约"),
    "consultations": ("咨询记录", "面诊/咨询的跟进情况：关注部位、需求、是否成交"),
    "treatments": ("治疗项目", "已执行的治疗项目：项目类型、部位、价格区间、操作人员"),
    "follow_ups": ("随访记录", "术后随访：复诊、满意度、不良反应、恢复情况"),
}

STATUS_CN = {"passed": "正常", "warning": "提醒", "failed": "异常"}
SEVERITY_CN = {"high": "严重", "medium": "中等", "low": "轻微"}

# 演示登录账号（仅界面演示；生产环境需接入真实身份认证，见 docs/limitations.md）
DEMO_ACCOUNTS = {
    "admin": {"password": "demo123", "role": "🏠 总览（管理者/全员）", "name": "管理者（总览）"},
    "manager": {"password": "demo123", "role": "💼 管理者", "name": "机构管理者"},
    "ops": {"password": "demo123", "role": "📋 运营/数据人员", "name": "运营/数据人员"},
    "consultant": {"password": "demo123", "role": "💬 咨询师/客服", "name": "咨询师/客服"},
    "doctor": {"password": "demo123", "role": "🔬 医生/专业人员", "name": "医生/专业人员"},
    "tech": {"password": "demo123", "role": "🛠️ 技术/IT", "name": "技术人员"},
}

# 体检规则中文名（问题卡片展示用，未收录时显示原始编号）
RULE_CN = {
    "customers_missing_phone": "电话信息缺失", "customers_missing_age": "年龄信息缺失",
    "customers_pk": "客户编号重复", "customers_age_range": "年龄超出合理范围",
    "customers_consent_enum": "同意状态不规范", "customers_channel_enum": "来源渠道不规范",
    "customers_date": "日期格式不统一", "customers_pii": "存在敏感信息",
    "appointments_pk": "预约编号重复", "appointments_dup": "重复预约",
    "appointments_fk_orphan": "咨询师不存在", "appointments_time_logic": "到诊时间早于预约时间",
    "appointments_date": "日期格式不统一", "appointments_enum": "预约状态不规范",
    "consultations_pk": "咨询编号重复", "consultations_fk_orphan": "客户不存在",
    "consultations_enum": "咨询类型/结果不规范", "consultations_bool": "成交标记格式错误",
    "treatments_pk": "项目编号重复", "treatments_fk_orphan": "客户/操作人员不存在",
    "treatments_enum": "项目类型/状态不规范", "treatments_price": "价格区间不规范",
    "follow_ups_pk": "随访编号重复", "follow_ups_fk_orphan": "客户不存在",
    "follow_ups_bool": "复诊/不良反应标记格式错误", "follow_ups_satisfaction": "满意度超出 1-5 分",
    "follow_ups_time_logic": "随访早于治疗时间",
}


# =====================================================================
# 登录门禁（演示级 RBAC：登录后才能进入对应角色页面）
# =====================================================================

def _auth_gate() -> str | None:
    """返回当前登录角色；未登录时渲染登录表单并返回 None（页面不再继续）。"""
    if "auth" in st.session_state:
        return st.session_state["auth"]["role"]

    st.markdown(
        """
        <div style="text-align:center;padding:40px 0 10px">
          <div style="font-size:40px">🩺</div>
          <div style="font-size:26px;font-weight:800">AuraDerm</div>
          <div style="font-size:14px;color:#888">医美机构数据治理与分析平台</div>
        </div>
        """, unsafe_allow_html=True)
    col1, col2, col3 = st.columns([1, 1.6, 1])
    with col2:
        st.markdown("#### 角色登录")
        account = st.selectbox("账号（角色）", list(DEMO_ACCOUNTS),
                               format_func=lambda a: f"{DEMO_ACCOUNTS[a]['name']}（{a}）")
        password = st.text_input("密码", type="password")
        if st.button("登 录", type="primary", use_container_width=True):
            if password == DEMO_ACCOUNTS[account]["password"]:
                st.session_state["auth"] = {"account": account, **DEMO_ACCOUNTS[account]}
                st.rerun()
            else:
                st.error("密码错误，请重试")
        st.caption("演示环境：所有角色初始密码均为 `demo123`（仅供界面演示，"
                   "非生产安全机制，见 README）。")
    return None


# =====================================================================
# 全局视觉主题（现代医疗风：浅灰底 + 白卡片 + 品牌蓝）
# =====================================================================

st.markdown("""
<style>
  /* 字体与底色 */
  html, body, [class*="css"] {
    font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", "Segoe UI", sans-serif;
  }
  .stApp { background: #F4F7FB; }
  .block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1440px; }

  /* 标题 */
  h1 { color: #16283E; font-weight: 800; letter-spacing: .3px; }
  h2 { color: #16283E; font-weight: 700; margin-top: 1.2rem; }
  h3 { color: #2C3E58; font-weight: 600; }

  /* 侧边栏 */
  [data-testid="stSidebar"] {
    background: #FFFFFF; border-right: 1px solid #E7ECF3;
  }
  [data-testid="stSidebar"] .stRadio label { font-size: 14px; }

  /* 按钮 */
  .stButton > button {
    border-radius: 10px; font-weight: 600; border: 1px solid #D8E0EA;
    transition: all .15s ease;
  }
  .stButton > button:hover { transform: translateY(-1px); box-shadow: 0 4px 10px rgba(37,99,235,.15); }
  .stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #2563EB, #1D4ED8);
    border: none; color: #fff;
  }

  /* 输入控件 */
  .stTextInput input, .stNumberInput input, [data-baseweb="select"] > div {
    border-radius: 10px; border-color: #D8E0EA;
  }
  .stTextInput input:focus, [data-baseweb="select"] > div:focus-within {
    border-color: #2563EB; box-shadow: 0 0 0 3px rgba(37,99,235,.12);
  }

  /* 标签页 */
  .stTabs [data-baseweb="tab-list"] { gap: 6px; background: #fff; border-radius: 12px; padding: 6px; }
  .stTabs [data-baseweb="tab"] { border-radius: 8px; font-weight: 600; }
  .stTabs [aria-selected="true"] { background: #2563EB; color: #fff !important; }

  /* 折叠面板与数据表 */
  [data-testid="stExpander"] { border-radius: 12px; border-color: #E7ECF3; }
  [data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; }

  /* 提示条圆角 */
  .stAlert { border-radius: 12px; }

  /* 图表容器 */
  [data-testid="stAltairChart"] { background: #fff; border-radius: 14px; padding: 10px 6px 2px; }
</style>
""", unsafe_allow_html=True)


# =====================================================================
# 公共组件
# =====================================================================

def _kpi(col, label: str, value, suffix: str = "", note: str = "", color: str = "#2563EB") -> None:
    """KPI 卡片：大数字 + 状态色 + 脚注（玻璃卡片风格）。"""
    col.markdown(
        f"""
        <div style="background:linear-gradient(135deg,#ffffff 0%,#F8FAFE 100%);
             border-radius:14px;padding:16px 18px;border:1px solid #E7ECF3;
             border-top:4px solid {color};box-shadow:0 2px 8px rgba(22,40,62,.06);
             margin-bottom:10px">
          <div style="font-size:13px;color:#5B6B84;font-weight:600">{label}</div>
          <div style="font-size:30px;font-weight:800;color:#16283E;margin:2px 0">
            {value}<span style="font-size:15px;color:#8A98AC;font-weight:600">{suffix}</span></div>
          <div style="font-size:12px;color:#9AA7BA">{note}</div>
        </div>
        """, unsafe_allow_html=True)


def _badge(text: str, color: str) -> str:
    return f'<span style="background:{color};color:#fff;border-radius:10px;padding:2px 10px;font-size:12px">{text}</span>'


def _banner() -> None:
    st.caption(f"⚠️ {DISCLAIMER}")
    st.markdown("---")


@st.cache_data(ttl=30, show_spinner=False)
def _load_metrics():
    """统一加载指标（缓存 30s，避免每次切换页面重复查询 DuckDB）。"""
    from auraderm.analytics import metrics as M

    out = {}
    for key, fn in [("overview", M.overview), ("appointments", M.appointments_summary),
                    ("treatments", M.treatments_summary), ("followups", M.followups_summary),
                    ("conversion", M.conversion_summary), ("customers", M.customer_summary),
                    ("lifecycle", M.customer_lifecycle), ("monthly", M.monthly_trends),
                    ("quality", M.quality_trend)]:
        try:
            out[key] = fn()
        except Exception as e:  # noqa: BLE001
            out[key] = {"error": str(e)}
    return out


@st.cache_data(ttl=15, show_spinner=False)
def _cached_quality_runs() -> list[dict]:
    from auraderm.governance.engine import list_quality_runs

    return list_quality_runs()


@st.cache_data(ttl=15, show_spinner=False)
def _cached_model_count() -> int:
    from auraderm.experiment.registry import RunRegistry

    reg = RunRegistry()
    return sum(1 for t in ["malignancy", "xgb_conversion_demo", "metadata_baseline_clean"]
               for r in reg.list_runs(t) if r["summary"])


# =====================================================================
# 1. 经营驾驶舱（总览）
# =====================================================================

def page_overview() -> None:
    st.header("🏠 经营驾驶舱")
    st.caption("机构整体情况一览：客户、预约、成交、回访与数据健康度（合成演示数据）")
    M = _load_metrics()
    _banner()

    ov = M.get("overview", {})
    ap = M.get("appointments", {})
    km = ov.get("key_metrics", {}) if ov else {}
    issues = (ov.get("open_issues") or {}) if ov else {}

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    _kpi(c1, "业务记录总数", ov.get("total_records", "-") if ov else "-", "", "全部业务表合计")
    _kpi(c2, "到诊率", f"{km.get('appointment_arrival_rate', '-')}", "%",
         "预约后实际到店比例", "#4C9F70")
    _kpi(c3, "爽约率", f"{km.get('no_show_rate', '-')}", "%", "需重点跟进的爽约客户", "#E6A23C")
    _kpi(c4, "成交转化率", f"{km.get('conversion_rate', '-')}", "%", "咨询→成交比例", "#1f77b4")
    _kpi(c5, "平均满意度", km.get("avg_satisfaction", "-"), "/5", "回访客户评分", "#9B59B6")
    n_open = issues.get("open", "-") if issues else "-"
    _kpi(c6, "待处理数据问题", n_open, "", "数据体检发现的问题",
         "#E74C3C" if str(n_open) not in ("-", "0") else "#4C9F70")

    st.markdown("---")
    left, right = st.columns([3, 2])
    with left:
        st.subheader("📈 经营趋势（近 18 个月）")
        mt = M.get("monthly", {})
        d = pd.DataFrame(mt.get("monthly", [])) if mt and "monthly" in mt else pd.DataFrame()
        if not d.empty:
            chart = alt.Chart(d).mark_line(point=True).encode(
                x="ym:T", y="revenue:Q").properties(title="月度营收（元）", height=260)
            st.altair_chart(chart.configure_title(fontSize=15), use_container_width=True)
        else:
            st.info("暂无趋势数据")
    with right:
        st.subheader("🔁 客户生命周期")
        lc = M.get("lifecycle", {})
        d = pd.DataFrame(lc.get("funnel", [])) if lc and "funnel" in lc else pd.DataFrame()
        if not d.empty:
            chart = alt.Chart(d).mark_bar(color="#E6A23C").encode(
                x="stage:N", y="rate:Q").properties(title="各环节客户占比（%）", height=260)
            st.altair_chart(chart.configure_title(fontSize=15), use_container_width=True)
        else:
            st.info("暂无生命周期数据")

    st.markdown("---")
    st.subheader("🗂️ 预约状态分布")
    d = pd.DataFrame(ap.get("status_distribution", [])) if ap else pd.DataFrame()
    if not d.empty:
        names = {"scheduled": "已预约", "arrived": "已到诊", "noshow": "爽约", "cancelled": "已取消"}
        d["状态"] = d["status"].map(lambda s: names.get(str(s), str(s)))
        chart = alt.Chart(d).mark_bar(color="#5B8FF9").encode(
            x="状态:N", y="c:Q").properties(title="预约状态（条数）", height=240)
        st.altair_chart(chart.configure_title(fontSize=15), use_container_width=True)
    with st.expander("查看预约明细分布"):
        if not d.empty:
            st.dataframe(d, use_container_width=True)


# =====================================================================
# 2. 数据体检中心（治理向导）
# =====================================================================

def page_health() -> None:
    st.header("🩻 数据体检中心")
    st.caption("像体检一样检查你的数据：一键发现缺失、重复、异常等问题，并给出修复建议（全程本地运行，无需联网）")
    _banner()

    import polars as pl

    from auraderm.governance.engine import QualityEngine

    biz = st.selectbox("选择要体检的业务数据", list(BIZ), format_func=lambda k: f"{BIZ[k][0]}（{BIZ[k][1]}）")
    name, desc = BIZ[biz]
    st.caption(f"📋 {name}：{desc}")

    c1, c2 = st.columns([1, 3])
    with c1:
        if st.button(f"🔍 开始体检（{name}）", type="primary", use_container_width=True):
            base = S.synthetic_dir / "raw"
            p = base / f"{biz}.csv"
            if not p.exists():
                st.error("请先在终端运行：auraderm synth（生成演示数据）")
                st.stop()
            tables = {k: pl.read_csv(base / f"{k}.csv") for k in BIZ if (base / f"{k}.csv").exists()}
            tables["staff"] = pl.read_csv(base / "staff.csv")
            df = pl.read_csv(p)
            report = QualityEngine("clinic_canonical").run(df, name, tables=tables,
                                                           entity=biz, phase="before")

            r1, r2, r3, r4 = st.columns(4)
            score_color = "#4C9F70" if report.score >= 90 else ("#E6A23C" if report.score >= 70 else "#E74C3C")
            _kpi(r1, "数据健康分", report.score, "/100",
                 f"总体状态：{STATUS_CN[report.status]}", score_color)
            _kpi(r2, "正常项", report.summary["passed"], "", "通过的检查项", "#4C9F70")
            _kpi(r3, "提醒项", report.summary["warning"], "", "轻微问题，建议关注", "#E6A23C")
            _kpi(r4, "问题项", report.summary["failed"], "", "需要尽快处理", "#E74C3C")

            issues = [r for r in report.results if r["status"] != "passed"]
            if issues:
                st.subheader(f"🔧 发现 {len(issues)} 个需要处理的问题")
                for r in issues:
                    sev_color = {"high": "#E74C3C", "medium": "#E6A23C", "low": "#95A5A6"}[r["severity"]]
                    rid = r["rule_id"]
                    rid_cn = RULE_CN.get(rid, rid)
                    st.markdown(
                        f"""
                        <div style="border:1px solid #eee;border-radius:10px;padding:10px 14px;margin-bottom:8px;
                             border-left:5px solid {sev_color};background:#fdfdfd">
                          <div><b>{rid_cn}</b> {_badge(SEVERITY_CN[r['severity']], sev_color)}
                              {_badge(STATUS_CN[r['status']], '#888')}</div>
                          <div style="font-size:13px;color:#555;margin-top:4px">{r['message']}</div>
                          <div style="font-size:13px;color:#1f77b4;margin-top:2px">💡 建议：{r['suggestion']}</div>
                        </div>
                        """, unsafe_allow_html=True)
            else:
                st.success("✅ 全部检查通过，数据很健康！")

            st.markdown("---")
            st.subheader("🛠️ 一键修复并复检")
            if st.button("执行修复并复检", type="primary"):
                from auraderm.governance.fixes import run_standardization

                run_standardization()
                gp = S.synthetic_dir / "governed" / f"{biz}.parquet"
                gdf = pl.read_parquet(gp)
                tables2 = {k: pl.read_parquet(S.synthetic_dir / "governed" / f"{k}.parquet")
                           for k in BIZ if (S.synthetic_dir / "governed" / f"{k}.parquet").exists()}
                tables2["staff"] = pl.read_csv(S.synthetic_dir / "raw" / "staff.csv")
                after = QualityEngine("clinic_canonical").run(gdf, f"{name}(修复后)", tables=tables2,
                                                              entity=biz, phase="after")
                a1, a2 = st.columns(2)
                ac = "#4C9F70" if after.score >= 90 else ("#E6A23C" if after.score >= 70 else "#E74C3C")
                _kpi(a1, "修复后健康分", after.score, "/100",
                     f"状态：{STATUS_CN[after.status]}", ac)
                delta = after.score - report.score
                before_bad = sum(1 for b in report.results if b["status"] != "passed")
                after_bad = sum(1 for a in after.results if a["status"] != "passed")
                _kpi(a2, "健康分变化", f"+{delta:.1f}" if delta > 0 else f"{delta:.1f}", "",
                     f"已解决 {before_bad - after_bad} 个问题",
                     "#4C9F70" if delta > 0 else "#E74C3C")
                st.download_button("📄 下载复检报告（Markdown）", after.to_markdown(),
                                   file_name=f"体检报告_{name}.md")
            st.download_button("📄 下载本次体检报告（Markdown）", report.to_markdown(),
                               file_name=f"体检报告_{name}_before.md")

    with c2:
        st.subheader("📖 数据体检检查什么")
        checks = [
            ("缺失信息", "电话、年龄等关键字段是否缺失"),
            ("重复记录", "同一客户/预约是否重复录入"),
            ("外键失联", "记录是否指向不存在的客户/人员"),
            ("类型错误", "成交标记、满意度等是否格式正确"),
            ("枚举异常", "状态、渠道等是否出现未知取值"),
            ("日期/时间逻辑", "日期格式是否统一、到诊是否早于预约"),
            ("数值异常", "年龄、满意度是否超出合理范围"),
            ("隐私信息", "是否残留电话号码等敏感信息"),
        ]
        for check, detail in checks:
            st.markdown(f"- **{check}**：{detail}")


# =====================================================================
# 3. 经营分析（管理者）
# =====================================================================

def page_manage() -> None:
    st.header("📊 经营分析")
    st.caption("机构经营核心指标与趋势（合成演示数据，指标口径见文档）")
    M = _load_metrics()
    _banner()

    ap, fu, cv, tr = (M.get("appointments", {}), M.get("followups", {}),
                      M.get("conversion", {}), M.get("treatments", {}))
    c1, c2, c3, c4 = st.columns(4)
    _kpi(c1, "总预约", ap.get("total_appointments", "-"), "次", "含到诊/爽约/取消", "#1f77b4")
    _kpi(c2, "到诊率", f"{ap.get('arrival_rate', '-')}", "%", "到诊 ÷ 总预约", "#4C9F70")
    _kpi(c3, "爽约率", f"{ap.get('no_show_rate', '-')}", "%", "爽约 ÷ 总预约", "#E6A23C")
    _kpi(c4, "咨询转化率", f"{cv.get('overall_conversion', '-')}", "%", "成交咨询 ÷ 总咨询", "#9B59B6")

    st.caption("💡 业务含义：到诊率反映预约质量与提醒机制；爽约率高的渠道/时段应加强提醒；"
               "转化率结合来源渠道可评估投放效果。")

    t1, t2 = st.columns(2)
    with t1:
        st.subheader("🧾 预约状态分布")
        d = pd.DataFrame(ap.get("status_distribution", [])) if ap else pd.DataFrame()
        if not d.empty:
            names = {"scheduled": "已预约", "arrived": "已到诊", "noshow": "爽约", "cancelled": "已取消"}
            d["状态"] = d["status"].map(lambda s: names.get(str(s), str(s)))
            chart = alt.Chart(d).mark_arc().encode(
                theta="c:Q", color="状态:N").properties(title="预约状态占比", height=260)
            st.altair_chart(chart.configure_title(fontSize=15), use_container_width=True)
    with t2:
        st.subheader("😊 满意度分布")
        d = pd.DataFrame(fu.get("satisfaction_distribution", [])) if fu else pd.DataFrame()
        if not d.empty:
            chart = alt.Chart(d).mark_bar(color="#4C9F70").encode(
                x="satisfaction:N", y="c:Q").properties(title="满意度（1-5 分）", height=260)
            st.altair_chart(chart.configure_title(fontSize=15), use_container_width=True)

    st.subheader("🏥 热门项目 TOP 10")
    d = pd.DataFrame(tr.get("by_type", [])) if tr else pd.DataFrame()
    if not d.empty:
        chart = alt.Chart(d.sort_values("c", ascending=False).head(10)).mark_bar(color="#E6A23C").encode(
            x="treatment_type:N", y="c:Q").properties(title="项目数量", height=260)
        st.altair_chart(chart.configure_title(fontSize=15), use_container_width=True)
    with st.expander("查看全部明细数据"):
        for title, data in [("预约状态", ap.get("status_distribution")),
                            ("满意度分布", fu.get("satisfaction_distribution")),
                            ("项目分布", tr.get("by_type")),
                            ("价格区间", tr.get("by_price_band"))]:
            if data:
                st.markdown(f"**{title}**")
                st.dataframe(pd.DataFrame(data), use_container_width=True)


# =====================================================================
# 4. 客户跟进助手（咨询师）
# =====================================================================

def page_customer() -> None:
    st.header("💬 客户跟进助手")
    st.caption("输入一条客户咨询信息，获得成交可能性评估与跟进建议（演示模型，基于合成数据）")
    st.warning("本页面仅展示合成客户；评估结果仅供跟进排序参考，不代表真实效果，也不提供任何诊疗建议。")
    _banner()

    from auraderm.ml.business import ConversionPredictor

    runs = _cached_conversion_runs()
    if not runs:
        st.info("演示模型未就绪：请在终端运行 auraderm train-conversion")
        st.stop()
    predictor = ConversionPredictor(S.experiments_dir / "runs" / "xgb_conversion_demo" / runs[-1]["run_id"])

    st.subheader("客户咨询信息")
    c1, c2, c3 = st.columns(3)
    age = c1.selectbox("年龄段", ["18-25", "26-35", "36-45", "46-55", "56+"])
    channel = c2.selectbox("来源渠道", ["微信", "电话", "到店", "老客转介绍", "大众点评", "小红书"])
    ctype = c3.selectbox("咨询类型", ["初诊", "复诊", "术后随访", "远程"])
    c4, c5, c6 = st.columns(3)
    gender = c4.selectbox("性别", ["女", "男", "未知"])
    area = c5.selectbox("关注部位", ["面部", "眼部", "鼻部", "皮肤", "毛发", "形体"])
    consent = c6.selectbox("隐私同意状态", ["已同意", "已撤回", "待确认"])
    c7, c8, c9 = st.columns(3)
    n_appt = c7.slider("历史预约次数", 0, 10, 2)
    n_arr = c8.slider("历史到店次数", 0, 10, 2)
    tags = c9.multiselect("客户需求", ["祛斑", "抗衰", "除皱", "填充", "脱毛", "瘦脸", "祛痘", "紧致"])

    if st.button("评估成交可能性", type="primary"):
        r = predictor.predict_record({
            "age_group": age, "gender": {"女": "female", "男": "male", "未知": "unknown"}[gender],
            "source_channel": channel, "consent_status": {"已同意": "granted", "已撤回": "withdrawn",
                                                           "待确认": "pending"}[consent],
            "consult_type": ctype, "focus_area": area,
            "n_appointments": n_appt, "n_arrived": n_arr, "n_noshow": max(0, n_appt - n_arr),
            "n_treatments": 0, "risk_flags": None, "need_tags": ",".join(tags),
        })
        prob = r["probability"]
        band = r["risk_level"]
        color = {"high": "#E74C3C", "medium": "#E6A23C", "low": "#4C9F70"}[band]
        band_cn = {"high": "高（建议优先跟进）", "medium": "中（常规跟进）", "low": "低（顺带跟进）"}[band]
        k1, k2, k3 = st.columns(3)
        k1.markdown(
            f"""<div style="background:#fff;border-radius:12px;padding:20px;text-align:center;
                 border-top:6px solid {color};box-shadow:0 2px 8px rgba(0,0,0,.08)">
                <div style="font-size:14px;color:#666">成交可能性</div>
                <div style="font-size:44px;font-weight:800;color:{color}">{prob:.0%}</div>
                <div style="font-size:13px;color:#999">评估档位：{band_cn}</div></div>""",
            unsafe_allow_html=True)
        k2.markdown(
            f"""<div style="background:#fff;border-radius:12px;padding:20px;text-align:center;
                 border-top:6px solid #1f77b4;box-shadow:0 2px 8px rgba(0,0,0,.08)">
                <div style="font-size:14px;color:#666">建议动作</div>
                <div style="font-size:20px;font-weight:700;color:#222;margin-top:10px">{r['suggestion']}</div>
                <div style="font-size:12px;color:#999;margin-top:6px">48 小时内电话回访，了解具体需求</div></div>""",
            unsafe_allow_html=True)
        k3.markdown(
            """<div style="background:#fff;border-radius:12px;padding:20px;text-align:center;
                 border-top:6px solid #95A5A6;box-shadow:0 2px 8px rgba(0,0,0,.08)">
                <div style="font-size:14px;color:#666">模型说明</div>
                <div style="font-size:13px;color:#555;margin-top:8px">合成演示模型<br/>特征版本 1.0.0</div>
                <div style="font-size:11px;color:#bbb;margin-top:6px">演示模型</div></div>""",
            unsafe_allow_html=True)
        st.caption(r["disclaimer"])


# =====================================================================
# 5. 皮肤评估助手（医疗专业）
# =====================================================================

def page_clinic() -> None:
    st.header("🔬 皮肤评估助手")
    st.caption("上传皮肤镜图像，获得恶性风险概率与档位（内部初筛辅助，非诊断）")
    st.warning("⚠️ 本模块为皮肤镜域内验证案例：输出不构成诊断或治疗建议，必须由具备资质的专业人员复核。")
    _banner()

    from auraderm.api.app import _get_model

    try:
        model = _get_model()
    except Exception as e:  # noqa: BLE001
        st.info(f"影像模型未就绪：{e}（终端运行 auraderm train）")
        return

    c1, c2 = st.columns([1, 2])
    img = c1.file_uploader("上传皮肤镜图像（jpg/png）", type=["jpg", "jpeg", "png"])
    if img is not None:
        from io import BytesIO

        from PIL import Image

        pil = Image.open(BytesIO(img.getvalue())).convert("RGB")
        c1.image(pil, caption="输入图像", width=260)
        if c1.button("评估风险", type="primary", use_container_width=True):
            r = model.predict_one(pil)
            prob = r["probability"]
            band = r["risk_level"]
            color = {"high": "#E74C3C", "medium": "#E6A23C", "low": "#4C9F70"}[band]
            band_cn = {"high": "高风险", "medium": "中风险", "low": "低风险"}[band]
            advice = {"high": "建议皮肤科会诊", "medium": "建议人工复核", "low": "常规流程"}[band]
            with c2:
                st.markdown(
                    f"""<div style="background:#fff;border-radius:14px;padding:24px;
                         border-top:8px solid {color};box-shadow:0 2px 10px rgba(0,0,0,.08)">
                        <div style="font-size:15px;color:#666">恶性风险概率</div>
                        <div style="font-size:52px;font-weight:800;color:{color}">{prob:.1%}</div>
                        <div style="font-size:16px;color:#222;margin-top:4px">风险档位：{band_cn}</div>
                        <div style="font-size:14px;color:#1f77b4;margin-top:8px">💡 {advice}</div>
                        <div style="font-size:12px;color:#999;margin-top:10px">模型：{model.model_id}
                            ｜训练数据：公开皮肤镜数据集</div></div>""",
                    unsafe_allow_html=True)
                st.caption(r["disclaimer"])
                if st.button("生成 Grad-CAM 热力图（模型审计）"):
                    import numpy as np

                    from auraderm.ml.explain import GradCAM, overlay_heatmap

                    x = model._tensor(pil)
                    cam = GradCAM(model.model, model.device)
                    hm = cam.heatmap(x, target_class=1)
                    overlay = overlay_heatmap(np.asarray(pil.resize((224, 224))), hm)
                    col_a, col_b = st.columns(2)
                    col_a.image(pil.resize((224, 224)), caption="原图", width=240)
                    col_b.image(overlay, caption="热力图（红色=模型关注区域）", width=240)
                    st.caption("热力图仅用于模型审计与调试，不构成任何医学解释。")

    st.markdown("---")
    st.subheader("📋 模型评估摘要（真实数据实验）")
    runs = _cached_malignancy_runs()
    if runs:
        run = sorted(runs, key=lambda r: r["run_id"], reverse=True)[0]
        t = run["summary"].get("test", {})
        a1, a2, a3, a4 = st.columns(4)
        _kpi(a1, "Test AUC", t.get("auc", "-"), "", "3 seeds 均值 0.9552", "#4C9F70")
        _kpi(a2, "PR-AUC", t.get("pr_auc", "-"), "", "精确率-召回率曲线下面积", "#1f77b4")
        _kpi(a3, "F1（0.5 阈值）", t.get("f1", "-"), "", "精确率与召回率的调和平均", "#9B59B6")
        _kpi(a4, "校准误差 ECE", t.get("ece", "-"), "", "越低越接近真实概率", "#E6A23C")
        st.caption("⚠️ 模型在皮肤镜域内验证表现良好（AUC 0.955），但在临床照片上泛化失败（AUC≈0.52）——"
                   "本工具仅适用于皮肤镜图像，任何结果都需专业人员复核。")
        with st.expander("查看评估图件（ROC/校准/混淆矩阵）"):
            arts = S.experiments_dir / "runs" / "malignancy" / run["run_id"] / "artifacts"
            if arts.exists():
                cols = st.columns(2)
                for i, p in enumerate(sorted(arts.glob("*.png"))):
                    cols[i % 2].image(str(p), caption=p.name, width=380)


# =====================================================================
# 6. 系统中心（技术）
# =====================================================================

def page_tech() -> None:
    st.header("🛠️ 系统中心")
    st.caption("数据源、模型、任务与审计状态（供技术/IT 人员使用）")
    _banner()

    from auraderm.canonical.model import schema_dict

    c1, c2, c3, c4 = st.columns(4)
    _kpi(c1, "数据源", "5", "个业务表", "客户/预约/咨询/项目/随访", "#1f77b4")
    _kpi(c2, "治理任务", len(_cached_quality_runs()), "次", "历次数据体检", "#4C9F70")
    _kpi(c3, "实验模型", _cached_model_count(), "个", "影像 + 业务演示模型", "#9B59B6")
    _kpi(c4, "运行设备", S.resolved_device, "", "本地推理加速", "#E6A23C")

    t1, t2 = st.tabs(["数据模型", "审计日志"])
    with t1:
        sd = schema_dict()
        st.markdown(f"**Canonical 数据模型 v{sd['schema_version']}**（实体关系见 docs/canonical_data_model.md）")
        for e in sd["entities"][:6]:
            with st.expander(f"{e['entity']} — {e['description']}"):
                st.dataframe(pd.DataFrame(e["columns"]), use_container_width=True)
    with t2:
        from auraderm.governance.audit import read_audit

        st.dataframe(pd.DataFrame(read_audit(limit=50)), use_container_width=True)


@st.cache_data(ttl=15, show_spinner=False)
def _cached_conversion_runs() -> list[dict]:
    from auraderm.experiment.registry import RunRegistry

    return RunRegistry().list_runs("xgb_conversion_demo")


@st.cache_data(ttl=15, show_spinner=False)
def _cached_malignancy_runs() -> list[dict]:
    from auraderm.experiment.registry import RunRegistry

    return [r for r in RunRegistry().list_runs("malignancy") if r["summary"]]


# =====================================================================
# 7. 数据接入（真实数据，用户上传）
# =====================================================================

def page_ingest() -> None:
    st.header("📥 接入你的真实数据")
    st.caption("把机构自己的数据（Excel/CSV）导入平台做体检：自动识别字段 → 映射到标准模型 → 数据体检 → 报告。"
               "上传的数据**仅保存在本机**，不会进入代码仓库、不会发送到任何外部服务。")
    st.warning("⚠️ 请在上传前对客户数据脱敏（去除姓名、身份证号等敏感信息）。")
    _banner()

    from auraderm.canonical.model import get_entity
    from auraderm.ingest.service import (
        ENTITY_CN,
        infer_schema,
        list_uploads,
        parse_upload,
        suggest_mapping,
    )

    st.subheader("① 选择业务类型并上传文件")
    c1, c2 = st.columns([1, 2])
    entity = c1.selectbox("这份数据是什么？", list(ENTITY_CN),
                          format_func=lambda k: ENTITY_CN[k])
    up = c2.file_uploader("上传文件（csv / xlsx / json / parquet）", type=["csv", "xlsx", "json", "parquet"])

    if up is not None:
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=f".{up.name.rsplit('.', 1)[-1]}", delete=False) as tf:
            tf.write(up.getvalue())
            tmp_path = tf.name
        try:
            df = parse_upload(tmp_path)
        except Exception as e:  # noqa: BLE001
            st.error(f"文件解析失败：{e}")
            st.stop()

        st.success(f"解析成功：{len(df)} 行 × {len(df.columns)} 列")
        st.subheader("② 字段映射（自动识别，可手动调整）")
        auto_mapping, _unmapped = suggest_mapping(df, entity)
        mapping = {}
        canon_fields = [c.name for c in get_entity(entity).columns]
        st.markdown("文件列 → 标准字段（标准字段 = 平台统一字段名）")
        for col in df.columns:
            default = auto_mapping.get(col, "")
            options = ["（不映射）"] + canon_fields
            sel = st.selectbox(
                f"「{col}」映射为",
                options,
                index=(canon_fields.index(default) + 1) if default in canon_fields else 0,
                key=f"map_{entity}_{col}", label_visibility="visible")
            if sel != "（不映射）":
                mapping[col] = sel
        with st.expander("查看字段统计（类型/缺失/示例值）"):
            st.dataframe(pd.DataFrame(infer_schema(df)), use_container_width=True)

        st.subheader("③ 确认接入")
        st.caption(f"将保存为：`{ENTITY_CN[entity]}`（真实上传数据），"
                   f"映射 {len(mapping)} 个字段")
        if st.button("✅ 确认接入并保存", type="primary"):
            from auraderm.ingest.service import ingest_file

            try:
                r = ingest_file(tmp_path, entity, mapping=mapping or None)
            except ValueError as e:
                st.error(str(e))
                st.stop()
            st.success(f"接入完成：`{r.dataset_id}`（{r.rows} 行）")
            st.json({"dataset_id": r.dataset_id, "source": r.source, "synthetic": r.synthetic,
                     "mapping": r.mapping, "sha256": r.sha256[:12]})
            st.info("下一步：在「数据体检中心」选择对应业务类型运行体检（体检使用合成参考表与你的数据）。")

    st.markdown("---")
    st.subheader("📂 已接入的数据")
    ups = list_uploads()
    if not ups:
        st.info("暂无接入数据。上传你的第一份机构数据，开始体检。")
    else:
        for u in ups:
            st.markdown(
                f"""<div style="border:1px solid #eee;border-radius:10px;padding:10px 14px;margin-bottom:8px;
                     border-left:5px solid #1f77b4;background:#fdfdfd">
                  <b>{u['entity_cn']}</b> {_badge('真实上传', '#1f77b4')}
                  <span style="font-size:12px;color:#888"> {u['dataset_id']} ｜ {u['rows']} 行 ｜
                  映射 {len(u['mapping'])} 字段 ｜ {u['uploaded_at']}</span>
                  <div style="font-size:12px;color:#555;margin-top:4px">映射：{u['mapping']}</div></div>""",
                unsafe_allow_html=True)


# =====================================================================
# 8. AI 助手（可选 LLM 增强，可降级）
# =====================================================================

def _stream_answer(client, stream_iter, placeholder):
    """流式渲染：迭代 (chunk, meta)，返回 (完整文本, meta)。"""
    full, meta, pending = "", None, ""
    for chunk, m in stream_iter:
        if m is not None:
            meta = m
            continue
        if chunk:
            pending += chunk
            full += chunk
            if len(pending) >= 8:  # 节流：攒到 8 字符再刷新
                placeholder.markdown(full + "▌")
                pending = ""
    placeholder.markdown(full)
    return full, meta


def page_ai_assistant() -> None:
    st.header("🤖 AI 助手")
    st.caption("用大白话问经营数据、让 AI 解释数据问题、生成报告要点。AI 的回答都基于平台真实计算结果，不会编造数字。")
    _banner()

    from auraderm.llm.client import make_client

    client = make_client()
    if client.enabled:
        st.markdown(f"<div style='background:#E8F4FD;border-radius:10px;padding:8px 14px;font-size:13px;color:#0C4A6E'>"
                    f"💡 AI 已连接（{client.model}）——回答会逐字显示；网络不稳定时自动切换到本地模式。</div>",
                    unsafe_allow_html=True)
    else:
        st.markdown("<div style='background:#F0F1F4;border-radius:10px;padding:8px 14px;font-size:13px;color:#5B6B84'>"
                    "💡 当前为本地模式（未配置 AI 服务）——基于平台计算结果直接作答，同样可用。</div>",
                    unsafe_allow_html=True)

    t1, t2 = st.tabs(["💬 数据问答", "🔧 数据问题解释"])

    # ---- 数据问答（聊天式 + 流式） ----
    with t1:
        if "chat_history" not in st.session_state:
            st.session_state.chat_history = []
        # 渲染历史
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
        presets = ["满意度怎么样，有什么改进建议？", "客户生命周期怎么看？",
                   "最近的项目和转化情况如何？", "数据健康度怎么样？"]
        cols = st.columns(len(presets))
        for col, p in zip(cols, presets, strict=False):
            if col.button(p, use_container_width=True):
                st.session_state["preset_q"] = p
        q = st.chat_input("问点什么，比如：我们机构的转化率怎么样？")
        if "preset_q" in st.session_state:
            q = st.session_state.pop("preset_q")
        if q:
            from auraderm.analytics import metrics as M

            st.session_state.chat_history.append({"role": "user", "content": q})
            with st.chat_message("user"):
                st.markdown(q)
            all_m = {"appointments": M.appointments_summary(), "patient": M.customer_summary(), "procedure": M.treatments_summary(),
                     "satisfaction": M.followups_summary(), "conversion": M.conversion_summary(),
                     "monthly": M.monthly_trends(), "quality": M.quality_trend(),
                     "lifecycle": M.customer_lifecycle()}
            with st.chat_message("assistant"):
                placeholder = st.empty()
                placeholder.markdown("思考中…")
                text, meta = _stream_answer(client, client.answer_metric_question_stream(q, all_m), placeholder)
                source = "AI 生成" if meta and meta.get("source") == "llm" else "本地模式回答"
                st.caption(f"来源：{source} ｜ 数据：平台计算结果（演示数据）")
            st.session_state.chat_history.append({"role": "assistant", "content": text})
            if len(st.session_state.chat_history) > 12:  # 防聊天记录无限增长
                st.session_state.chat_history = st.session_state.chat_history[-12:]

    # ---- 数据问题解释 ----
    with t2:
        st.markdown("**从最近一次数据体检中选一个问题，让 AI 用大白话解释并给出处理思路**")
        runs = _cached_quality_runs()
        if not runs:
            st.info("暂无体检记录（先去「数据体检中心」跑一次体检）。")
        else:
            latest = runs[-1]
            issues = [r for r in latest.get("results", []) if r["status"] != "passed"]
            if not issues:
                st.success("最近一次体检全部通过，没有问题需要解释。")
            else:
                rule_id = st.selectbox("选择问题", [r["rule_id"] for r in issues])
                issue = next(r for r in issues if r["rule_id"] == rule_id)
                if st.button("解释这个问题", type="primary"):
                    placeholder = st.empty()
                    from auraderm.llm.client import make_client as _mk

                    c2 = _mk()
                    stream = _issue_stream(c2, issue, latest.get("dataset", "数据体检"))
                    text, meta = _stream_answer(c2, stream, placeholder)
                    source = "AI 生成" if meta and meta.get("source") == "llm" else "本地模式回答"
                    st.caption(f"来源：{source}")

    # ---- 报告摘要（保留为折叠区入口） ----
    with st.expander("📄 经营报告一键摘要"):
        st.markdown("基于平台计算的经营报告，生成 5 条以内的要点总结。")
        if st.button("生成报告摘要", type="primary"):
            from auraderm.analytics.reports import generate_markdown_report

            md = generate_markdown_report(include_charts=False)
            placeholder = st.empty()
            stream = _summary_stream(client, md)
            text, meta = _stream_answer(client, stream, placeholder)
            source = "AI 生成" if meta and meta.get("source") == "llm" else "本地模式回答"
            st.caption(f"来源：{source}")
            with st.expander("查看完整报告"):
                st.markdown(md)


def _issue_stream(client, issue, dataset):
    """质量解释流式生成器：yield (chunk, meta)。"""
    yield "", {"source": "template", "disclaimer": ""}
    from auraderm.llm.client import LLMUnavailable

    template = (f"数据体检发现：{issue.get('message', '')}。\n"
                f"处理建议：{issue.get('suggestion', '人工复核')}。")
    if not client.enabled:
        yield template, {"source": "template", "disclaimer": ""}
        return
    try:
        for chunk in client.provider.chat_stream([
            {"role": "system", "content": "你是医美机构数据助理。用大白话解释下面这个数据问题，"
                                          "给出 2-3 步处理思路，不涉及医疗诊断。"},
            {"role": "user", "content": template},
        ]):
            if chunk:
                yield chunk, None
    except LLMUnavailable:
        yield template, {"source": "template", "disclaimer": ""}


def _summary_stream(client, md):
    """报告摘要流式生成器。"""
    yield "", {"source": "template", "disclaimer": ""}
    from auraderm.llm.client import LLMUnavailable

    template = f"【报告要点】\n{md[:400]}"
    if not client.enabled:
        yield template, {"source": "template", "disclaimer": ""}
        return
    try:
        for chunk in client.provider.chat_stream([
            {"role": "system", "content": "你是医美机构经营分析师。请用 5 条以内要点总结这份经营报告，"
                                          "突出关键数字与风险提示。"},
            {"role": "user", "content": md[:3000]},
        ]):
            if chunk:
                yield chunk, None
    except LLMUnavailable:
        yield template, {"source": "template", "disclaimer": ""}


# =====================================================================
# 路由
# =====================================================================

ROLE_PAGES = {
    "🏠 总览（管理者/全员）": ["经营驾驶舱", "数据体检中心", "AI 助手"],
    "📋 运营/数据人员": ["数据接入", "数据体检中心", "经营分析"],
    "💼 管理者": ["经营分析", "经营驾驶舱"],
    "💬 咨询师/客服": ["客户跟进助手"],
    "🔬 医生/专业人员": ["皮肤评估助手"],
    "🛠️ 技术/IT": ["系统中心"],
}

PAGES = {
    "经营驾驶舱": page_overview,
    "数据体检中心": page_health,
    "经营分析": page_manage,
    "客户跟进助手": page_customer,
    "皮肤评估助手": page_clinic,
    "系统中心": page_tech,
    "数据接入": page_ingest,
    "AI 助手": page_ai_assistant,
}

st.sidebar.markdown(
    """
    <div style="padding:12px 8px">
      <div style="font-size:22px;font-weight:800">🩺 AuraDerm</div>
      <div style="font-size:12px;color:#888">医美机构数据平台 · 界面 v3</div>
    </div>
    """, unsafe_allow_html=True)
st.sidebar.caption(f"v{__version__} · 演示数据模式")

# ---- 登录门禁：未登录只显示登录表单 ----
role_key = _auth_gate()
if role_key is None:
    st.stop()

auth = st.session_state["auth"]
st.sidebar.markdown(
    f"""<div style="background:#f0f7ff;border-radius:10px;padding:10px;margin-bottom:6px">
        <div style="font-size:13px;color:#333">👤 {auth['name']}</div>
        <div style="font-size:11px;color:#888">账号：{auth['account']}</div></div>""",
    unsafe_allow_html=True)
if st.sidebar.button("🚪 退出登录", use_container_width=True):
    del st.session_state["auth"]
    st.rerun()

# ---- 按登录角色展示其页面（演示级 RBAC） ----
pages = ROLE_PAGES[role_key]
page = st.sidebar.radio("功能入口", pages, label_visibility="collapsed")
st.sidebar.markdown("---")
st.sidebar.caption("✅ 数据保存在本机 · 无需联网")

PAGES[page]()
