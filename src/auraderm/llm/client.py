"""LLM 增强模块（可选；确定性核心路径不依赖它）。

设计原则：
- 无 API key / 网络失败 / 超时 / 额度不足 → 一律自动降级为模板输出；
- LLM 只处理"数据事实"的措辞润色与解释，不参与质量评分、指标计算、预测；
- 任何 LLM 输出都带来源标记（llm/template）与免责声明；
- 禁止让 LLM 生成任何医疗诊断/治疗内容。
- Provider 抽象：`auraderm.llm.providers`（OfflineTemplateProvider / OpenAICompatibleProvider）。
"""

from __future__ import annotations

import logging
from typing import Any

from auraderm.config import Settings
from auraderm.llm.providers import (
    LLMProvider,
    LLMUnavailable,
    OpenAICompatibleProvider,
    make_provider,
)

logger = logging.getLogger(__name__)

# LLM 否定性回答检测（防"有数据却说没数据"的摆烂型幻觉）
_NEGATION_RE = __import__("re").compile(
    r"无法|未提供|没有数据|不存在|无法计算|没有该|未能获取|查不到")

DISCLAIMER = "以上内容由平台自动生成（模板/LLM 润色），仅用于数据工作辅助，不构成医疗建议。"


class LLMClient:
    """LLM 增强客户端：基于 LLMProvider 抽象（OfflineTemplate/OpenAICompatible）。

    - 未配置/失败 → OfflineTemplateProvider 确定性回退；
    - LLM 不参与质量评分、指标计算、预测等关键路径。
    """

    def __init__(self, settings: Settings | None = None,
                 provider: LLMProvider | None = None) -> None:
        from auraderm.config import get_settings  # noqa: PLC0415

        self.s = settings or get_settings()
        self.provider = provider or make_provider(self.s)
        # enabled = 使用真实 LLM 端点（OpenAI 兼容）且配置完整
        self.enabled = (isinstance(self.provider, OpenAICompatibleProvider)
                        and self.provider.enabled)
        if not self.enabled:
            logger.info("LLM 使用离线模板 Provider（确定性降级）")
        self.model = getattr(self.provider, "model", "")

    def chat(self, messages: list[dict], temperature: float = 0.3) -> str:
        if not self.enabled:
            raise LLMUnavailable("LLM 未启用（缺 key/base_url）")
        return self.provider.chat(messages, temperature=temperature)

    # ------------------------------------------------------------------
    # 业务能力（全部有确定性回退）
    # ------------------------------------------------------------------

    def explain_issue(self, issue: dict, dataset: str) -> dict[str, Any]:
        """对一条质量问题的自然语言解释。模板先行，LLM 可选润色。"""
        template = (
            f"【数据集 {dataset}】规则 `{issue.get('rule_id')}`（{issue.get('category')}，"
            f"严重度 {issue.get('severity')}）未通过：{issue.get('message', '')}。\n"
            f"违规样本示例：{issue.get('samples', [])[:3]}。\n"
            f"建议：{issue.get('suggestion', '人工复核')}。"
        )
        if not self.enabled:
            return {"text": template, "source": "template", "disclaimer": DISCLAIMER}
        try:
            text = self.chat([
                {"role": "system", "content": "你是数据分析师。请用简洁中文解释下面的数据质量规则问题，"
                                              "只描述数据事实与处理建议，不涉及任何医疗诊断或治疗内容。"},
                {"role": "user", "content": template},
            ])
            return {"text": text, "source": "llm", "disclaimer": DISCLAIMER}
        except LLMUnavailable:
            return {"text": template, "source": "template", "disclaimer": DISCLAIMER}

    def answer_metric_question(self, question: str, metrics: dict[str, Any]) -> dict[str, Any]:
        """自然语言指标问答：确定性意图匹配 + 真实指标值；LLM 仅可选润色。"""
        q = question.lower()
        intent = self._detect_intent(q)
        if intent is None:
            base = ("未识别到可查询的指标意图。可尝试：客户数量、项目分布、满意度、"
                    "转化率、月度趋势、数据质量。")
            return {"text": base, "intent": None, "source": "template", "disclaimer": DISCLAIMER}
        facts = self._render_facts(intent, metrics, q)
        if not self.enabled:
            return {"text": facts, "intent": intent, "source": "template", "disclaimer": DISCLAIMER}
        try:
            text = self.chat([
                {"role": "system", "content": "你是医美机构数据分析助手。基于给定事实用简洁中文回答，"
                                              "不得编造数字，不得给出医疗建议。"},
                {"role": "user", "content": f"问题：{question}\n事实数据：\n{facts}"},
            ])
            # 防摆烂：LLM 声称"无数据"而事实非空时，回退确定性事实（治本：避免 LLM 幻觉否定）
            if _NEGATION_RE.search(text) and "暂无数据" not in facts:
                return {"text": facts, "intent": intent, "source": "template", "disclaimer": DISCLAIMER}
            return {"text": text, "intent": intent, "source": "llm", "disclaimer": DISCLAIMER}
        except LLMUnavailable:
            return {"text": facts, "intent": intent, "source": "template", "disclaimer": DISCLAIMER}

    def answer_metric_question_stream(self, question: str, metrics: dict[str, Any]):
        """流式指标问答：yield (chunk, meta)。meta 在首个 chunk 前 yield（含 source/intent）。"""
        q = question.lower()
        intent = self._detect_intent(q)
        if intent is None:
            base = ("未识别到可查询的指标意图。可尝试：客户数量、项目分布、满意度、"
                    "转化率、月度趋势、数据质量。")
            yield base, {"source": "template", "intent": None, "disclaimer": DISCLAIMER}
            return
        facts = self._render_facts(intent, metrics, q)
        if not self.enabled:
            yield facts, {"source": "template", "intent": intent, "disclaimer": DISCLAIMER}
            return
        messages = [
            {"role": "system", "content": "你是医美机构数据分析助手。基于给定事实用简洁中文回答，"
                                          "不得编造数字，不得给出医疗建议。"},
            {"role": "user", "content": f"问题：{question}\n事实数据：\n{facts}"},
        ]
        try:
            meta_sent = False
            for chunk in self.provider.chat_stream(messages):
                if not meta_sent:
                    yield "", {"source": "llm", "intent": intent, "disclaimer": DISCLAIMER}
                    meta_sent = True
                if chunk:
                    yield chunk, None
        except LLMUnavailable:
            yield facts, {"source": "template", "intent": intent, "disclaimer": DISCLAIMER}

    def summarize(self, context: str, question: str = "") -> dict[str, Any]:
        """对结构化内容（如报告/指标）生成要点总结；失败降级为确定性截取。"""
        template = f"【确定性摘要】以下为要点提取：\n{context[:400]}"
        if not self.enabled:
            return {"text": template, "source": "template", "disclaimer": DISCLAIMER}
        try:
            text = self.provider.summarize(context, question)
            return {"text": text, "source": "llm", "disclaimer": DISCLAIMER}
        except LLMUnavailable:
            return {"text": template, "source": "template", "disclaimer": DISCLAIMER}

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------

    @staticmethod
    def _detect_intent(q: str) -> str | None:
        # 具体意图优先，patient（含"客户"）作为兜底，避免"客户满意度/客户预约"误路由
        intent_map = [
            ("lifecycle", ["生命周期", "漏斗", "客户旅程"]),
            ("appointments", ["到诊", "爽约", "预约", "取消", "appointment"]),
            ("satisfaction", ["满意", "satisfaction", "回访", "复诊", "投诉"]),
            ("conversion", ["转化", "conversion", "成交"]),
            ("procedure", ["项目", "procedure", "治疗", "营收", "收入", "revenue"]),
            ("monthly", ["趋势", "月度", "每月", "trend", "month"]),
            ("quality", ["质量", "quality", "缺失", "重复", "pii", "问题"]),
            ("patient", ["患者", "客户", "病人", "customer", "patient"]),
        ]
        for intent, kws in intent_map:
            if any(k in q for k in kws):
                return intent
        return None

    @staticmethod
    def _render_facts(intent: str, metrics: dict[str, Any], q: str = "") -> str:
        """把结构化指标渲染为业务化中文事实（非技术人员可读，无 JSON）。"""

        def fmt(v, suffix=""):
            return f"{v}{suffix}" if v not in (None, "None", "", []) else "暂无数据"

        def dist(items, names: dict[str, str], top: int = 3) -> str:
            if not items:
                return "暂无数据"
            parts = []
            for it in items[:top]:
                # 人数优先取 c/n 字段；标签取其余第一个非空字段
                k = it.get("c", it.get("n", ""))
                label_key = next((str(it[x]) for x in it if x not in ("c", "n", "count") and it[x] not in (None, "")), "")
                label = names.get(label_key, label_key)
                parts.append(f"{label} {k} 人" if label else f"{k} 人")
            return "、".join(parts)

        if intent == "patient":
            m = metrics.get("patient", {})
            if "error" in m:
                return "暂无客户统计（缺少数据）。"
            return (f"客户档案共 {fmt(m.get('total_customers'), ' 人')}。"
                    f"性别分布：{dist(m.get('by_gender', []), {'female': '女性', 'male': '男性', 'unknown': '未知'})}；"
                    f"主要来源渠道：{dist(m.get('by_channel', []), {})}。")
        if intent == "appointments":
            m = metrics.get("appointments", {})
            if "error" in m:
                return "暂无预约统计（缺少数据）。"
            return (f"近期预约共 {fmt(m.get('total_appointments'), ' 次')}，"
                    f"到诊率 {fmt(m.get('arrival_rate'), '%')}，"
                    f"爽约率 {fmt(m.get('no_show_rate'), '%')}，"
                    f"取消率 {fmt(m.get('cancel_rate'), '%')}。")
        if intent == "lifecycle":
            m = metrics.get("lifecycle", {})
            funnel = m.get("funnel", []) if m else []
            if not funnel:
                return "暂无客户生命周期数据（缺少数据）。"
            stages = " → ".join(f"{s.get('stage')}({s.get('rate')}%)" for s in funnel)
            return (f"客户生命周期漏斗（每 100 位客户）：{stages}。"
                    f"复诊环节流失最多，只有约 {fmt(funnel[-1].get('rate'), '%')} 的客户走到最后一步。")
        if intent == "satisfaction":
            m = metrics.get("satisfaction", {})
            if "error" in m:
                return "暂无满意度统计（缺少数据）。"
            return (f"近期共回访 {fmt(m.get('total_followups'), ' 位客户')}，"
                    f"平均满意度 {fmt(m.get('avg_satisfaction'))} 分（满分 5 分），"
                    f"复诊率 {fmt(m.get('revisit_rate'), '%')}，"
                    f"不良反应率 {fmt(m.get('adverse_rate'), '%')}。")
        if intent == "conversion":
            m = metrics.get("conversion", {})
            if "error" in m:
                return "暂无转化统计（缺少数据）。"
            return (f"近期共咨询 {fmt(m.get('total_consults'), ' 次')}，"
                    f"整体成交转化率 {fmt(m.get('overall_conversion'), '%')}。"
                    f"分类型：{dist(m.get('by_consult_type', []), {}, 3)}。")
        if intent == "procedure":
            m = metrics.get("procedure", {})
            if "error" in m:
                return "暂无项目统计（缺少数据）。"
            types = m.get("by_type", [])
            top = "、".join(f"{t.get('treatment_type')}({t.get('c')} 次)" for t in types[:5]) if types else "暂无数据"
            return (f"共执行 {fmt(m.get('total_treatments'), ' 个项目')}。"
                    f"热门项目 TOP5：{top}；"
                    f"价格区间分布：{dist(m.get('by_price_band', []), {})}。")
        if intent == "monthly":
            m = metrics.get("monthly", {})
            rows = m.get("monthly", []) if m else []
            if not rows:
                return "暂无月度趋势（缺少数据）。"
            recent = rows[-6:]
            parts = "；".join(f"{r.get('ym')} 营收 {fmt(r.get('revenue'), ' 元')}" for r in recent)
            return f"近 6 个月营收趋势：{parts}。"
        if intent == "quality":
            # 具体规则词优先给出针对性解释（确定性），否则回到最新体检报告
            rule_hits = {
                "重复": "客户编号/主键重复会导致统计与关联错乱，建议合并重复档案并保留最新版本。",
                "缺失": "关键字段缺失会导致指标计算偏差与跟进失效，建议补齐或标记为失联。",
                "年龄": "年龄超出合理范围多为录入口径问题，建议修正并校验 0-120。",
                "pii": "检出电话等敏感信息，需按掩码规则脱敏后再进入事实层。",
                "时间": "到诊时间早于预约时间说明时间逻辑冲突，建议统一录入口径。",
            }
            for kw, explain in rule_hits.items():
                if kw in q:
                    return f"关于「{kw}」问题：{explain}"
            m = metrics.get("quality", {})
            hist = m.get("history", []) if m else []
            if not hist:
                return "暂无质量报告历史（请先运行数据体检）。"
            latest = hist[-1]
            return (f"最新一次数据体检：{latest.get('dataset', '')} 健康分 "
                    f"{fmt(latest.get('score'), '/100')}，状态 {latest.get('status', '')}。")
        return "未识别到可查询的指标意图。"


def make_client(settings: Settings | None = None) -> LLMClient:
    from auraderm.config import get_settings  # noqa: PLC0415

    return LLMClient(settings or get_settings())
