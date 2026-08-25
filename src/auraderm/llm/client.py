"""LLM 增强模块（可选；确定性核心路径不依赖它）。

设计原则：
- 无 API key / 网络失败 / 超时 / 额度不足 → 一律自动降级为模板输出；
- LLM 只处理"数据事实"的措辞润色与解释，不参与质量评分、指标计算、预测；
- 任何 LLM 输出都带来源标记（llm/template）与免责声明；
- 禁止让 LLM 生成任何医疗诊断/治疗内容。
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

from auraderm.config import Settings

logger = logging.getLogger(__name__)

DISCLAIMER = "以上内容由平台自动生成（非 LLM/LLM 润色），仅用于数据工作辅助，不构成医疗建议。"


class LLMUnavailable(Exception):
    """LLM 不可用（无 key/网络失败/异常响应）。"""


class LLMClient:
    """OpenAI-compatible chat completions 客户端（httpx 实现，无 SDK 依赖）。"""

    def __init__(self, settings: Settings | None = None) -> None:
        self.s = settings
        self.base_url = (settings.llm_base_url or "").rstrip("/")
        self.api_key = settings.llm_api_key or ""
        self.model = settings.llm_model or ""
        self.timeout = settings.llm_timeout_seconds or 30.0
        self.max_tokens = settings.llm_max_tokens or 800
        self.enabled = bool(settings and settings.llm_enabled and self.api_key and self.base_url)
        if settings and settings.llm_enabled and not (self.api_key and self.base_url):
            logger.warning("LLM 已启用但缺少 api_key/base_url，将自动降级为模板模式")

    def chat(self, messages: list[dict], temperature: float = 0.3) -> str:
        if not self.enabled:
            raise LLMUnavailable("LLM 未启用（缺 key/base_url）")
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": self.max_tokens,
        }
        try:
            resp = httpx.post(url, json=payload,
                              headers={"Authorization": f"Bearer {self.api_key}"},
                              timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
            return str(data["choices"][0]["message"]["content"]).strip()
        except Exception as e:  # noqa: BLE001
            logger.warning("LLM 调用失败，降级模板: %s", e)
            raise LLMUnavailable(str(e)) from e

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
        facts = self._render_facts(intent, metrics)
        if not self.enabled:
            return {"text": facts, "intent": intent, "source": "template", "disclaimer": DISCLAIMER}
        try:
            text = self.chat([
                {"role": "system", "content": "你是医美机构数据分析助手。基于给定事实用简洁中文回答，"
                                              "不得编造数字，不得给出医疗建议。"},
                {"role": "user", "content": f"问题：{question}\n事实数据：\n{facts}"},
            ])
            return {"text": text, "intent": intent, "source": "llm", "disclaimer": DISCLAIMER}
        except LLMUnavailable:
            return {"text": facts, "intent": intent, "source": "template", "disclaimer": DISCLAIMER}

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------

    @staticmethod
    def _detect_intent(q: str) -> str | None:
        intent_map = [
            ("patient", ["患者", "客户", "病人", "customer", "patient"]),
            ("satisfaction", ["满意", "satisfaction", "回访", "投诉"]),
            ("conversion", ["转化", "conversion", "成交"]),
            ("procedure", ["项目", "procedure", "治疗", "营收", "收入", "revenue"]),
            ("monthly", ["趋势", "月度", "每月", "trend", "month"]),
            ("quality", ["质量", "quality", "缺失", "重复", "pii", "问题"]),
        ]
        for intent, kws in intent_map:
            if any(k in q for k in kws):
                return intent
        return None

    @staticmethod
    def _render_facts(intent: str, metrics: dict[str, Any]) -> str:
        import json  # noqa: PLC0415

        if intent == "patient":
            m = metrics.get("patient", {})
            if "error" in m:
                return "暂无客户统计（缺少数据）。"
            return (f"客户总数 {m.get('total_patients')}；平均年龄 {m.get('avg_age')}；"
                    f"性别分布 {json.dumps(m.get('by_gender', []), ensure_ascii=False)}；"
                    f"渠道分布 {json.dumps(m.get('by_channel', [])[:3], ensure_ascii=False)}。")
        if intent == "satisfaction":
            m = metrics.get("satisfaction", {})
            if "error" in m:
                return "暂无满意度统计（缺少数据）。"
            return (f"回访 {m.get('total_followups')} 条，平均满意度 {m.get('avg_satisfaction')}（1-5），"
                    f"投诉率 {m.get('complaint_rate')}%；范围外满意度值 {m.get('out_of_range_satisfaction')} 条（数据质量问题）。")
        if intent == "conversion":
            m = metrics.get("conversion", {})
            if "error" in m:
                return "暂无转化统计（缺少数据）。"
            return (f"咨询 {m.get('total_consults')} 条，整体转化率 {m.get('overall_conversion')}%；"
                    f"分渠道 {json.dumps(m.get('by_channel', [])[:3], ensure_ascii=False)}。")
        if intent == "procedure":
            m = metrics.get("procedure", {})
            if "error" in m:
                return "暂无项目统计（缺少数据）。"
            return (f"项目总数 {m.get('total_procedures')}；平均金额 {m.get('avg_price')}；"
                    f"TOP 项目 {json.dumps(m.get('top_procedures', [])[:5], ensure_ascii=False)}；"
                    f"分类分布 {json.dumps(m.get('by_category', [])[:5], ensure_ascii=False)}。")
        if intent == "monthly":
            m = metrics.get("monthly", {})
            if "error" in m:
                return "暂无月度趋势（缺少数据）。"
            rows = m.get("monthly", [])
            return f"月度营收：{json.dumps(rows[-6:], ensure_ascii=False)}。"
        if intent == "quality":
            m = metrics.get("quality", {})
            hist = m.get("history", [])
            if not hist:
                return "暂无质量报告历史（请先运行治理）。"
            return f"最新质量报告：{json.dumps(hist[-3:], ensure_ascii=False)}。"
        return "未知意图。"


def make_client(settings: Settings | None = None) -> LLMClient:
    from auraderm.config import get_settings  # noqa: PLC0415

    return LLMClient(settings or get_settings())
