"""LLM Provider 抽象：可插拔、可离线测试。

LLMProvider
├── OfflineTemplateProvider（默认，确定性模板，零网络）
└── OpenAICompatibleProvider（OpenAI-compatible chat/completions）

约束：
- 任何 provider 的输出都不参与质量评分、指标计算、模型预测等关键路径；
- 输出必须带来源标记（llm/template）与免责声明；
- 禁止生成诊断/治疗内容。
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)

DISCLAIMER = "以上内容由平台自动生成（模板/LLM 润色），仅用于数据工作辅助，不构成医疗建议。"


class LLMUnavailable(Exception):
    """LLM 不可用（未启用/网络失败/异常响应）。"""


class LLMProvider(ABC):
    """LLM 提供者接口。"""

    name: str = "base"

    @abstractmethod
    def chat(self, messages: list[dict], temperature: float = 0.3) -> str:
        """发送对话，返回文本。失败抛 LLMUnavailable。"""

    def chat_stream(self, messages: list[dict], temperature: float = 0.3):
        """流式对话：逐段 yield 文本。默认按句切分 chat 结果（模板/兜底路径）。"""
        text = self.chat(messages, temperature=temperature)
        import re  # noqa: PLC0415

        for chunk in re.split(r"(?<=[。！？!?；\n])", text):
            if chunk:
                yield chunk

    def summarize(self, context: str, question: str = "") -> str:
        """对结构化事实生成自然语言总结（模板/LLM 均可）。"""
        return self.chat([
            {"role": "system", "content": "你是医美机构数据分析助手。只基于给定事实简洁总结，"
                                          "不编造数字，不给出医疗建议。"},
            {"role": "user", "content": f"背景事实：{context}\n问题：{question}"},
        ])


class OfflineTemplateProvider(LLMProvider):
    """离线模板 Provider：确定性规则输出，无需任何外部服务。"""

    name = "offline_template"

    def chat(self, messages: list[dict], temperature: float = 0.3) -> str:
        user = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
        if "编造" not in str(user) and "解释" in str(user):
            # 质量解释类请求 → 结构化模板
            return "【确定性模板解释】" + str(user)[:400]
        return "【确定性模板回答】基于给定事实：" + str(user)[:400]


class OpenAICompatibleProvider(LLMProvider):
    """OpenAI-compatible chat/completions（httpx 实现，无 SDK 依赖）。"""

    name = "openai_compatible"

    def __init__(self, base_url: str, api_key: str, model: str,
                 timeout: float = 30.0, max_tokens: int = 800) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.enabled = bool(base_url and api_key and model)

    def chat(self, messages: list[dict], temperature: float = 0.3) -> str:
        if not self.enabled:
            raise LLMUnavailable("LLM 未启用（缺 base_url/api_key/model）")
        import httpx  # noqa: PLC0415

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": self.max_tokens,
        }
        try:
            resp = httpx.post(f"{self.base_url}/chat/completions", json=payload,
                              headers={"Authorization": f"Bearer {self.api_key}"},
                              timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
            return str(data["choices"][0]["message"]["content"]).strip()
        except Exception as e:  # noqa: BLE001
            logger.warning("LLM 调用失败，降级模板: %s", e)
            raise LLMUnavailable(str(e)) from e

    def chat_stream(self, messages: list[dict], temperature: float = 0.3):
        """流式对话：SSE 逐段解析（data: 行），失败时回退按句切分。"""
        if not self.enabled:
            raise LLMUnavailable("LLM 未启用（缺 base_url/api_key/model）")
        import httpx  # noqa: PLC0415

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": self.max_tokens,
            "stream": True,
        }
        try:
            with httpx.stream("POST", f"{self.base_url}/chat/completions",
                              json=payload,
                              headers={"Authorization": f"Bearer {self.api_key}"},
                              timeout=self.timeout) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    import json as _json  # noqa: PLC0415

                    try:
                        delta = _json.loads(data)["choices"][0]["delta"].get("content")
                    except (KeyError, IndexError, _json.JSONDecodeError):
                        delta = None
                    if delta:
                        yield delta
        except Exception as e:  # noqa: BLE001
            logger.warning("LLM 流式调用失败，回退整句输出: %s", e)
            yield from super().chat_stream(messages, temperature=temperature)


def make_provider(settings=None) -> LLMProvider:  # noqa: ANN001
    """按配置构建 provider；未配置/不可用时回退 OfflineTemplateProvider。"""
    from auraderm.config import get_settings  # noqa: PLC0415

    s = settings or get_settings()
    if s.llm_enabled and s.llm_api_key and s.llm_base_url:
        return OpenAICompatibleProvider(
            base_url=s.llm_base_url, api_key=s.llm_api_key, model=s.llm_model,
            timeout=s.llm_timeout_seconds, max_tokens=s.llm_max_tokens)
    return OfflineTemplateProvider()
