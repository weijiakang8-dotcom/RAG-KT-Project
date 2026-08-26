"""声明式数据质量规则：规则定义、加载与校验。

规则以 JSON 形式声明（`src/auraderm/resources/quality_rules/*.json`），
每个规则包含：id、类别（completeness/uniqueness/validity/consistency/privacy）、
严重级别、检查类型（check）、目标列、参数与修复建议。
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field

RULES_DIR = Path(__file__).resolve().parent.parent / "resources" / "quality_rules"

CHECK_TYPES = {
    "missing_rate",
    "unique_subset",
    "range",
    "type_number",
    "category_in",
    "outlier_iqr",
    "pii",
    "date_format",
    "naming",
    "fk_orphan",
    "time_logic",
}


class RuleSpec(BaseModel):
    id: str
    category: str = Field(pattern="^(completeness|uniqueness|validity|consistency|privacy)$")
    severity: str = Field(pattern="^(low|medium|high)$")
    check: str
    columns: list[str] | None = None
    params: dict = Field(default_factory=dict)
    description: str = ""
    suggestion: str = ""


def load_rule_set(name: str) -> list[RuleSpec]:
    """加载一组规则（JSON 文件）。未知检查类型直接报错，保证规则可信。"""
    p = RULES_DIR / f"{name}.json"
    if not p.exists():
        raise FileNotFoundError(f"规则集不存在: {p}")
    raw = json.loads(p.read_text(encoding="utf-8"))
    rules = [RuleSpec(**r) for r in raw]
    unknown = {r.check for r in rules} - CHECK_TYPES
    if unknown:
        raise ValueError(f"规则集 {name} 含未知检查类型: {unknown}")
    return rules


def list_rule_sets() -> list[str]:
    return sorted(p.stem for p in RULES_DIR.glob("*.json"))
