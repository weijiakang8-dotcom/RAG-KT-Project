"""数据质量评分：按维度聚合规则结果，输出 0–100 总分。

维度：completeness（完整性）/ uniqueness（唯一性）/ validity（有效性）/
consistency（一致性）/ privacy（隐私）。权重可配置（默认均等），
严重级别影响加权（high=3, medium=2, low=1）。
"""

from __future__ import annotations

from typing import Any

DIMENSION_WEIGHTS = {
    "completeness": 0.25,
    "uniqueness": 0.20,
    "validity": 0.25,
    "consistency": 0.15,
    "privacy": 0.15,
}
SEVERITY_WEIGHT = {"low": 1.0, "medium": 1.5, "high": 2.0}


def compute_quality_score(results: list[dict[str, Any]]) -> dict[str, Any]:
    """从规则执行结果计算总分与分维度分。

    results: 每条含 rule_id/category/severity/passed/violation_rate 等。
    规则通过 → 该规则维度贡献满权重；未通过 → 按 (1 - min(1, violation_rate*10)) 衰减。
    分数 = Σ(维度加权平均) × 100。
    """
    dim_scores: dict[str, list[float]] = {d: [] for d in DIMENSION_WEIGHTS}
    rule_detail: list[dict[str, Any]] = []
    for r in results:
        severity = SEVERITY_WEIGHT.get(r.get("severity", "medium"), 1.5)
        w = severity
        if r.get("passed"):
            score = 1.0
        else:
            rate = min(1.0, float(r.get("violation_rate", 0.0)) * 10)
            score = max(0.0, 1.0 - rate)
        dim = r.get("category", "validity")
        if dim in dim_scores:
            dim_scores[dim].append(score * w)
            dim_scores[dim].append(w)  # 权重作为分母项配对存储（见下）
        rule_detail.append({
            "rule_id": r.get("rule_id"),
            "category": dim,
            "severity": r.get("severity"),
            "passed": bool(r.get("passed")),
            "weight": w,
            "score": round(score, 4),
        })

    # 权重配对处理：dim_scores[dim] = [score*w1, w1, score*w2, w2, ...]
    dim_out: dict[str, float] = {}
    total_weighted = 0.0
    total_weight = 0.0
    for dim, wsum in DIMENSION_WEIGHTS.items():
        vals = dim_scores.get(dim) or []
        if not vals:
            dim_out[dim] = 100.0
            continue
        sw = sum(vals[0::2])
        ww = sum(vals[1::2])
        dscore = (sw / ww) if ww else 1.0
        dim_out[dim] = round(dscore * 100, 2)
        total_weighted += dscore * wsum
        total_weight += wsum

    total = round((total_weighted / total_weight) * 100, 2) if total_weight else 100.0
    return {"total": total, "dimensions": dim_out, "rules": rule_detail}
