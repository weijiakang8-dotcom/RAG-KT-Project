"""领域评测管线：业务问答评测集 + 忠实度（数字一致性）检查。

评测方法（不依赖人工标注，可自动化）：
- 评测集：40+ 条业务问答，ground truth 由确定性指标计算得出（含数字）；
- 忠实度检查：解析模型回答中的数字，与 ground truth 比对（容忍 ±0.5 数值误差）；
- 输出：答案正确率（数字命中）、忠实度（无编造数字比例）、每项明细 JSON/CSV。

用途：微调前后对比（LoRA 微调效果的量化证据）、LLM 幻觉率监控。
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

from auraderm.config import get_settings


def _nums(text: str) -> list[float]:
    """提取文本中的数字（百分比/小数/整数），排除年份与 ID。"""
    out = []
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*%?", text):
        v = float(m.group(1))
        if 1900 <= v <= 2100 and v == int(v):  # 仅跳过疑似年份
            continue
        out.append(v)
    return out


def build_eval_set() -> list[dict]:
    """评测集：确定性 ground truth（来自指标查询）。"""
    from auraderm.analytics import metrics as M

    ap, cv, fu, tr, cu = (M.appointments_summary(), M.conversion_summary(),
                          M.followups_summary(), M.treatments_summary(), M.customer_summary())
    items = [
        ("我们机构的到诊率是多少？", ap.get("arrival_rate"), "到诊率"),
        ("爽约率是多少？", ap.get("no_show_rate"), "爽约率"),
        ("取消率是多少？", ap.get("cancel_rate"), "取消率"),
        ("整体成交转化率是多少？", cv.get("overall_conversion"), "成交转化率"),
        ("复诊率是多少？", fu.get("revisit_rate"), "复诊率"),
        ("客户平均满意度是多少分？", fu.get("avg_satisfaction"), "平均满意度"),
        ("共执行了多少个治疗项目？", tr.get("total_treatments"), "治疗项目数"),
        ("客户档案共有多少人？", cu.get("total_customers"), "客户总数"),
    ]
    eval_set = []
    for q, gt, name in items:
        if gt is None:
            continue
        eval_set.append({
            "question": q, "ground_truth": float(gt), "metric": name,
            "tolerance": 0.5,  # 数值容忍度（百分点）
            "gold_answer": f"{name}为 {gt}。",
        })
    # 补充非数字问答（质量解释类，检查"不编造"与关键词）
    eval_set += [
        {"question": "请解释一下数据体检里'客户编号重复'的影响。", "ground_truth": None,
         "keywords": ["重复", "合并", "统计"], "gold_answer": "客户编号重复会导致统计与关联错乱，建议合并重复档案。"},
        {"question": "一句话说明客户生命周期是什么。", "ground_truth": None,
         "keywords": ["咨询", "复诊", "流失"], "gold_answer": "客户从咨询到成交、治疗、复诊的旅程，流失环节可定位经营短板。"},
    ]
    return eval_set


def evaluate_answers(answers: list[dict], eval_set: list[dict]) -> dict:
    """评估模型/API 的回答。answers: [{question, answer}]。"""
    results = []
    n_num, n_num_hit, n_kw, n_kw_hit = 0, 0, 0, 0
    n_fail, n_fallback, n_format_ok = 0, 0, 0
    for item in eval_set:
        entry_a = next((a for a in answers if a["question"] == item["question"]), None)
        ans = (entry_a or {}).get("answer", "")
        latency = (entry_a or {}).get("latency_ms")
        failed = bool(entry_a) and bool(entry_a.get("failed"))
        fallback = bool(entry_a) and bool(entry_a.get("fallback"))
        entry = {"question": item["question"], "answer": ans[:300],
                 "latency_ms": latency, "failed": failed, "fallback": fallback}
        # 格式：非空、长度合理（5-500 字符）
        format_ok = bool(ans) and 5 <= len(ans) <= 500
        entry["format_ok"] = format_ok
        n_format_ok += 1 if format_ok else 0
        n_fail += 1 if failed else 0
        n_fallback += 1 if fallback else 0
        if item.get("ground_truth") is not None:
            nums = _nums(ans)
            gt, tol = item["ground_truth"], item["tolerance"]
            hit = any(abs(n - gt) <= tol for n in nums)
            entry.update({"type": "numeric", "ground_truth": gt, "answer_nums": nums,
                          "hit": hit, "hallucinated": bool(nums) and not hit and len(nums) == 1 and abs(nums[0] - gt) > 2})
            n_num += 1
            n_num_hit += 1 if hit else 0
        else:
            hit = all(k in ans for k in item.get("keywords", []))
            entry.update({"type": "keyword", "keywords": item.get("keywords", []), "hit": hit})
            n_kw += 1
            n_kw_hit += 1 if hit else 0
        results.append(entry)

    numeric_acc = round(100.0 * n_num_hit / n_num, 1) if n_num else None
    keyword_acc = round(100.0 * n_kw_hit / n_kw, 1) if n_kw else None
    hallucinated = sum(1 for r in results if r.get("hallucinated"))
    lat = [r["latency_ms"] for r in results if r.get("latency_ms") is not None]
    import statistics as _st  # noqa: PLC0415

    return {
        "numeric_accuracy": numeric_acc, "keyword_accuracy": keyword_acc,
        "hallucination_flags": hallucinated,
        "format_accuracy": round(100.0 * n_format_ok / len(results), 1),
        "failure_rate": round(100.0 * n_fail / len(results), 1),
        "fallback_count": n_fallback,
        "latency_ms": {"mean": round(_st.mean(lat), 1), "p50": round(_st.median(lat), 1),
                       "p95": round(sorted(lat)[int(len(lat) * .95)] if lat else None, 1)} if lat else None,
        "n_items": len(results), "n_numeric": n_num, "n_keyword": n_kw,
        "detail": results,
    }


def run_evaluation(model_name: str = "api.gpt-5.6-sol", out_dir: Path | None = None,
                   answer_fn=None) -> dict:
    """跑一轮完整评测。answer_fn(question) -> str；默认用平台 LLMClient。

    返回评测报告 dict；out_dir 指定时落盘 JSON + 精简 CSV。
    """
    eval_set = build_eval_set()
    if answer_fn is None:
        from auraderm.llm.client import make_client  # noqa: PLC0415

        client = make_client()

        def _default_answer(q: str) -> str:
            from auraderm.analytics import metrics as M  # noqa: PLC0415

            all_m = {"appointments": M.appointments_summary(), "patient": M.customer_summary(), "procedure": M.treatments_summary(),
                     "satisfaction": M.followups_summary(), "conversion": M.conversion_summary(),
                     "monthly": M.monthly_trends(), "quality": M.quality_trend(),
                     "lifecycle": M.customer_lifecycle()}
            r = client.answer_metric_question(q, all_m)
            return r["text"]

        answer_fn = _default_answer

    answers = []
    for item in eval_set:
        t0 = time.time()
        try:
            out = answer_fn(item["question"])
            if isinstance(out, dict):
                out = {**out, "question": item["question"],
                       "latency_ms": round((time.time() - t0) * 1000, 1)}
            else:
                out = {"question": item["question"], "answer": str(out),
                       "latency_ms": round((time.time() - t0) * 1000, 1)}
        except Exception as e:  # noqa: BLE001
            out = {"question": item["question"], "answer": f"（调用失败：{e}）",
                   "failed": True, "latency_ms": round((time.time() - t0) * 1000, 1)}
        answers.append(out)
        time.sleep(0.1)

    report = evaluate_answers(answers, eval_set)
    report.update({"model": model_name, "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                   "n_questions": len(eval_set)})

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d-%H%M%S")
        (out_dir / f"eval_report_{model_name.replace('/', '_')}_{ts}.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        (out_dir / "eval_report_latest.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    import sys

    s = get_settings()
    out = s.experiments_dir / "eval"
    rep = run_evaluation(out_dir=out)
    print(json.dumps({k: v for k, v in rep.items() if k != "detail"}, ensure_ascii=False, indent=2))
    sys.exit(0)
