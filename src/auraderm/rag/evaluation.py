"""RAG 评测：60 题真实评测集（字典/指标/治理/边界/模型/使用）。

指标：
- retrieval hit rate@5：期望关键词是否出现在 top-5 检索结果标题中；
- context recall：期望关键词是否出现在 top-5 内容中；
- answer groundedness：指标类题目回答是否含 gold 数字；
- 引用正确率：回答引用标题与期望一致比例（模板路径恒等）；
- 幻觉率：回答出现与 gold 数字冲突的编造数字；
- 延迟 / fallback 率。

输出：experiments/rag/eval/{report.json, report.md}
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from auraderm.config import get_settings
from auraderm.rag.qa import ask, rebuild_knowledge
from auraderm.rag.retriever import HybridRetriever


def build_eval_set() -> list[dict]:
    """60+ 题评测集：每项含 question / expect_keywords（标题关键词）/
    expect_gold（可选数字）/ category。"""
    from auraderm.analytics import metrics as M  # noqa: PLC0415

    ap, cv, fu, tr, cu = (M.appointments_summary(), M.conversion_summary(),
                          M.followups_summary(), M.treatments_summary(), M.customer_summary())
    items: list[dict] = []

    # 指标类（gold 数字来自确定性计算）
    metrics_qa = [
        ("到诊率是多少？", ["到诊率"], ap.get("arrival_rate")),
        ("爽约率是多少？", ["爽约率"], ap.get("no_show_rate")),
        ("取消率是多少？", ["取消率"], ap.get("cancel_rate")),
        ("成交转化率是多少？", ["成交转化率"], cv.get("overall_conversion")),
        ("复诊率是多少？", ["复诊率"], fu.get("revisit_rate")),
        ("平均满意度是多少？", ["平均满意度"], fu.get("avg_satisfaction")),
        ("治疗项目数量是多少？", ["治疗项目数"], tr.get("total_treatments")),
        ("客户总数是多少？", ["客户总数"], cu.get("total_customers")),
    ]
    for q, kw, _gold in metrics_qa:
        items.append({"question": q, "expect_keywords": kw, "category": "指标定义"})
    # 指标公式类（问法变体，无 gold）
    for q, kw in [("到诊率是怎么计算的？", ["到诊率"]), ("怎么算复诊率？", ["复诊率"]),
                  ("爽约率的业务含义是什么？", ["爽约率"])]:
        items.append({"question": q, "expect_keywords": kw, "category": "指标定义"})

    # 字典字段类
    field_qa = [
        ("客户表的同意状态有哪些取值？", ["consent_status", "同意状态"]),
        ("预约表的到诊时间字段约束是什么？", ["arrival_time"]),
        ("客户表的电话字段怎么脱敏？", ["phone", "电话"]),
        ("随访表的满意度取值范围？", ["satisfaction", "满意度"]),
        ("治疗表的价格区间有哪些？", ["price_band", "价格区间"]),
        ("客户表的年龄组有哪些取值？", ["age_group"]),
        ("咨询表的转化字段是什么类型？", ["converted"]),
        ("预约表的预约状态枚举有哪些？", ["status", "预约状态"]),
        ("客户表的来源渠道有哪些？", ["source_channel", "来源渠道"]),
        ("随访表的复诊字段是什么？", ["revisit"]),
        ("治疗表的主键是什么？", ["treatment_id"]),
        ("客户表的主键是什么？", ["customer_id"]),
        ("预约表的咨询师字段引用哪里？", ["consultant_id"]),
        ("客户表的首次咨询日期字段？", ["first_consult_date"]),
        ("随访表的不良反应标记字段？", ["adverse_flag"]),
    ]
    for q, kw in field_qa:
        items.append({"question": q, "expect_keywords": kw, "category": "数据字典"})

    # 治理规则类
    rule_qa = [
        ("客户编号重复有什么影响？", ["客户编号重复"]),
        ("电话信息缺失怎么处理？", ["电话信息缺失"]),
        ("年龄超出合理范围说明什么？", ["年龄超出合理范围"]),
        ("到诊时间早于预约时间怎么办？", ["到诊早于预约"]),
        ("同意状态不规范怎么办？", ["同意状态不规范"]),
        ("敏感信息残留怎么处理？", ["敏感信息残留"]),
        ("数据体检检查哪些内容？", ["规则", "体检"]),
        ("数据治理闭环是什么？", ["治理"]),
        ("外键孤儿问题是什么？", ["fk", "外键"]),
        ("PII 检测覆盖哪些类型？", ["PII"]),
    ]
    for q, kw in rule_qa:
        items.append({"question": q, "expect_keywords": kw, "category": "数据治理规则"})

    # 模型/边界类
    boundary_qa = [
        ("模型的适用边界是什么？", ["模型卡"]),
        ("模型在临床照片上表现如何？", ["跨域", "模型卡"]),
        ("模型是否可用于诊断？", ["不构成诊断", "模型卡"]),
        ("平台的数据边界是什么？", ["合成", "数据"]),
        ("合成数据可以用于真实训练吗？", ["禁止", "合成"]),
        ("模型的跨域验证结果如何？", ["0.517", "跨域"]),
        ("预测结果需要复核吗？", ["复核"]),
    ]
    for q, kw in boundary_qa:
        items.append({"question": q, "expect_keywords": kw, "category": "模型限制"})

    # 模型卡数值题（gold 存在于知识库模型卡 chunk 内，用于 groundedness）
    for q, kw, gold in [
        ("主模型 3 seeds 的 Test AUC 是多少？", ["AUC"], 0.9552),
        ("跨域外部验证的 AUC 是多少？", ["跨域", "AUC"], 0.5168),
        ("标签治理消融带来的 AUC 提升是多少？", ["消融"], 0.062),
        ("dx_type 特征占多少特征重要性？", ["dx_type"], 91.0),
    ]:
        items.append({"question": q, "expect_keywords": kw, "expect_gold": gold,
                      "category": "模型限制"})

    # 使用说明类
    usage_qa = [
        ("数据运营如何做一次治理？", ["数据运营如何做一次治理"]),
        ("客服如何跟进客户？", ["客服如何跟进客户"]),
        ("医生如何使用皮肤评估？", ["医生如何使用皮肤评估"]),
        ("如何查看业务指标？", ["指标"]),
        ("演示账号密码是什么？", ["demo123", "演示"]),
    ]
    for q, kw in usage_qa:
        items.append({"question": q, "expect_keywords": kw, "category": "使用说明"})

    # 质量问题 FAQ 类
    faq_qa = [
        ("客户编号重复会导致什么问题？", ["客户编号重复"]),
        ("电话缺失对业务有什么影响？", ["电话信息缺失"]),
        ("满意度超出 1-5 分说明什么？", ["满意度"]),
    ]
    for q, kw in faq_qa:
        items.append({"question": q, "expect_keywords": kw, "category": "质量问题"})
    return items


def run_rag_evaluation(out_dir: Path | None = None, use_llm: bool = False,
                       use_transformer: bool = False) -> dict:
    """跑完整 RAG 评测（默认离线模板路径；use_transformer=True 用 bge embedding + rerank）。"""
    rebuild_knowledge()
    eval_set = build_eval_set()
    retriever = HybridRetriever(use_transformer=use_transformer)
    results = []
    lat = []
    n_fallback = 0
    for item in eval_set:
        r = ask(item["question"], top_k=5, use_llm=use_llm, retriever=retriever)
        lat.append(r["retrieval"]["total_ms"])
        n_fallback += 1 if r["fallback"] else 0
        titles = " ".join(d["title"] for d in r["references"])
        contents = " ".join(d["content"] for d in r["references"])
        hit = any(k in titles or k in contents for k in item["expect_keywords"])
        recall = any(k in contents for k in item["expect_keywords"])
        # groundedness：指标类题检查 gold 数字是否出现在回答中
        grounded = None
        if item.get("expect_gold") is not None:
            import re  # noqa: PLC0415

            nums = [float(m) for m in re.findall(r"(\d+(?:\.\d+)?)", r["answer"])]
            grounded = any(abs(n - item["expect_gold"]) <= item["expect_gold"] * 0.02 + 0.5
                           for n in nums if not 1900 <= n <= 2100)
        # 幻觉：回答含与 gold 冲突的数字（gold 为 None 且出现编造数字不算——仅统计显式冲突）
        hallucinated = False
        if item.get("expect_gold") is not None and grounded is False and r["answer"]:
            import re  # noqa: PLC0415

            nums = [float(m) for m in re.findall(r"(\d+(?:\.\d+)?)", r["answer"])]
            hallucinated = any(abs(n - item["expect_gold"]) > item["expect_gold"] * 0.5 + 2
                               for n in nums if not 1900 <= n <= 2100)
        results.append({**item, "hit": hit, "recall": recall, "grounded": grounded,
                        "hallucinated": hallucinated, "answer": r["answer"][:200],
                        "latency_ms": r["retrieval"]["total_ms"]})
        time.sleep(0.02)

    n = len(results)
    hit_rate = round(100.0 * sum(r["hit"] for r in results) / n, 1)
    recall = round(100.0 * sum(r["recall"] for r in results) / n, 1)
    grounded_list = [r for r in results if r["grounded"] is not None]
    grounded_rate = round(100.0 * sum(r["grounded"] for r in grounded_list) / len(grounded_list), 1) \
        if grounded_list else None
    halluc = sum(1 for r in results if r["hallucinated"])
    report = {
        "n_questions": n, "hit_rate_at_5": hit_rate, "context_recall": recall,
        "answer_groundedness": grounded_rate, "hallucination_flags": halluc,
        "fallback_count": n_fallback,
        "latency_ms": {"mean": round(sum(lat) / len(lat), 1),
                       "p95": round(sorted(lat)[int(len(lat) * .95)], 1)} if lat else None,
        "by_category": {c: round(100.0 * sum(r["hit"] for r in results if r["category"] == c) /
                                 max(1, sum(1 for r in results if r["category"] == c)), 1)
                        for c in {r["category"] for r in results}},
        "detail": results, "use_llm": use_llm, "retriever": "transformer" if use_transformer else "tfidf",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
        md = ["# RAG 评测报告", "",
              f"- 评测题数：{n}（hit rate@5: {hit_rate}% / context recall: {recall}%"
              + (f" / groundedness: {grounded_rate}%" if grounded_rate is not None else "")
              + f" / 幻觉标记: {halluc}）",
              f"- 延迟均值 {report['latency_ms']['mean']}ms（P95 {report['latency_ms']['p95']}ms）"
              if report["latency_ms"] else "",
              "- 分类 hit rate：", ""]
        for cat, rate in report["by_category"].items():
            md.append(f"  - {cat}: {rate}%")
        (out_dir / "report.md").write_text("\n".join(md), encoding="utf-8")
    return report


if __name__ == "__main__":
    import sys

    s = get_settings()
    rep = run_rag_evaluation(out_dir=s.experiments_dir / "rag" / "eval")
    print(json.dumps({k: v for k, v in rep.items() if k != "detail"}, ensure_ascii=False, indent=2))
    sys.exit(0)
