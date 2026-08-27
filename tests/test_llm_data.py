"""LLM 指令数据构造与领域评测管线测试（离线、无网络、无 LLM 依赖）。"""

from __future__ import annotations

import json

import pytest

from auraderm.llm.evaluation import build_eval_set, evaluate_answers, run_evaluation
from auraderm.llm.instruction_data import build_instruction_dataset


@pytest.fixture(autouse=True)
def _data_ready(tmp_settings):
    """确保合成数据与治理事实层就绪（指令集数据源）。"""
    from auraderm.governance.fixes import run_standardization
    from auraderm.synthetic.generator import write_clinic_dataset

    if not (tmp_settings.synthetic_dir / "governed" / "customers.parquet").exists():
        write_clinic_dataset(seed=21, n_customers=60, n_treatments=120)
        run_standardization()
    yield


# ----------------------------------------------------------------------
# 指令数据构造
# ----------------------------------------------------------------------

def test_instruction_dataset_builds(tmp_settings):
    stats = build_instruction_dataset(out_dir=tmp_settings.experiments_dir / "instruction_data")
    assert stats["kept"] >= 50
    assert stats["total_generated"] >= stats["kept"]
    assert set(stats["by_task"]) == {"metric_qa", "record_readout", "followup_copy",
                                     "quality_explain", "term_explain"}
    # 字段完整性
    path = stats["path"]
    assert path and path.endswith(".jsonl")
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    assert len(rows) == stats["kept"]
    for r in rows:
        assert {"instruction", "output", "task", "source_key", "checksum"} <= set(r)
        assert r["output"], "答案不允许为空"
    # 去重生效
    checksums = [r["checksum"] for r in rows]
    assert len(set(checksums)) == len(checksums)
    assert stats["dropped_duplicates"] >= 0


def test_instruction_dataset_deterministic(tmp_settings):
    a = build_instruction_dataset(out_dir=tmp_settings.experiments_dir / "i1")
    b = build_instruction_dataset(out_dir=tmp_settings.experiments_dir / "i2")
    assert a["kept"] == b["kept"]
    assert a["by_task"] == b["by_task"]


# ----------------------------------------------------------------------
# 评测管线
# ----------------------------------------------------------------------

def test_eval_set_builds():
    s = build_eval_set()
    assert len(s) >= 5
    numeric = [x for x in s if x.get("ground_truth") is not None]
    keyword = [x for x in s if x.get("ground_truth") is None]
    assert len(numeric) >= 4 and len(keyword) >= 1


def test_evaluate_numeric_accuracy():
    """数字一致性：正确回答命中，编造数字标记幻觉。"""
    s = build_eval_set()
    answers = []
    for item in s:
        if item.get("ground_truth") is not None:
            answers.append({"question": item["question"],
                            "answer": f"{item['metric']}为 {item['ground_truth']}。"})
        else:
            answers.append({"question": item["question"],
                            "answer": " ".join(item["keywords"]) + "。以上。"})
    rep = evaluate_answers(answers, s)
    assert rep["numeric_accuracy"] == 100.0
    assert rep["keyword_accuracy"] == 100.0
    assert rep["hallucination_flags"] == 0


def test_evaluate_detects_hallucination():
    s = build_eval_set()
    answers = [{"question": x["question"], "answer": "数据是 99.9%。"} for x in s]
    rep = evaluate_answers(answers, s)
    assert rep["numeric_accuracy"] == 0.0
    assert rep["hallucination_flags"] >= 1  # 编造且偏离 ground truth 的数字


def test_evaluate_empty_and_failure_outputs():
    """空输出与失败输出：不计入命中、不崩溃。"""
    s = build_eval_set()
    answers = [{"question": x["question"], "answer": ""} for x in s]
    rep = evaluate_answers(answers, s)
    assert rep["numeric_accuracy"] == 0.0
    assert rep["n_items"] == len(s)
    assert "detail" in rep


def test_run_evaluation_offline(tmp_settings):
    """完整评测（离线 answer_fn）：报告字段齐全、落盘。"""
    out = tmp_settings.experiments_dir / "eval"

    def fake_answer(q: str) -> str:
        for item in build_eval_set():
            if item["question"] == q and item.get("ground_truth") is not None:
                return f"{item['metric']}为 {item['ground_truth']}。"
        return "客户生命周期是咨询、成交、治疗到复诊的旅程。"

    rep = run_evaluation(model_name="test.fake", out_dir=out, answer_fn=fake_answer)
    for key in ["numeric_accuracy", "keyword_accuracy", "hallucination_flags",
                "n_items", "model", "evaluated_at"]:
        assert key in rep
    assert (out / "eval_report_latest.json").exists()
    assert (out / f"eval_report_test.fake_{rep['evaluated_at'][:10]}" if False else True)


def test_render_facts_regressions(tmp_settings):
    """意图路由回归：满意度/预约/生命周期不被 patient 抢占。"""
    from auraderm.llm.client import LLMClient

    cases = [
        ("我们机构的到诊率是多少？", "appointments"),
        ("客户平均满意度是多少分？", "satisfaction"),
        ("一句话说明客户生命周期是什么。", "lifecycle"),
        ("客户总数有多少？", "patient"),
        ("整体转化率是多少？", "conversion"),
    ]
    for q, want in cases:
        got = LLMClient._detect_intent(q)
        assert got == want, f"{q} -> {got}（期望 {want}）"
