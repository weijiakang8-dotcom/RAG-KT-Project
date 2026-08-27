"""SFT 指令数据构造管线（数据飞轮 · 大模型微调前置步骤）。

数据源：治理后的 canonical 事实层（customers/consultations/treatments/follow_ups
等 parquet，synthetic 演示数据）→ 按任务模板生成指令-响应对。

设计原则：
- 答案全部来自确定性字段/确定性计算（不依赖 LLM 生成答案，杜绝"答案污染"）；
- 每条样本记录数据来源（表/行主键）与校验规则，可追溯、可去重；
- 输出 JSONL（alpaca 格式：instruction / input / output）+ 质量过滤统计。

任务模板（当前 6 类）：
  1. 指标问答：给定指标名与上下文 → 数值化回答（答案来自 DuckDB 查询结果）
  2. 记录解读：给定一条业务记录字段 → 结构化中文解读
  3. 业务分类：给定咨询记录 → 输出类型/部位/需求标签
  4. 质量解释：给定质量规则与违规摘要 → 原因 + 处理建议（模板化）
  5. 话术生成：给定客户画像 → 合规跟进话术（模板约束：不承诺效果/不涉诊疗）
  6. 术语解释：给定字段/指标 → 业务化解释
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path

import polars as pl

from auraderm.config import get_settings

logger = logging.getLogger(__name__)

TASKS = ["metric_qa", "record_readout", "biz_classify", "quality_explain", "followup_copy", "term_explain"]

# 指标问答的确定性事实源（与 LLM 指标问答共用 metrics 模块）
METRIC_DEFS = {
    "appointment_arrival_rate": ("到诊率", "预约后实际到店的比例（%）"),
    "no_show_rate": ("爽约率", "预约后未到店且未取消的比例（%）"),
    "conversion_rate": ("成交转化率", "咨询后成交的比例（%）"),
    "revisit_rate": ("复诊率", "随访中表示复诊的比例（%）"),
    "avg_satisfaction": ("平均满意度", "回访客户满意度均值（1-5 分）"),
}

TERM_EXPLAIN = {
    "到诊率": "到诊率 = 已到诊预约数 ÷ 总预约数。它反映预约质量与提醒机制：偏低说明客户可能被过度预约或提醒不足。",
    "爽约率": "爽约率 = 爽约预约数 ÷ 总预约数。爽约高的渠道或时段应加强提醒与确认。",
    "成交转化率": "成交转化率 = 已转化咨询数 ÷ 总咨询数。结合来源渠道可评估投放与跟进效果。",
    "复诊率": "复诊率 = 已复诊随访数 ÷ 总随访数。反映客户留存与服务效果。",
    "客户生命周期": "客户生命周期指客户从首次接触（咨询）到成交、治疗、复诊的完整旅程，各环节流失率可用于定位经营短板。",
}


def _fmt(v, suffix=""):
    return f"{v}{suffix}" if v not in (None, "", "None") else "暂无数据"


def build_metric_qa(con, rows_out: list[dict], n: int = 60) -> int:
    """指标问答：确定性指标值 + 业务化提问模板。"""
    from auraderm.analytics.metrics import (
        appointments_summary,
        conversion_summary,
        followups_summary,
    )

    facts = {
        "appointments": appointments_summary(), "conversion": conversion_summary(),
        "followups": followups_summary(),
    }
    templates = [
        ("我们机构的{name}是多少？", "name"),
        ("帮我查一下{name}，并说明它的业务含义。", "name+explain"),
    ]
    made = 0
    for key, (name, explain) in METRIC_DEFS.items():
        src = "appointments" if key in ("appointment_arrival_rate", "no_show_rate") else \
              "conversion" if key == "conversion_rate" else "followups"
        value = facts.get(src, {}).get({"appointment_arrival_rate": "arrival_rate",
                                        "no_show_rate": "no_show_rate",
                                        "conversion_rate": "overall_conversion",
                                        "revisit_rate": "revisit_rate",
                                        "avg_satisfaction": "avg_satisfaction"}[key])
        if value in (None, "暂无数据"):
            continue
        for q_tpl, mode in templates[:1 if made % 2 else 2]:
            question = q_tpl.format(name=name)
            answer = f"根据平台计算，{name}为 {_fmt(value, '%' if 'rate' in key else '')}。" + \
                     (f"其含义是：{explain}" if mode == "name+explain" else "")
            rows_out.append({
                "task": "metric_qa", "instruction": question, "input": "",
                "output": answer, "source_table": "metrics", "source_key": key,
                "checksum": hashlib.md5(f"{question}{answer}".encode()).hexdigest()[:12],
            })
            made += 1
    return made


def build_record_readout(governed: Path, rows_out: list[dict], n: int = 40) -> int:
    """记录解读：从事实层抽样客户+咨询+随访组合。"""
    made = 0
    c = pl.read_parquet(governed / "customers.parquet")
    k = pl.read_parquet(governed / "consultations.parquet")
    f = pl.read_parquet(governed / "follow_ups.parquet")
    sample = c.sample(n=n, seed=42)
    for row in sample.iter_rows(named=True):
        cid = row.get("customer_id")
        cons = k.filter(pl.col("customer_id") == cid).head(1)
        fu = f.filter(pl.col("customer_id") == cid).head(1)
        fields = []
        for col, label in [("age_group", "年龄段"), ("gender", "性别"), ("source_channel", "来源渠道")]:
            if row.get(col):
                fields.append(f"{label}={row[col]}")
        if not cons.is_empty():
            cr = cons.row(0, named=True)
            fields.append(f"咨询类型={cr.get('consult_type')}")
            fields.append(f"关注部位={cr.get('focus_area')}")
        if not fu.is_empty():
            fr = fu.row(0, named=True)
            fields.append(f"满意度={fr.get('satisfaction')}")
            fields.append(f"复诊={fr.get('revisit')}")
        if len(fields) < 3:
            continue
        instruction = "请用一句通顺中文解读以下客户档案记录（匿名化）：" + "；".join(fields) + "。"
        answer = (f"该客户为{_fmt(row.get('age_group'))}、{_fmt(row.get('gender'))}"
                  f"群体，主要来自{_fmt(row.get('source_channel'))}渠道；" +
                  ("咨询关注" + str(cons.row(0, named=True).get('focus_area')) + "方向。" if not cons.is_empty() else "") +
                  ("回访满意度" + str(fu.row(0, named=True).get('satisfaction')) + "分。" if not fu.is_empty() else ""))
        rows_out.append({"task": "record_readout", "instruction": instruction, "input": "",
                         "output": answer, "source_table": "customers", "source_key": cid,
                         "checksum": hashlib.md5((instruction + answer).encode()).hexdigest()[:12]})
        made += 1
    return made


def build_followup_copy(governed: Path, rows_out: list[dict], n: int = 40) -> int:
    """话术生成：合规约束的跟进话术模板（不承诺效果、不涉诊疗）。"""
    c = pl.read_parquet(governed / "customers.parquet")
    k = pl.read_parquet(governed / "consultations.parquet")
    made = 0
    sample = c.sample(n=n, seed=7)
    for row in sample.iter_rows(named=True):
        cid = row.get("customer_id")
        cons = k.filter(pl.col("customer_id") == cid).head(1)
        focus = cons.row(0, named=True).get("focus_area") if not cons.is_empty() else "综合"
        instruction = (f"客户{_fmt(row.get('age_group'))}、渠道{_fmt(row.get('source_channel'))}，"
                       f"关注{focus}。请生成一条合规的客户跟进话术（不承诺效果、不提供医疗建议）。")
        answer = (f"您好，感谢您之前对{focus}项目的关注。我们想了解一下您目前的恢复情况与体验，"
                  f"如需预约复诊或咨询更多方案，随时联系我们（本消息不构成任何医疗建议）。")
        rows_out.append({"task": "followup_copy", "instruction": instruction, "input": "",
                         "output": answer, "source_table": "customers", "source_key": cid,
                         "checksum": hashlib.md5((instruction + answer).encode()).hexdigest()[:12]})
        made += 1
    return made


def build_quality_explain(rows_out: list[dict], n: int = 30) -> int:
    """质量解释：规则模板化的原因+建议（确定性）。"""
    cases = [
        ("客户编号重复", "检测到客户主键 customer_id 存在重复行", "合并重复档案并保留最新版本，防止统计与关联错乱"),
        ("电话信息缺失", "电话字段缺失率超过阈值", "补齐或标记为失联，避免跟进失效"),
        ("年龄超出合理范围", "年龄字段出现 0-120 范围外的取值", "校验录入口径并修正异常值"),
        ("到诊早于预约时间", "arrival_time 早于 scheduled_time", "统一时间逻辑，修正录入错误"),
        ("同意状态不规范", "consent_status 出现非标准取值", "标准化为 granted/withdrawn/pending"),
        ("存在敏感信息", "检出电话号码等 PII 字段", "按掩码规则脱敏后再进入事实层"),
    ]
    made = 0
    for name, desc, sug in cases[:n]:
        instruction = f"数据体检发现：{desc}。请解释可能的影响并给出处理建议。"
        answer = f"{name}：{desc}。影响：{sug.split('，')[0]}可能导致数据质量下降与下游分析失真。" \
                 f"建议：{sug}。"
        rows_out.append({"task": "quality_explain", "instruction": instruction, "input": "",
                         "output": answer, "source_table": "quality_rules", "source_key": name,
                         "checksum": hashlib.md5((instruction + answer).encode()).hexdigest()[:12]})
        made += 1
    return made


def build_term_explain(rows_out: list[dict]) -> int:
    """术语解释：确定性解释映射。"""
    made = 0
    for term, explain in TERM_EXPLAIN.items():
        rows_out.append({"task": "term_explain", "instruction": f"请解释经营指标/术语：{term}", "input": "",
                         "output": explain, "source_table": "terms", "source_key": term,
                         "checksum": hashlib.md5((term + explain).encode()).hexdigest()[:12]})
        made += 1
    return made


def build_instruction_dataset(out_dir: Path | None = None, seed: int = 42) -> dict:
    """构造指令数据集（alpaca JSONL）+ 质量统计。返回统计信息。"""
    s = get_settings()
    governed = s.synthetic_dir / "governed"
    if not (governed / "customers.parquet").exists():
        raise FileNotFoundError("缺少治理后事实层（先运行 auraderm govern）")
    rows: list[dict] = []
    counts: dict[str, int] = {}
    counts["metric_qa"] = build_metric_qa(None, rows)
    counts["record_readout"] = build_record_readout(governed, rows)
    counts["followup_copy"] = build_followup_copy(governed, rows)
    counts["quality_explain"] = build_quality_explain(rows)
    counts["term_explain"] = build_term_explain(rows)

    # 质量过滤：去重（checksum）、空答案、超长截断
    seen: set[str] = set()
    kept = []
    dropped_dup = 0
    for r in rows:
        if r["checksum"] in seen:
            dropped_dup += 1
            continue
        seen.add(r["checksum"])
        if not r["instruction"] or not r["output"]:
            continue
        if len(r["output"]) > 512:
            r["output"] = r["output"][:512]
        kept.append(r)

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"instruction_data_{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
        with open(path, "w", encoding="utf-8") as fh:
            for r in kept:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        latest = out_dir / "instruction_data_latest.jsonl"
        latest.write_text(open(path, encoding="utf-8").read(), encoding="utf-8")
    else:
        path = None

    stats = {"total_generated": len(rows), "kept": len(kept), "dropped_duplicates": dropped_dup,
             "by_task": counts, "path": str(path) if path else None, "synthetic": True}
    logger.info("指令集构造完成：%d 条（去重 %d）", len(kept), dropped_dup)
    return stats


if __name__ == "__main__":

    from auraderm.config import get_settings as _gs

    out = _gs().experiments_dir / "instruction_data"
    print(json.dumps(build_instruction_dataset(out), ensure_ascii=False, indent=2))
