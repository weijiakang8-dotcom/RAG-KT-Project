"""三线领域评测对比：基座 0.5B / LoRA 微调 0.5B / API 模型。

- 同一份固定评测集（auraderm.llm.evaluation.build_eval_set）；
- 指标：数字一致性、关键词忠实度、幻觉标记、格式正确率、失败率、fallback、延迟（mean/p50/p95）；
- 输出：experiments/finetuned/eval/{base_model.json, lora_model.json, api_model.json,
  comparison.csv, comparison.md, evaluation_manifest.json}。
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

from auraderm.config import get_settings  # noqa: E402
from auraderm.llm.evaluation import build_eval_set, run_evaluation  # noqa: E402


def _make_local_answer(model, tokenizer, device: str):
    import torch  # noqa: PLC0415

    def answer_fn(q: str):
        inputs = tokenizer(q, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=128, do_sample=False)
        return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    return answer_fn


def load_local_model(base_model: str, adapter_dir: Path | None):
    """加载基座（或 LoRA）模型，返回 (answer_fn, meta)。"""
    import torch  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(base_model).to(device)
    tok = AutoTokenizer.from_pretrained(base_model)
    if adapter_dir is not None:
        model = PeftModel.from_pretrained(model, str(adapter_dir)).to(device)
    model.eval()
    return _make_local_answer(model, tok, device), {"device": device, "torch": torch.__version__}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    s = get_settings()
    out_dir = args.out or s.experiments_dir / "finetuned" / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_set = build_eval_set()
    print(f"评测集: {len(eval_set)} 题（数字 {sum(1 for x in eval_set if x.get('ground_truth') is not None)} / "
          f"关键词 {sum(1 for x in eval_set if not x.get('ground_truth'))}）")

    import subprocess  # noqa: PLC0415

    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip() or "unknown"

    reports = {}

    # 1) 基座模型
    print("==> 基座 0.5B")
    fn, meta = load_local_model(args.base_model, None)
    rep = run_evaluation(model_name=f"base.{Path(args.base_model).name}", out_dir=out_dir,
                         answer_fn=fn)
    rep["model_meta"] = meta
    (out_dir / "base_model.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    reports["base_model"] = rep

    # 2) LoRA 微调模型
    if args.adapter and args.adapter.exists():
        print("==> LoRA 微调 0.5B")
        fn, meta = load_local_model(args.base_model, args.adapter)
        rep = run_evaluation(model_name=f"lora.{Path(args.base_model).name}", out_dir=out_dir,
                             answer_fn=fn)
        rep["model_meta"] = meta
        (out_dir / "lora_model.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2),
                                                 encoding="utf-8")
        reports["lora_model"] = rep
    else:
        print("（无 adapter，跳过 LoRA 评测）")
        reports["lora_model"] = {"error": "adapter not found"}

    # 3) API 模型（平台 LLMClient，可降级）
    print("==> API 模型")
    from auraderm.llm.client import make_client  # noqa: PLC0415

    client = make_client()
    api_meta = {"provider": client.provider.name, "enabled": client.enabled, "model": client.model}

    def api_answer(q: str):
        from auraderm.analytics import metrics as M  # noqa: PLC0415

        all_m = {"appointments": M.appointments_summary(), "patient": M.customer_summary(),
                 "procedure": M.treatments_summary(), "satisfaction": M.followups_summary(),
                 "conversion": M.conversion_summary(), "monthly": M.monthly_trends(),
                 "quality": M.quality_trend(), "lifecycle": M.customer_lifecycle()}
        r = client.answer_metric_question(q, all_m)
        return {"answer": r["text"], "fallback": r["source"] == "template"}

    rep = run_evaluation(model_name=f"api.{api_meta['model'] or 'unknown'}", out_dir=out_dir,
                         answer_fn=api_answer)
    rep["model_meta"] = api_meta
    (out_dir / "api_model.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2),
                                            encoding="utf-8")
    reports["api_model"] = rep

    # ---- comparison.csv / md ----
    rows = []
    for name, r in reports.items():
        if "error" in r:
            continue
        rows.append({
            "model": name, "numeric_accuracy": r.get("numeric_accuracy"),
            "keyword_accuracy": r.get("keyword_accuracy"),
            "hallucination_flags": r.get("hallucination_flags"),
            "format_accuracy": r.get("format_accuracy"),
            "failure_rate": r.get("failure_rate"), "fallback_count": r.get("fallback_count"),
            "latency_mean_ms": (r.get("latency_ms") or {}).get("mean"),
            "latency_p95_ms": (r.get("latency_ms") or {}).get("p95"),
        })
    with open(out_dir / "comparison.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    md = ["# 微调前后领域评测对比", "",
          "| 模型 | 数字命中% | 关键词% | 幻觉标记 | 格式% | 失败率% | fallback | 延迟均值ms | P95ms |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        md.append(f"| {r['model']} | {r['numeric_accuracy']} | {r['keyword_accuracy']} | "
                  f"{r['hallucination_flags']} | {r['format_accuracy']} | {r['failure_rate']} | "
                  f"{r['fallback_count']} | {r['latency_mean_ms']} | {r['latency_p95_ms']} |")
    md += ["", "> 说明：LoRA 微调若未超过基座，属有效实验结论，如实保留。"]
    (out_dir / "comparison.md").write_text("\n".join(md), encoding="utf-8")

    manifest = {
        "eval_set_version": "v1", "n_questions": len(eval_set),
        "eval_set_sha256": __import__("hashlib").sha256(
            json.dumps(eval_set, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16],
        "base_model": args.base_model, "adapter_dir": str(args.adapter) if args.adapter else None,
        "code_commit": commit, "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "models": {k: (v.get("model_meta") if isinstance(v, dict) else None) for k, v in reports.items()},
        "note": "固定评测集；未用训练数据充当测试数据；API 模型结果与微调模型结果严格分离。",
    }
    (out_dir / "evaluation_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                                      encoding="utf-8")
    print(json.dumps({k: v for k, v in reports.items() if "error" not in str(v)},
                     ensure_ascii=False, default=str, indent=1)[:600])


if __name__ == "__main__":
    main()
