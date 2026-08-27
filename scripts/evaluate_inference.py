"""推理性能评测：基座 vs LoRA（延迟/内存/模型大小）+ 量化评估结论。

- 同一 prompt、同设备（MPS）、各 10 次推理，统计 mean/p50/p95；
- 内存：psutil 峰值 RSS 增量；
- 模型大小：权重文件体积（基座 vs adapter）；
- 量化：如实评估 MPS 环境可行性（bitsandbytes 4bit 不支持；llama.cpp/GGUF 需额外工具链），
  给出结论与方案，不伪造"已完成量化"。
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

import psutil


def _measure(model, tokenizer, prompts: list[str], device: str, n: int = 10) -> dict:
    import torch  # noqa: PLC0415

    lat = []
    proc = psutil.Process()
    base_mem = proc.memory_info().rss / 1024 / 1024
    peak = base_mem
    failures = 0
    for _ in range(n):
        for q in prompts:
            t0 = time.time()
            try:
                inputs = tokenizer(q, return_tensors="pt").to(device)
                with torch.no_grad():
                    model.generate(**inputs, max_new_tokens=64, do_sample=False)
                lat.append((time.time() - t0) * 1000)
            except Exception:  # noqa: BLE001
                failures += 1
            peak = max(peak, proc.memory_info().rss / 1024 / 1024)
    return {"n": len(lat), "failures": failures,
            "latency_mean_ms": round(statistics.mean(lat), 1) if lat else None,
            "latency_p50_ms": round(statistics.median(lat), 1) if lat else None,
            "latency_p95_ms": round(sorted(lat)[int(len(lat) * .95)], 1) if lat else None,
            "memory_increase_mb": round(peak - base_mem, 1),
            "device": device}


def model_size_mb(path: Path) -> float:
    total = 0
    for p in path.rglob("*.safetensors"):
        total += p.stat().st_size
    return round(total / 1024 / 1024, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--n", type=int, default=10)
    args = parser.parse_args()

    import torch  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    s = __import__("auraderm.config", fromlist=["get_settings"]).get_settings()
    out_dir = args.out or s.experiments_dir / "llm_inference"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    prompts = ["我们机构的到诊率是多少？", "请解释客户生命周期。",
               "客户编号重复有什么影响？"]

    rows = []
    # 1) 基座
    tok = AutoTokenizer.from_pretrained(args.base_model)
    base = AutoModelForCausalLM.from_pretrained(args.base_model).to(device)
    base.eval()
    m = _measure(base, tok, prompts, device, args.n)
    m["model"] = "base_model"
    rows.append(m)
    del base
    import gc  # noqa: PLC0415

    gc.collect()

    # 2) LoRA
    if args.adapter and args.adapter.exists():
        from peft import PeftModel  # noqa: PLC0415

        base2 = AutoModelForCausalLM.from_pretrained(args.base_model).to(device)
        lora = PeftModel.from_pretrained(base2, str(args.adapter)).to(device)
        lora.eval()
        m = _measure(lora, tok, prompts, device, args.n)
        m["model"] = "lora_model"
        rows.append(m)
        del lora, base2
        gc.collect()

    # 模型大小（权重文件）
    hf_cache = Path.home() / "auraderm-runtime" / "hf_cache" / "Qwen2.5-0.5B-Instruct"
    base_size = model_size_mb(hf_cache) if hf_cache.exists() else None
    adapter_size = model_size_mb(args.adapter) if args.adapter and args.adapter.exists() else None
    for r in rows:
        r["model_size_mb"] = base_size if r["model"] == "base_model" else adapter_size

    # CSV 输出
    with open(out_dir / "latency.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["model", "n", "latency_mean_ms", "latency_p50_ms",
                                           "latency_p95_ms", "failures", "device"])
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in w.fieldnames})
    with open(out_dir / "memory.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["model", "memory_increase_mb", "device"])
        w.writeheader()
        for r in rows:
            w.writerow({"model": r["model"], "memory_increase_mb": r["memory_increase_mb"],
                        "device": r["device"]})
    with open(out_dir / "model_size.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["model", "model_size_mb"])
        w.writeheader()
        w.writerow({"model": "base_model", "model_size_mb": base_size})
        w.writerow({"model": "lora_adapter", "model_size_mb": adapter_size})

    quant_note = (
        "MPS 环境量化评估：bitsandbytes 4bit（QLoRA 依赖）不支持 Apple Silicon；"
        "GGUF/llama.cpp 需额外工具链（未安装）。结论：当前环境未执行 INT8/GGUF 量化，"
        "量化路线（llama.cpp 或 MLX 量化）列为后续工作，不声称已完成。"
        f"设备：{device}（torch {torch.__version__}）。"
    )
    md = ["# 推理性能评测（基座 vs LoRA）", "",
          "| 模型 | 延迟均值ms | P50 | P95 | 失败数 | 内存增量MB | 模型大小MB |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        md.append(f"| {r['model']} | {r['latency_mean_ms']} | {r['latency_p50_ms']} | "
                  f"{r['latency_p95_ms']} | {r['failures']} | {r['memory_increase_mb']} | "
                  f"{r['model_size_mb']} |")
    md += ["", "## 量化评估结论", "", quant_note]
    (out_dir / "report.md").write_text("\n".join(md), encoding="utf-8")
    (out_dir / "quant_note.json").write_text(json.dumps({"note": quant_note}, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    print("\n".join(md))
    print("\nCSV 已输出:", out_dir)


if __name__ == "__main__":
    main()
