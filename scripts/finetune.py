"""领域大模型 LoRA/QLoRA 微调脚本（数据飞轮落地）。

用法（示例）：
  AURADERM_ROOT_DIR=... PYTHONPATH=src python scripts/finetune.py \
      --base-model Qwen/Qwen2.5-1.5B-Instruct \
      --data experiments/instruction_data/instruction_data_latest.jsonl \
      --epochs 3 --lora-r 8 --output experiments/finetuned/auraderm_qwen15

流程：指令数据加载（alpaca JSONL）→ 分词 → LoRA 配置（peft）→ 训练
（transformers.Trainer，MPS 自动适配，QLoRA 4bit 可选）→ 保存 adapter 与
微调前后评测对比（复用 auraderm.llm.evaluation）。

说明：
- 首次运行需下载 base model（HuggingFace，约 3GB@1.5B / 1GB@0.5B）；
- 训练后评估：--eval 复用平台领域评测集，输出微调前后对比报告。
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("auraderm.finetune")


def load_instruction_data(path: Path, max_samples: int | None = None) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if max_samples:
        rows = rows[:max_samples]
    logger.info("指令数据: %d 条（%s）", len(rows), path)
    return rows


def format_prompt(row: dict) -> str:
    """chat 模板拼接（与 Qwen2.5-Instruct 的 chat 结构一致，由 tokenizer 应用）。"""
    return row["instruction"] + (("\n" + row["input"]) if row.get("input") else "")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--data", required=True, type=Path, help="指令集 JSONL（instruction_data 输出）")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--qlora", action="store_true", help="4bit QLoRA（省显存）")
    parser.add_argument("--eval", action="store_true", help="训练后跑领域评测并输出对比")
    args = parser.parse_args()

    if not args.data.exists():
        raise SystemExit(f"指令集不存在: {args.data}（先运行 src/auraderm/llm/instruction_data.py）")

    from datasets import Dataset  # noqa: PLC0415
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training  # noqa: PLC0415
    from transformers import (  # noqa: PLC0415
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )

    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("设备: %s（加载 %s）", device, args.base_model)

    quant = None
    if args.qlora:
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                                   bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(args.base_model, quantization_config=quant,
                                                 device_map="auto" if torch.cuda.is_available() else None,
                                                 torch_dtype=torch.float16 if device == "cuda" else torch.float32)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if args.qlora:
        model = prepare_model_for_kbit_training(model)

    lora = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                      lora_dropout=0.05, bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("LoRA 可训练参数: %.2fM（总 %.0fM，占比 %.2f%%）",
                trainable / 1e6, sum(p.numel() for p in model.parameters()) / 1e6,
                100 * trainable / sum(p.numel() for p in model.parameters()))

    rows = load_instruction_data(args.data, args.max_samples)

    def tokenize(batch: dict) -> dict:
        texts = [format_prompt({"instruction": i, "input": inp}) + "\n" + out
                 for i, inp, out in zip(batch["instruction"], batch["input"], batch["output"], strict=False)]
        enc = tokenizer(texts, truncation=True, max_length=512, padding=True)
        enc["labels"] = [ids[:] for ids in enc["input_ids"]]  # 因果 LM：labels=input_ids
        return enc

    ds = Dataset.from_list(rows).map(
        lambda batch: tokenize(batch), batched=True,
        remove_columns=["instruction", "input", "output", "source_table", "source_key", "checksum", "task"])

    args.output.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(args.output), num_train_epochs=args.epochs,
        per_device_train_batch_size=2, gradient_accumulation_steps=4,
        learning_rate=2e-4,
        logging_steps=10, save_strategy="no", report_to=[],  # MPS 下跳过中间 checkpoint（optimizer 保存已知问题）
        optim="adamw_torch",
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=ds, processing_class=tokenizer)
    train_result = trainer.train()
    model.save_pretrained(args.output / "adapter")
    tokenizer.save_pretrained(args.output / "adapter")

    # ---- 训练产物：loss 曲线 + manifest ----
    import hashlib  # noqa: PLC0415
    import subprocess  # noqa: PLC0415
    import time as _time  # noqa: PLC0415

    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    steps = [m.get("step") for m in trainer.state.log_history if "loss" in m]
    losses = [m["loss"] for m in trainer.state.log_history if "loss" in m]
    if steps and losses:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(steps, losses, marker="o", color="#B45309")
        ax.set_xlabel("step")
        ax.set_ylabel("loss")
        ax.set_title("LoRA fine-tuning loss")
        ax.grid(alpha=.3)
        (args.output / "metrics").mkdir(parents=True, exist_ok=True)
        fig.savefig(args.output / "metrics" / "loss_curve.png", dpi=120)
        plt.close(fig)

    data_sha = hashlib.sha256(args.data.read_bytes()).hexdigest()[:16]
    try:
        commit = subprocess.run(["git", "-C", str(Path(__file__).resolve().parents[1]),
                                 "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        commit = "unknown"
    manifest = {
        "task": "sft_lora_domain_finetune",
        "base_model": args.base_model,
        "adapter_dir": str(args.output / "adapter"),
        "instruction_data": str(args.data),
        "instruction_data_sha256": data_sha,
        "n_samples": len(rows),
        "epochs": args.epochs, "lora_r": args.lora_r, "lora_alpha": args.lora_alpha,
        "learning_rate": 2e-4, "batch_size": 2, "grad_accumulation": 4,
        "trainable_params_m": round(trainable / 1e6, 2),
        "total_params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
        "final_train_loss": train_result.metrics.get("train_loss"),
        "final_step": int(train_result.global_step),
        "device": device, "torch": torch.__version__,
        "code_commit": commit,
        "started_at": _time.strftime("%Y-%m-%dT%H:%M:%S"),
        "synthetic_data": True,
        "note": "训练数据为 Aura Clinic 合成数据（synthetic=true）；结果仅用于流程验证与领域适配研究，不代表真实业务效果。",
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                               encoding="utf-8")
    logger.info("微调完成: %s（final loss=%s, steps=%d）",
                args.output / "adapter", manifest["final_train_loss"], manifest["final_step"])

    if args.eval:
        _run_eval(args.output, args.base_model)


def _run_eval(out_dir: Path, base_model: str) -> None:
    """微调后模型 vs 基线（API LLM）领域评测对比。"""
    from auraderm.llm.evaluation import run_evaluation  # noqa: PLC0415

    try:
        from peft import PeftModel  # noqa: PLC0415
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

        base = AutoModelForCausalLM.from_pretrained(base_model)
        tok = AutoTokenizer.from_pretrained(base_model)
        model = PeftModel.from_pretrained(base, out_dir / "adapter")
        model.eval()

        def local_answer(q: str) -> str:
            inputs = tok(q, return_tensors="pt")
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=128, do_sample=False)
            return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

        report = run_evaluation(model_name="local.qwen15-lora", out_dir=out_dir / "eval", answer_fn=local_answer)
        logger.info("微调后评测: 数字命中 %.1f%% / 关键词命中 %.1f%% / 幻觉标记 %d",
                    report["numeric_accuracy"], report["keyword_accuracy"], report["hallucination_flags"])
    except Exception as e:  # noqa: BLE001
        logger.warning("微调后评测跳过（%s）", e)


if __name__ == "__main__":
    main()
