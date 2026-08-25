"""评估套件：完整指标、bootstrap 置信区间、校准、阈值业务分析、图表。

协议要点（与 docs/EXPERIMENTS.md 一致）：
- test 集每 seed 只评估一次；
- 指标含 ROC-AUC / PR-AUC / F1 / Precision / Recall / Accuracy / Brier / ECE；
- 置信区间用 bootstrap（默认 1000 次，固定种子）；
- 阈值分析给出最大 F1 与高召回操作点；
- 混淆矩阵与逐类指标用于错误分析。
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

logger = logging.getLogger(__name__)

from auraderm.utils import setup_cjk_font  # noqa: E402

setup_cjk_font()
import matplotlib.pyplot as plt  # noqa: E402


def ece_score(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """期望校准误差（10 桶）。"""
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (probs > bins[i]) & (probs <= bins[i + 1])
        if not m.any():
            continue
        conf = probs[m].mean()
        acc = labels[m].mean()
        ece += (m.sum() / len(probs)) * abs(conf - acc)
    return float(ece)


def evaluate_binary(probs: np.ndarray, labels: np.ndarray, pos_label: int = 1) -> dict:
    """二分类全套指标（确定性）。"""
    probs = np.asarray(probs, dtype=float)
    labels = np.asarray(labels, dtype=int)
    preds = (probs >= 0.5).astype(int)
    if len(np.unique(labels)) < 2:
        return {"error": "标签只有单一类别，无法计算部分指标", "accuracy": float(accuracy_score(labels, preds))}
    return {
        "n": int(len(labels)),
        "positive_rate": round(float(labels.mean()), 4),
        "auc": round(float(roc_auc_score(labels, probs)), 4),
        "pr_auc": round(float(average_precision_score(labels, probs)), 4),
        "f1": round(float(f1_score(labels, preds)), 4),
        "precision": round(float(precision_score(labels, preds)), 4),
        "recall": round(float(recall_score(labels, preds)), 4),
        "accuracy": round(float(accuracy_score(labels, preds)), 4),
        "brier": round(float(brier_score_loss(labels, probs)), 4),
        "ece": round(ece_score(probs, labels), 4),
        "confusion_matrix": confusion_matrix(labels, preds).tolist(),
    }


def bootstrap_ci(probs: np.ndarray, labels: np.ndarray, metric_fn: Callable[[np.ndarray, np.ndarray], float],
                 n_boot: int = 1000, seed: int = 42, alpha: float = 0.05) -> dict:
    """bootstrap 百分位置信区间。

    metric_fn 遵循 sklearn 约定：(y_true, y_score) -> float。
    单类别重采样等失败样本跳过；全部失败返回 None。
    """
    rng = np.random.default_rng(seed)
    n = len(probs)
    vals = []
    first_err: str | None = None
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            v = metric_fn(np.asarray(labels)[idx], np.asarray(probs)[idx])
            if v is not None and not (isinstance(v, float) and np.isnan(v)):
                vals.append(float(v))
        except Exception as e:  # noqa: BLE001
            first_err = first_err or str(e)[:200]
            continue
    if not vals:
        return {"estimate": None, "ci_low": None, "ci_high": None, "n_boot": 0,
                "error": first_err or "所有 bootstrap 样本均失败"}
    vals = np.array(vals)
    lo, hi = np.percentile(vals, 100 * alpha / 2), np.percentile(vals, 100 * (1 - alpha / 2))
    return {"estimate": round(float(np.mean(vals)), 4), "ci_low": round(float(lo), 4),
            "ci_high": round(float(hi), 4), "n_boot": len(vals)}


def full_evaluation(probs: np.ndarray, labels: np.ndarray, out_dir: Path | None = None,
                    seed: int = 42, n_boot: int = 1000, label_names: tuple[str, str] = ("良性", "恶性"),
                    prefix: str = "") -> dict:
    """完整评估：指标 + CI + 阈值分析 + 图表。返回 JSON 可序列化结果。"""
    if out_dir is not None:
        out_dir = Path(out_dir)
    m = evaluate_binary(probs, labels)
    if "error" in m:
        return m
    auc_ci = bootstrap_ci(probs, labels, roc_auc_score, n_boot=n_boot, seed=seed)
    pr_ci = bootstrap_ci(probs, labels, average_precision_score, n_boot=n_boot, seed=seed)

    # 阈值操作点
    prec, rec, thr = precision_recall_curve(labels, probs)
    f1s = 2 * prec * rec / (prec + rec + 1e-9)
    best_i = int(np.argmax(f1s))
    thr_maxf1 = float(thr[best_i]) if best_i < len(thr) else 0.5
    recall_targets = {0.95: None, 0.90: None, 0.99: None}
    for tgt in recall_targets:
        ok = np.where(rec >= tgt)[0]
        if len(ok):
            recall_targets[tgt] = float(thr[min(ok)]) if min(ok) < len(thr) else None
    threshold_analysis = {
        "max_f1_threshold": round(thr_maxf1, 4),
        "max_f1": round(float(f1s[best_i]), 4),
        "precision_at_max_f1": round(float(prec[best_i]), 4),
        "recall_at_max_f1": round(float(rec[best_i]), 4),
        "recall95_threshold": recall_targets[0.95],
        "recall90_threshold": recall_targets[0.90],
        "recall99_threshold": recall_targets[0.99],
    }

    result = {
        **m,
        "auc_ci": auc_ci,
        "pr_auc_ci": pr_ci,
        "threshold_analysis": threshold_analysis,
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        plot_roc_pr(probs, labels, out_dir / f"{prefix}roc_pr.png")
        plot_calibration(probs, labels, out_dir / f"{prefix}calibration.png")
        plot_confusion(confusion_matrix(labels, (probs >= 0.5).astype(int)), label_names,
                       out_dir / f"{prefix}confusion.png")
        plot_threshold_curve(probs, labels, out_dir / f"{prefix}thresholds.png")
    return result


# ---------------------------------------------------------------------------
# 图表
# ---------------------------------------------------------------------------

def plot_roc_pr(probs: np.ndarray, labels: np.ndarray, path: Path) -> None:
    fpr, tpr, _ = roc_curve(labels, probs)
    prec, rec, _ = precision_recall_curve(labels, probs)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.8))
    ax1.plot(fpr, tpr, linewidth=2)
    ax1.plot([0, 1], [0, 1], "--", color="gray")
    ax1.set_title(f"ROC (AUC={roc_auc_score(labels, probs):.3f})")
    ax1.set_xlabel("FPR")
    ax1.set_ylabel("TPR")
    ax2.plot(rec, prec, linewidth=2)
    ax2.set_title(f"PR (AP={average_precision_score(labels, probs):.3f})")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def plot_calibration(probs: np.ndarray, labels: np.ndarray, path: Path, n_bins: int = 10) -> None:
    bins = np.linspace(0, 1, n_bins + 1)
    conf, acc = [], []
    for i in range(n_bins):
        m = (probs > bins[i]) & (probs <= bins[i + 1])
        if m.any():
            conf.append(probs[m].mean())
            acc.append(labels[m].mean())
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="完美校准")
    ax.plot(conf, acc, marker="o", label=f"模型（ECE={ece_score(probs, labels):.3f}）")
    ax.set_xlabel("预测概率")
    ax.set_ylabel("实际频率")
    ax.set_title("可靠性图")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def plot_confusion(cm: np.ndarray, label_names: tuple[str, str], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=label_names, yticklabels=label_names, ax=ax)
    ax.set_xlabel("预测")
    ax.set_ylabel("真实")
    ax.set_title("混淆矩阵（阈值 0.5）")
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def plot_threshold_curve(probs: np.ndarray, labels: np.ndarray, path: Path) -> None:
    thr = np.linspace(0, 1, 101)
    prec = [precision_score(labels, (probs >= t).astype(int), zero_division=0) for t in thr]
    rec = [recall_score(labels, (probs >= t).astype(int), zero_division=0) for t in thr]
    f1s = [2 * p * r / (p + r + 1e-9) for p, r in zip(prec, rec, strict=False)]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(thr, prec, label="Precision")
    ax.plot(thr, rec, label="Recall")
    ax.plot(thr, f1s, label="F1")
    ax.set_xlabel("阈值")
    ax.set_ylabel("指标值")
    ax.set_title("阈值-业务操作点分析")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 外部验证（Fitzpatrick17k atlas，含肤色分层）
# ---------------------------------------------------------------------------

def external_evaluation(model, transform_fn, metadata, images_dir: Path,
                        out_dir: Path, seed: int = 42, max_images: int | None = None) -> dict:
    """在 Fitzpatrick17k atlas 子集上评估模型（跨域泛化 + 肤色分层）。

    transform_fn: PIL.Image -> torch.Tensor（与训练一致）。
    """
    import torch  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = model.to(device).eval()
    probs, labels, skin_tones, md5s = [], [], [], []
    rows = metadata.to_dict("records")
    if max_images:
        import random  # noqa: PLC0415

        rng = random.Random(seed)
        rows = rng.sample(rows, min(max_images, len(rows)))
    for r in rows:
        img_path = images_dir / f"{r['md5hash']}.jpg"
        if not img_path.exists() or r["three_partition_label"] not in ("malignant", "benign", "non-neoplastic"):
            continue
        try:
            img = Image.open(img_path).convert("RGB").resize((224, 224), Image.BILINEAR)
            x = transform_fn(img)
            if x.ndim == 3:
                x = x.unsqueeze(0)
            x = x.to(device)
            with torch.no_grad():
                p = torch.softmax(model(x), dim=1)[0, 1].item()
        except Exception as e:  # noqa: BLE001
            logger.debug("外部验证跳过 %s: %s", r["md5hash"], e)
            continue
        probs.append(p)
        labels.append(1 if r["three_partition_label"] == "malignant" else 0)
        tone = r.get("fitzpatrick_scale")
        try:
            skin_tones.append(int(tone) if tone is not None and tone == tone else -1)  # NaN 自比较为 False
        except (TypeError, ValueError):
            skin_tones.append(-1)
        md5s.append(r["md5hash"])
    probs = np.array(probs)
    labels = np.array(labels)
    out: dict = {
        "n": int(len(probs)),
        "malignant_rate": round(float(labels.mean()), 4) if len(labels) else None,
        "overall": evaluate_binary(probs, labels) if len(probs) else {},
        "auc_ci": bootstrap_ci(probs, labels, roc_auc_score, seed=seed) if len(probs) else {},
        "by_skin_tone": {},
    }
    tone_names = {1: "I", 2: "II", 3: "III", 4: "IV", 5: "V", 6: "VI", -1: "unknown"}
    for tone in sorted(set(skin_tones)):
        m = np.array([t == tone for t in skin_tones])
        if m.sum() < 10:
            continue
        sub = evaluate_binary(probs[m], labels[m])
        out["by_skin_tone"][tone_names.get(tone, str(tone))] = {"n": int(m.sum()), **sub}
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        if len(probs):
            plot_roc_pr(probs, labels, out_dir / "external_roc_pr.png")
        pd_out = out_dir / "external_predictions.csv"
        import csv  # noqa: PLC0415

        with open(pd_out, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["md5hash", "probability", "label", "fitzpatrick_scale"])
            for md5, p, label, tone in zip(md5s, probs, labels, skin_tones, strict=False):
                w.writerow([md5, round(float(p), 4), int(label), tone])
    return out
