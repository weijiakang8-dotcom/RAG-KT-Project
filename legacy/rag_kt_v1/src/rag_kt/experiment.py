"""Trustworthy experiment runner.

Implements the reproducibility protocol from ``docs/REPRODUCIBILITY.md``:

* user-level train/val/test splits (a user's sequence never crosses a split);
* a fixed global seed per run, recorded in the results file;
* model selection on the validation set only;
* exactly one final evaluation on the test set per seed;
* JSON per run + CSV aggregation under ``experiments/results``, committed to git.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn import metrics
from torch.nn.functional import binary_cross_entropy, one_hot
from torch.optim import SGD, Adam
from torch.utils.data import DataLoader

from rag_kt.data_loaders.assist2009 import (
    SequenceDataset,
    UserSequences,
    load_user_sequences,
    split_sequences_by_user,
)
from rag_kt.models.dkt import DKT
from rag_kt.models.rag_dkt import RAG_DKT
from rag_kt.models.utils import collate_fn, match_seq_len

DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parent / "resources" / "configs" / "assist2009.json"
)
DEFAULT_SEEDS = [42, 2024, 7]
PREFIX_BUCKETS = [
    ("p0", 0, 0),
    ("p1_5", 1, 5),
    ("p6_10", 6, 10),
    ("p11_20", 11, 20),
    ("p21_50", 21, 50),
    ("p51_plus", 51, None),
]


@dataclass
class RunConfig:
    """Everything needed to run one seed of one experiment."""

    dataset_name: str = "ASSIST2009"
    model_name: str = "dkt"
    data_ratio: float = 1.0
    seed: int = 42
    quick: bool = False
    max_users: int | None = None
    epochs: int | None = None
    batch_size: int | None = None
    seq_len: int | None = None
    learning_rate: float | None = None
    optimizer: str | None = None
    device: str = "auto"
    results_root: str = "experiments/results"
    checkpoint_root: str = "experiments/checkpoints"
    config_path: str | Path | None = None


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    path = Path(
        config_path or os.environ.get("RAG_KT_CONFIG") or DEFAULT_CONFIG_PATH
    )
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def compute_config_hash(config: dict[str, Any]) -> str:
    raw = json.dumps(config, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def set_global_seed(seed: int) -> None:
    """Pin Python, NumPy and PyTorch RNGs (plus cuDNN when on CUDA)."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(preferred: str = "auto") -> str:
    """Pick cuda -> mps -> cpu, honoring an explicit request when possible."""

    available = {
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
        "cpu": True,
    }
    if preferred != "auto":
        if available.get(preferred, False):
            return preferred
        print(f"[WARN] requested device '{preferred}' unavailable; falling back to auto")
    for name in ("cuda", "mps", "cpu"):
        if available[name]:
            return name
    return "cpu"


def build_model(model_name: str, num_q: int, config: dict[str, Any]) -> torch.nn.Module:
    if model_name == "dkt":
        return DKT(num_q, **config["dkt"])
    if model_name == "rag_dkt":
        return RAG_DKT(num_q, **config["rag_dkt"])
    raise ValueError(f"Unknown model_name: {model_name}")


def _masked_predictions(
    model: torch.nn.Module,
    batch: tuple[torch.Tensor, ...],
    num_q: int,
    knowledge_matrix: torch.Tensor | None,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Move a batch to ``device`` and return masked (prediction, target) pairs."""

    q, r, qshft, rshft, m = (t.to(device) for t in batch)
    if knowledge_matrix is not None:
        retrieved = knowledge_matrix[q.long()]
        y = model(q.long(), r.long(), retrieved)
    else:
        y = model(q.long(), r.long())
    y = (y * one_hot(qshft.long(), num_q)).sum(-1)
    y = torch.masked_select(y, m)
    t = torch.masked_select(rshft, m)
    return y, t


def train_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    num_q: int,
    knowledge_matrix: torch.Tensor | None,
    device: torch.device,
) -> float:
    model.train()
    total_loss, total_n = 0.0, 0
    for batch in loader:
        y, t = _masked_predictions(model, batch, num_q, knowledge_matrix, device)
        optimizer.zero_grad()
        loss = binary_cross_entropy(y, t)
        loss.backward()
        optimizer.step()
        n = t.numel()
        total_loss += float(loss.item()) * n
        total_n += n
    return total_loss / total_n


def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    num_q: int,
    knowledge_matrix: torch.Tensor | None,
    device: torch.device,
) -> dict[str, Any]:
    """Return AUC/loss/prediction count plus cold-start prefix-bucket AUCs.

    Prefix length = number of observed interactions before the predicted step
    (0 = pure cold start). Bucket AUC is NaN when the bucket has fewer than two
    classes. Predictions come from the final test evaluation only.
    """

    model.eval()
    ys: list[float] = []
    ts: list[int] = []
    prefixes: list[int] = []
    total_loss, total_n = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            y, t = _masked_predictions(model, batch, num_q, knowledge_matrix, device)
            loss = binary_cross_entropy(y, t)
            total_loss += float(loss.item()) * t.numel()
            total_n += int(t.numel())
            ys.extend(y.cpu().tolist())
            ts.extend(t.cpu().tolist())
            prefixes.extend(torch.nonzero(batch[4], as_tuple=False)[:, 1].tolist())
    auc = (
        float(metrics.roc_auc_score(ts, ys))
        if len(set(ts)) > 1
        else float("nan")
    )
    cold_start: dict[str, float] = {}
    for name, lo, hi in PREFIX_BUCKETS:
        idx = [
            i for i, p in enumerate(prefixes) if p >= lo and (hi is None or p <= hi)
        ]
        if len(idx) < 2:
            cold_start[name] = float("nan")
            continue
        bucket_ts = [ts[i] for i in idx]
        bucket_ys = [ys[i] for i in idx]
        cold_start[name] = (
            float(metrics.roc_auc_score(bucket_ts, bucket_ys))
            if len(set(bucket_ts)) > 1
            else float("nan")
        )
    return {
        "auc": auc,
        "loss": total_loss / total_n,
        "num_predictions": total_n,
        "cold_start": cold_start,
    }


def _apply_overrides(config: dict[str, Any], cfg: RunConfig) -> dict[str, Any]:
    config = json.loads(json.dumps(config))
    tc = config["train_config"]
    if cfg.epochs is not None:
        tc["num_epochs"] = cfg.epochs
    if cfg.batch_size is not None:
        tc["batch_size"] = cfg.batch_size
    if cfg.seq_len is not None:
        tc["seq_len"] = cfg.seq_len
    if cfg.learning_rate is not None:
        tc["learning_rate"] = cfg.learning_rate
    if cfg.optimizer is not None:
        tc["optimizer"] = cfg.optimizer
    return config


def _make_loader(
    q_seqs: list[np.ndarray],
    r_seqs: list[np.ndarray],
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    dataset = SequenceDataset(q_seqs, r_seqs)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_fn,
        generator=torch.Generator().manual_seed(seed),
    )


def _truncate_train_users(split: UserSequences, ratio: float) -> UserSequences:
    n = max(1, int(round(len(split.u_list) * ratio)))
    return UserSequences(
        q_seqs=split.q_seqs[:n],
        r_seqs=split.r_seqs[:n],
        q_list=split.q_list,
        u_list=split.u_list[:n],
        q2idx=split.q2idx,
        u2idx=split.u2idx,
        dataset_sha256=split.dataset_sha256,
    )


def run_seed(cfg: RunConfig) -> dict[str, Any]:
    """Train one seed with val-based checkpoint selection and a single test eval."""

    set_global_seed(cfg.seed)
    config = _apply_overrides(load_config(cfg.config_path), cfg)
    train_cfg = config["train_config"]
    split_cfg = train_cfg.get("split", {"train": 0.7, "val": 0.15})
    num_epochs = 1 if cfg.quick else int(train_cfg["num_epochs"])
    batch_size = int(train_cfg["batch_size"])
    seq_len = int(train_cfg["seq_len"])
    learning_rate = float(train_cfg["learning_rate"])
    optimizer_name = str(train_cfg["optimizer"])

    data = load_user_sequences(max_users=cfg.max_users)
    splits = split_sequences_by_user(
        data,
        train_ratio=float(split_cfg["train"]),
        val_ratio=float(split_cfg["val"]),
        seed=cfg.seed,
    )
    if cfg.data_ratio < 1.0:
        splits["train"] = _truncate_train_users(splits["train"], cfg.data_ratio)

    device_name = resolve_device(cfg.device)
    device = torch.device(device_name)
    model = build_model(cfg.model_name, data.num_q, config).to(device)

    knowledge_matrix: torch.Tensor | None = None
    if cfg.model_name == "rag_dkt":
        print("[RAG-DKT] Pre-computing per-skill semantic vectors ...")
        knowledge_matrix = model.get_knowledge_matrix(device)

    if optimizer_name == "sgd":
        optimizer = SGD(model.parameters(), learning_rate, momentum=0.9)
    else:
        optimizer = Adam(model.parameters(), learning_rate)

    train_q, train_r = match_seq_len(
        splits["train"].q_seqs, splits["train"].r_seqs, seq_len
    )
    val_q, val_r = match_seq_len(splits["val"].q_seqs, splits["val"].r_seqs, seq_len)
    test_q, test_r = match_seq_len(
        splits["test"].q_seqs, splits["test"].r_seqs, seq_len
    )
    train_loader = _make_loader(train_q, train_r, batch_size, True, cfg.seed)
    val_loader = _make_loader(val_q, val_r, batch_size, False, cfg.seed)
    test_loader = _make_loader(test_q, test_r, batch_size, False, cfg.seed)

    namespace_parts = []
    if cfg.quick:
        namespace_parts.append("quick")
    namespace_parts.append(f"ratio_{cfg.data_ratio:g}")
    if cfg.max_users:
        namespace_parts.append(f"users_{cfg.max_users}")
    ratio_dir = "/".join(namespace_parts)
    ckpt_dir = (
        Path(cfg.checkpoint_root) / cfg.dataset_name / cfg.model_name / ratio_dir
    )
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"seed_{cfg.seed}.pt"

    best_val_auc = -1.0
    best_epoch = 0
    epochs_log: list[dict[str, Any]] = []
    start = time.time()

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()
        train_loss = train_epoch(
            model, train_loader, optimizer, data.num_q, knowledge_matrix, device
        )
        val = evaluate(model, val_loader, data.num_q, knowledge_matrix, device)
        seconds = time.time() - t0
        epochs_log.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_auc": val["auc"],
                "val_loss": val["loss"],
                "val_num_predictions": val["num_predictions"],
                "seconds": round(seconds, 2),
            }
        )
        if not math.isnan(val["auc"]) and float(val["auc"]) > best_val_auc:
            best_val_auc = float(val["auc"])
            best_epoch = epoch
            torch.save(model.state_dict(), ckpt_path)

    if best_epoch == 0:
        # degenerate case (e.g. all-NaN validation): keep the final state
        best_epoch = num_epochs
        best_val_auc = float("nan")
        torch.save(model.state_dict(), ckpt_path)

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    test = evaluate(model, test_loader, data.num_q, knowledge_matrix, device)

    result: dict[str, Any] = {
        "dataset": cfg.dataset_name,
        "model": cfg.model_name,
        "seed": cfg.seed,
        "device": device_name,
        "quick": cfg.quick,
        "data_ratio": cfg.data_ratio,
        "config_hash": compute_config_hash(config),
        "dataset_sha256": data.dataset_sha256,
        "num_q": data.num_q,
        "n_users": len(data.u_list),
        "n_train_users": len(splits["train"].u_list),
        "n_val_users": len(splits["val"].u_list),
        "n_test_users": len(splits["test"].u_list),
        "best_epoch": best_epoch,
        "best_val_auc": best_val_auc,
        "test": {
            "auc": test["auc"],
            "loss": test["loss"],
            "num_predictions": test["num_predictions"],
            "cold_start": test["cold_start"],
        },
        "wall_clock_s": round(time.time() - start, 2),
        "epochs": epochs_log,
    }

    out_dir = (
        Path(cfg.results_root) / cfg.dataset_name / cfg.model_name / ratio_dir
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"run_seed_{cfg.seed}.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(
        f"seed={cfg.seed:>5} best_epoch={best_epoch:>3} "
        f"val_auc={best_val_auc:.4f} test_auc={test['auc']:.4f} "
        f"test_loss={test['loss']:.4f} wall={result['wall_clock_s']}s"
    )
    return result


def _write_summary_csv(
    results: list[dict[str, Any]], cfg: RunConfig
) -> tuple[Path, Path, Path]:
    namespace_parts = []
    if cfg.quick:
        namespace_parts.append("quick")
    namespace_parts.append(f"ratio_{cfg.data_ratio:g}")
    if cfg.max_users:
        namespace_parts.append(f"users_{cfg.max_users}")
    ratio_dir = "/".join(namespace_parts)
    out_dir = (
        Path(cfg.results_root) / cfg.dataset_name / cfg.model_name / ratio_dir
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_path = out_dir / "summary.csv"
    fieldnames = [
        "seed",
        "device",
        "data_ratio",
        "n_users",
        "n_train_users",
        "n_val_users",
        "n_test_users",
        "num_q",
        "config_hash",
        "dataset_sha256",
        "best_epoch",
        "best_val_auc",
        "test_auc",
        "test_loss",
        "test_num_predictions",
        "wall_clock_s",
    ]
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(
                {
                    "seed": r["seed"],
                    "device": r["device"],
                    "data_ratio": r["data_ratio"],
                    "n_users": r["n_users"],
                    "n_train_users": r["n_train_users"],
                    "n_val_users": r["n_val_users"],
                    "n_test_users": r["n_test_users"],
                    "num_q": r["num_q"],
                    "config_hash": r["config_hash"],
                    "dataset_sha256": r["dataset_sha256"],
                    "best_epoch": r["best_epoch"],
                    "best_val_auc": r["best_val_auc"],
                    "test_auc": r["test"]["auc"],
                    "test_loss": r["test"]["loss"],
                    "test_num_predictions": r["test"]["num_predictions"],
                    "wall_clock_s": r["wall_clock_s"],
                }
            )

    cold_path = out_dir / "cold_start.csv"
    with open(cold_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "bucket", "auc"])
        for r in results:
            for name in PREFIX_BUCKETS:
                writer.writerow(
                    [r["seed"], name[0], r["test"]["cold_start"][name[0]]]
                )

    agg_path = out_dir / "aggregate.csv"
    values = {m: [r["test"][m] for r in results] for m in ("auc", "loss")}
    with open(agg_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "mean", "std", "min", "max", "n_seeds"])
        for metric, vals in values.items():
            arr = np.asarray(vals, dtype=float)
            writer.writerow(
                [
                    f"test_{metric}",
                    round(float(np.nanmean(arr)), 6),
                    round(float(np.nanstd(arr)), 6),
                    round(float(np.nanmin(arr)), 6),
                    round(float(np.nanmax(arr)), 6),
                    len(vals),
                ]
            )
    return summary_path, agg_path, cold_path


def run_experiment(cfg: RunConfig, seeds: list[int] | None = None) -> dict[str, Any]:
    """Run one configuration over multiple seeds and persist JSON + CSV artifacts."""

    seeds = seeds or DEFAULT_SEEDS
    if cfg.quick:
        seeds = seeds[:1]
        if cfg.max_users is None:
            cfg = replace(cfg, max_users=200)
    results = [run_seed(replace(cfg, seed=s)) for s in seeds]
    summary_path, agg_path, cold_path = _write_summary_csv(results, cfg)
    print(f"[OK] results -> {summary_path} (+ aggregate.csv, cold_start.csv)")
    return {
        "runs": results,
        "summary_csv": str(summary_path),
        "aggregate_csv": str(agg_path),
        "cold_start_csv": str(cold_path),
    }
