"""训练循环：MPS/CUDA/CPU，类别权重、早停（val AUC）、配置快照、实验登记。"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from auraderm.experiment.registry import RunRegistry
from auraderm.ml.dataset import compute_class_weights, load_dermamnist
from auraderm.ml.evaluate import evaluate_binary
from auraderm.ml.models import build_model, count_parameters

logger = logging.getLogger(__name__)


@dataclass
class TrainConfig:
    model_name: str = "efficientnet_b0"
    data_version: str = "corrected"  # corrected / original / extended
    binary: bool = True
    epochs: int = 12
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = 42
    device: str = ""
    quick: bool = False
    quick_subset: int = 800
    augment: bool = True
    label_smoothing: float = 0.0
    pos_weight: float | None = None  # None = 按类别频率自动
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}

    @classmethod
    def from_dict(cls, d: dict) -> TrainConfig:
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})


def _to_device(device: str) -> torch.device:
    if not device:
        from auraderm.config import get_settings  # noqa: PLC0415

        device = get_settings().resolved_device
    if device == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if device == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class _ImageDataset(torch.utils.data.Dataset):
    """逐样本 28→224 插值 + 归一化的 Dataset（避免 5GB 常驻张量导致内存抖动）。

    注：本环境 torch 2.13 的跨维度广播行为异常（3D-4D 相减会错误前置 batch 维），
    因此归一化使用逐通道标量运算，不依赖张量广播。
    """

    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)

    def __init__(self, images: np.ndarray, labels: np.ndarray, target: int = 224) -> None:
        self.images = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255.0
        self.labels = torch.from_numpy(labels).long()
        self.target = target

    def __len__(self) -> int:
        return len(self.labels)

    @staticmethod
    def _normalize(x: torch.Tensor) -> torch.Tensor:
        """逐通道标量归一化（无广播依赖）。x: (C,H,W)。"""
        for c in range(3):
            x[c] = (x[c] - _ImageDataset.IMAGENET_MEAN[c]) / _ImageDataset.IMAGENET_STD[c]
        return x

    def __getitem__(self, idx: int):
        x = self.images[idx]
        if self.target != x.shape[-1]:
            x = torch.nn.functional.interpolate(x.unsqueeze(0), size=(self.target, self.target),
                                                mode="bilinear", align_corners=False).squeeze(0)
        return self._normalize(x), self.labels[idx]


def _build_loaders(cfg: TrainConfig, data, seed: int):
    """把 np 数组转成 DataLoader（逐样本插值到 224，低内存占用）。"""

    def loader(imgs, labels, shuffle: bool) -> DataLoader:
        ds = _ImageDataset(imgs, labels, target=224)
        return DataLoader(ds, batch_size=cfg.batch_size, shuffle=shuffle,
                          num_workers=0, generator=torch.Generator().manual_seed(seed))

    if cfg.binary:
        tr = data.binary_labels(data.labels_train)
        va = data.binary_labels(data.labels_val)
    else:
        tr, va = data.labels_train, data.labels_val
    if cfg.quick:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(tr), min(cfg.quick_subset, len(tr)), replace=False)
        tr, x_tr = tr[idx], data.images_train[idx]
        val_idx = rng.choice(len(va), min(cfg.quick_subset // 2, len(va)), replace=False)
        va, x_va = va[val_idx], data.images_val[val_idx]
    else:
        x_tr, x_va = data.images_train, data.images_val
    return loader(x_tr, tr, True), loader(x_va, va, False)


def train_classifier(cfg: TrainConfig, registry: RunRegistry | None = None,
                     run_id: str | None = None, out_dir: Path | None = None,
                     task: str = "malignancy") -> dict:
    """训练一个分类器；返回 metrics 与产物路径。registry 提供时自动登记。"""
    t0 = time.time()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = _to_device(cfg.device)
    data = load_dermamnist(cfg.data_version)
    train_loader, val_loader = _build_loaders(cfg, data, cfg.seed)

    num_classes = 2 if cfg.binary else 7
    model = build_model(cfg.model_name, num_classes=num_classes, pretrained=not cfg.quick).to(device)
    logger.info("模型 %s：参数量 %d，设备 %s，训练 %d 样本",
                cfg.model_name, count_parameters(model), device, len(train_loader.dataset))

    if cfg.binary:
        labels = data.binary_labels(data.labels_train)
    else:
        labels = data.labels_train
    if cfg.binary:
        # 二分类：BCEWithLogitsLoss + pos_weight（默认按类别频率自动）
        w = compute_class_weights(labels, binary=True)
        pos = float(cfg.pos_weight if cfg.pos_weight is not None else w[1])
        criterion = torch.nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([pos], device=device))
    else:
        # 多分类：CrossEntropyLoss + 类别权重
        w = compute_class_weights(labels, binary=False)
        criterion = torch.nn.CrossEntropyLoss(
            weight=torch.tensor(w, dtype=torch.float32, device=device))

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    history = []
    best_auc, best_epoch = -1.0, -1
    best_state = None
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total_loss, n = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            if cfg.binary:
                loss = criterion(logits[:, 1], y.float())
            else:
                loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(x)
            n += len(x)
        scheduler.step()
        # val
        val_probs, val_labels = predict_probs(model, val_loader, device, cfg.binary)
        vm = evaluate_binary(val_probs, val_labels)
        history.append({"epoch": epoch, "train_loss": round(total_loss / n, 4),
                        "val_auc": vm["auc"], "val_f1": vm["f1"]})
        if vm["auc"] > best_auc:
            best_auc, best_epoch = vm["auc"], epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        logger.info("epoch %d/%d loss=%.4f val_auc=%.4f", epoch, cfg.epochs, total_loss / n, vm["auc"])

    # 恢复最优权重（按 val AUC 选择）
    model.load_state_dict(best_state)

    # 用 val 选出的最优模型评估 test（协议：test 每 seed 只评估一次）
    test_loader = _make_test_loader(cfg, data, cfg.seed)
    test_probs, test_labels = predict_probs(model, test_loader, device, cfg.binary)
    te = evaluate_binary(test_probs, test_labels)

    # 保存产物
    base = out_dir or Path(".")
    base.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": cfg.to_dict(), "best_epoch": best_epoch},
               base / "best.pt")
    (base / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    np.save(base / "test_probs.npy", test_probs)
    np.save(base / "test_labels.npy", test_labels)
    import csv  # noqa: PLC0415

    with open(base / "train_history.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)

    metrics = {
        "model_name": cfg.model_name, "data_version": cfg.data_version, "binary": cfg.binary,
        "seed": cfg.seed, "device": str(device), "best_epoch": best_epoch,
        "val_auc_best": round(best_auc, 4),
        "train_seconds": round(time.time() - t0, 1),
        "test": te,
        "history": history,
    }
    if registry and run_id:
        registry.metric(task, run_id, "val_auc", best_auc, step=best_epoch)
        registry.metric(task, run_id, "test_auc", te["auc"])
    return metrics


def _make_test_loader(cfg: TrainConfig, data, seed: int):
    from torch.utils.data import DataLoader  # noqa: PLC0415

    if cfg.binary:
        lab = data.binary_labels(data.labels_test)
    else:
        lab = data.labels_test
    ds = _ImageDataset(data.images_test, lab, target=224)
    return DataLoader(ds, batch_size=cfg.batch_size, shuffle=False)


def predict_probs(model: torch.nn.Module, loader: DataLoader, device: torch.device,
                  binary: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """推理得到 (probs, labels)。二分类输出正类概率；多分类输出 argmax 概率。"""
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            if binary:
                probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            else:
                probs = torch.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(y.cpu().numpy())
    return np.concatenate(all_probs), np.concatenate(all_labels)
