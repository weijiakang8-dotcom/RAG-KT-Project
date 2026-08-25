"""ML 数据集：真实数据加载、标签映射、torch Dataset、切分与泄漏审计。"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from auraderm.config import get_settings

logger = logging.getLogger(__name__)

DERMA_CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
MALIGNANT_CLASSES = {"akiec", "bcc", "mel"}  # 恶性 = 光化性角化病 + 基底细胞癌 + 黑色素瘤

DATA_VERSIONS = {"dermamnist_c": "2024-06-11", "fitzpatrick17k_atlas": "2024-08"}


@dataclass
class DermaMNISTData:
    """DermaMNIST-C 某版本的全部图像与标签（npz 内存态）。"""

    version: str  # corrected / original / extended
    images_train: np.ndarray
    labels_train: np.ndarray
    images_val: np.ndarray
    labels_val: np.ndarray
    images_test: np.ndarray
    labels_test: np.ndarray

    def binary_labels(self, arr: np.ndarray) -> np.ndarray:
        """7 类 -> 恶性(1)/良性(0)。"""
        return np.array([1 if DERMA_CLASSES[int(i)] in MALIGNANT_CLASSES else 0 for i in arr], dtype=np.int64)

    def label_names(self) -> list[str]:
        return DERMA_CLASSES


def load_dermamnist(version: str = "corrected") -> DermaMNISTData:
    """加载 DermaMNIST-C npz（真实数据，需先运行 download）。"""
    s = get_settings()
    p = s.raw_dir / "dermamnist_c" / f"dermamnist_{version}_28.npz"
    if version == "original":
        p = s.raw_dir / "dermamnist_c" / "dermamnist_original.npz"
    if not p.exists():
        raise FileNotFoundError(f"请先下载数据集: {p}（auraderm download）")
    z = np.load(p)
    return DermaMNISTData(
        version=version,
        images_train=z["train_images"], labels_train=z["train_labels"].ravel(),
        images_val=z["val_images"], labels_val=z["val_labels"].ravel(),
        images_test=z["test_images"], labels_test=z["test_labels"].ravel(),
    )


def compute_class_weights(labels: np.ndarray, binary: bool = True) -> np.ndarray:
    """按频率倒数归一化的类别权重（处理不平衡）。"""
    if binary:
        counts = np.bincount(labels, minlength=2)
    else:
        counts = np.bincount(labels, minlength=7)
    n = counts.sum()
    weights = n / (len(counts) * counts.astype(float))
    weights[counts == 0] = 1.0
    return weights


def leak_audit(meta: object) -> dict:
    """病灶级泄漏审计：同 lesion_id 是否跨 split。meta 为治理后的元数据 DataFrame。"""

    df = meta  # pd.DataFrame
    if "lesion_id" not in df.columns:
        return {"auditable": False}
    grp = df.groupby("lesion_id")["split"].nunique()
    leaked = grp[grp > 1]
    return {
        "auditable": True,
        "lesions_crossing_splits": int(len(leaked)),
        "images_in_lesions_crossing_splits": int(df[df["lesion_id"].isin(leaked.index)].shape[0]),
        "total_lesions": int(df["lesion_id"].nunique()),
    }


# ---------------------------------------------------------------------------
# Fitzpatrick17k atlas 外部验证集
# ---------------------------------------------------------------------------

@dataclass
class FitzpatrickAtlas:
    metadata: object  # pd.DataFrame
    images_dir: Path

    def binary_target(self, three_partition: str) -> int:
        return 1 if three_partition == "malignant" else 0


def load_fitzpatrick_atlas() -> FitzpatrickAtlas:
    """加载 Fitzpatrick17k atlas 子集（需先 download）。"""
    s = get_settings()
    meta = s.governed_dir / "fitzpatrick17k" / "metadata.parquet"
    img_dir = s.raw_dir / "fitzpatrick17k_atlas" / "images"
    if not meta.exists():
        raise FileNotFoundError("缺少 Fitzpatrick 治理元数据（auraderm govern）")
    import pandas as pd  # noqa: PLC0415

    df = pd.read_parquet(meta)
    return FitzpatrickAtlas(metadata=df, images_dir=img_dir)
