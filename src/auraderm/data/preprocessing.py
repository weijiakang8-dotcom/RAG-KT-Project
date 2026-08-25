"""数据预处理：把原始真实数据整理为治理后的事实层（parquet 元数据表 + 画像）。

原则：
- 原始文件永不修改（只读）；
- 治理后产物写入 `data/governed/`，带内容 SHA256 与版本；
- npz 与 CSV 标签计数差异（约 0.05%）作为数据治理发现记录在画像中，不强行对齐。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from auraderm.config import get_settings
from auraderm.data.dictionary import build_data_dictionary
from auraderm.data.schema import DERMA_DX, DERMA_DX_TYPE
from auraderm.data.versioning import md5_file, sha256_file

logger = logging.getLogger(__name__)


def _write_governed(df: pd.DataFrame, name: str, notes: str) -> Path:
    s = get_settings()
    out = s.governed_dir / name
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    profile = {
        "name": name,
        "rows": len(df),
        "columns": list(df.columns),
        "sha256": sha256_file(out),
        "size_bytes": out.stat().st_size,
        "generated_at": pd.Timestamp.now().isoformat(),
        "notes": notes,
    }
    (out.with_suffix(".profile.json")).write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("治理后产物 %s：%d 行（sha256=%s）", name, len(df), profile["sha256"][:12])
    return out


# ---------------------------------------------------------------------------
# DermaMNIST-C
# ---------------------------------------------------------------------------

def govern_dermamnist() -> dict[str, object]:
    """构建 DermaMNIST-C 治理层：
    1) metadata.parquet —— 修正版逐图像元数据（清洗后）；
    2) profile.json —— npz 三版本（corrected/original/extended）的画像 + npz/CSV 一致性发现。
    """
    s = get_settings()
    raw = s.raw_dir / "dermamnist_c"

    # 1) 元数据
    csv_path = raw / "combined_metadata_corrected.csv"
    df = pd.read_csv(csv_path)
    df = df.rename(columns={"dx": "dx", "dx_type": "dx_type"})
    # 清洗：age 缺失保留 NaN；sex unknown 保留；split 规范化
    df["sex"] = df["sex"].replace({"": None, "nan": None})
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    # 契约断言（pandera 全量校验见 tests/test_schema）
    assert df["image_id"].is_unique and set(df["dx"]).issubset(set(DERMA_DX)), "元数据契约违反"
    assert set(df["dx_type"]).issubset(set(DERMA_DX_TYPE))
    assert set(df["split"]) == {"train", "val", "test"}
    meta_out = _write_governed(df, "dermamnist_c/metadata.parquet",
                               "DermaMNIST-C 修正版元数据（来源: combined_metadata_corrected.csv）")
    del meta_out

    # 2) npz 画像 + 一致性发现
    profile: dict[str, object] = {"metadata_sha256": sha256_file(csv_path)}
    for npz_name in ["dermamnist_corrected_28.npz", "dermamnist_original.npz", "dermamnist_extended_28.npz"]:
        p = raw / npz_name
        if not p.exists():
            continue
        z = np.load(p)
        counts: dict[str, list[int]] = {}
        for split in ["train", "val", "test"]:
            arr = z[f"{split}_labels"].ravel()
            counts[split] = np.bincount(arr, minlength=7).tolist()
        profile[npz_name] = {
            "sha256": sha256_file(p),
            "train_shape": list(z["train_images"].shape),
            "label_counts_by_split": counts,
        }

    # npz(修正版) 与 CSV 的标签计数一致性（治理发现）
    npz_counts = np.bincount(np.load(raw / "dermamnist_corrected_28.npz")["train_labels"].ravel(), minlength=7)
    csv_train = df[df["split"] == "train"]
    csv_counts = np.bincount(csv_train["dx"].map({c: i for i, c in enumerate(DERMA_DX)}).values, minlength=7)
    diff = int(np.abs(npz_counts - csv_counts).sum())
    profile["npz_csv_consistency"] = {
        "npz_train_counts": npz_counts.tolist(),
        "csv_train_counts": csv_counts.tolist(),
        "abs_diff_sum": diff,
        "finding": (f"npz 与 CSV 的 train 标签计数绝对差合计 {diff}（约 {diff / 8215:.3%}），"
                    "两者为同源不同制品（npz 为模型输入，CSV 为元数据），平台记录该差异但不强行对齐"),
    }

    (s.governed_dir / "dermamnist_c" / "npz_profile.json").write_text(
        json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("DermaMNIST 治理完成：%d 行元数据", len(df))
    return {"metadata_rows": len(df), "profile": profile}


# ---------------------------------------------------------------------------
# Fitzpatrick17k atlas 子集
# ---------------------------------------------------------------------------

def govern_fitzpatrick() -> dict[str, object]:
    """构建 Fitzpatrick17k 治理层：
    - 缺失肤色（-1）转为 null；
    - 图像可用性（本地是否已下载）标记；
    - 9 大类/3 分法/114 病种画像与长尾统计。
    """
    s = get_settings()
    meta = s.raw_dir / "fitzpatrick17k_atlas" / "metadata.parquet"
    img_dir = s.raw_dir / "fitzpatrick17k_atlas" / "images"
    df = pd.read_parquet(meta)
    n0 = len(df)
    df = df.rename(columns={"fitzpatrick_scale": "fitzpatrick_scale", "nine_partition_label": "nine_partition_label"})
    df["fitzpatrick_scale"] = df["fitzpatrick_scale"].replace(-1, None)
    df["fitzpatrick_centaur"] = df["fitzpatrick_centaur"].replace(-1, None)
    df["image_available"] = df["md5hash"].apply(
        lambda h: md5_file(img_dir / f"{h}.jpg") == h if (img_dir / f"{h}.jpg").exists() else False)
    df["url_domain"] = df["url"].str.split("/").str[2] if "url" in df.columns else ""
    assert df["md5hash"].is_unique

    out = _write_governed(df, "fitzpatrick17k/metadata.parquet",
                          "Fitzpatrick17k 元数据（atlas 子集下载状态标记；-1 肤色转为缺失）")
    build_data_dictionary(df, "fitzpatrick17k", out_dir=s.dictionary_dir)

    summary = {
        "rows": n0,
        "governed_sha256": sha256_file(out)[:16],
        "images_available": int(df["image_available"].sum()),
        "three_partition": df["three_partition_label"].value_counts().to_dict(),
        "fitzpatrick_scale_missing": int(df["fitzpatrick_scale"].isna().sum()),
        "condition_count": int(df["label"].nunique()),
    }
    logger.info("Fitzpatrick 治理完成：%d 行，图像可用 %d", n0, summary["images_available"])
    return summary


# ---------------------------------------------------------------------------
# HAM10000 全分辨率（分辨率消融用）
# ---------------------------------------------------------------------------

def govern_ham10000() -> dict[str, object]:
    """构建 HAM10000 索引表：image_id（来自内嵌 path）、修正标签（对齐 DermaMNIST-C）、
    原始标签、尺寸。图像字节保留在 raw parquet，ML 层按需读取。"""
    s = get_settings()
    raw_p = s.raw_dir / "ham10000" / "ham10000.parquet"
    meta_csv = s.raw_dir / "dermamnist_c" / "combined_metadata_corrected.csv"
    if not raw_p.exists() or not meta_csv.exists():
        raise FileNotFoundError("缺少 HAM10000 或 DermaMNIST-C 元数据，请先运行 download")
    df = pd.read_parquet(raw_p)

    def extract(row):
        d = row["image"]
        path = d.get("path", "") if isinstance(d, dict) else ""
        return path.split("/")[-1].replace(".jpg", "")

    df["image_id"] = df.apply(extract, axis=1)
    meta = pd.read_csv(meta_csv)[["image_id", "lesion_id", "dx", "dx_type", "age", "sex", "localization", "split"]]
    df = df.merge(meta, on="image_id", how="left")
    df["has_corrected_label"] = df["dx"].notna()
    n_joined = int(df["has_corrected_label"].sum())
    df = df.drop(columns=["image"])
    out = _write_governed(df, "ham10000/index.parquet",
                          f"HAM10000 镜像与 DermaMNIST-C 修正标签按 image_id 关联（{n_joined}/{len(df)} 命中）")
    return {"rows": len(df), "joined_with_corrected_labels": n_joined, "sha256": sha256_file(out)}
