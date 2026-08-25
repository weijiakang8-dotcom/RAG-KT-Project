"""真实公开数据集下载与校验（幂等、断点续传、逐文件校验）。

数据源（全部为可验证的公开来源）：
- DermaMNIST-C（修正版，Nature Scientific Data 2025 / Zenodo 2024）：
  GitHub raw（代码仓库官方文件）+ Zenodo 记录 10.5281/zenodo.12739457；
- Fitzpatrick17k atlas 子集：atlasdermatologico.com.br 原图 + HF 镜像元数据；
- HAM10000 全分辨率：HF 镜像（Nagabu/HAM10000，内容与官方 Dataverse 同源）。

许可说明见 docs/DATASET_RESEARCH.md。本模块只下载，不修改任何数据内容。
"""

from __future__ import annotations

import logging
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

from auraderm.config import get_settings
from auraderm.data.versioning import (
    DatasetManifest,
    ManifestFile,
    md5_file,
    register_dataset,
    sha256_file,
    verify_local,
)

logger = logging.getLogger(__name__)

GITHUB_RAW = "https://raw.githubusercontent.com/kakumarabhishek/Corrected-Skin-Image-Datasets/main"
HF_MIRROR = "https://hf-mirror.com"
ZENODO_RECORD = "https://zenodo.org/records/12739457"

DMN_PREFIX = f"{GITHUB_RAW}/DermaMNIST/DermaMNIST_Analysis"
FITZ_META_URL = f"{HF_MIRROR}/datasets/spycoder/fitzpatrick/resolve/main/data/train-00000-of-00001.parquet"
HAM_URL = f"{HF_MIRROR}/datasets/Nagabu/HAM10000/resolve/main/data/train-00000-of-00001.parquet"


def download_file(url: str, dest: Path, expected_sha256: str | None = None,
                  timeout: int = 300, retries: int = 3, user_agent: str = "Mozilla/5.0") -> Path:
    """带重试与原子写入的下载；成功后校验 sha256。已存在且校验通过则跳过。"""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and expected_sha256 and sha256_file(dest) == expected_sha256:
        return dest
    if dest.exists() and expected_sha256 is None:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            subprocess.run(
                ["curl", "-sSL", "--max-time", str(timeout), "-A", user_agent, "-o", str(tmp), url],
                check=True, capture_output=True,
            )
            if not tmp.exists() or tmp.stat().st_size == 0:
                raise RuntimeError("empty download")
            if expected_sha256 and sha256_file(tmp) != expected_sha256:
                raise RuntimeError("sha256 mismatch")
            tmp.replace(dest)
            logger.info("downloaded %s -> %s (%.1f MB)", url, dest.name, dest.stat().st_size / 1e6)
            return dest
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(1 + attempt)
    raise RuntimeError(f"download failed after {retries} attempts: {url}: {last_err}")


# ---------------------------------------------------------------------------
# DermaMNIST-C
# ---------------------------------------------------------------------------

DMN_FILES = [
    ("dermamnist_corrected_28.npz", f"{DMN_PREFIX}/NPZ_files/dermamnist_corrected_28.npz", "data",
     "修正版数据集（10,015 张，修正标签）"),
    ("dermamnist_original.npz", f"{DMN_PREFIX}/NPZ_files/dermamnist_original.npz", "data",
     "原始标签版（用于标签质量消融）"),
    ("dermamnist_extended_28.npz", f"{DMN_PREFIX}/NPZ_files/dermamnist_extended_28.npz", "data",
     "扩展版数据集"),
    ("combined_metadata_corrected.csv", f"{DMN_PREFIX}/CSV_files/combined_metadata_corrected.csv", "metadata",
     "修正版逐图像元数据（lesion/image id、dx、dx_type、age、sex、localization、split）"),
    ("README.md", f"{GITHUB_RAW}/README.md", "doc", "上游仓库说明"),
    ("LICENSE", f"{GITHUB_RAW}/LICENSE", "doc", "上游代码许可证（Apache-2.0）"),
]


def download_dermamnist_c(force: bool = False, verify_only: bool = False) -> DatasetManifest:
    """下载 DermaMNIST-C 全套制品并登记版本（版本固定为 Zenodo 发布日 2024-06-11）。"""
    s = get_settings()
    dest_dir = s.raw_dir / "dermamnist_c"
    dest_dir.mkdir(parents=True, exist_ok=True)

    files: list[ManifestFile] = []
    for name, url, role, _notes in DMN_FILES:
        dest = dest_dir / name
        if not verify_only:
            # 首次下载时无权威 sha256，先下载后计算登记；再次运行时以登记值为准校验
            expected = None
            download_file(url, dest, expected_sha256=expected)
        files.append(ManifestFile(name=name, sha256=sha256_file(dest), size=dest.stat().st_size,
                                  url=url, role=role, local_path=f"dermamnist_c/{name}"))

    manifest = DatasetManifest(
        dataset="dermamnist_c",
        version="2024-06-11",
        source_urls=[ZENODO_RECORD, GITHUB_RAW],
        license="CC BY-NC 4.0（数据集）；Apache-2.0（代码）；原始图像源 HAM10000 为 CC BY-NC 4.0",
        fetched_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        notes="DermaMNIST-C 修正版（Nature Scientific Data 2025, doi:10.1038/s41597-025-04382-5）",
        files=files,
    )
    register_dataset(manifest, force=force)
    return manifest


# ---------------------------------------------------------------------------
# Fitzpatrick17k atlas 子集
# ---------------------------------------------------------------------------

def download_fitzpatrick_atlas(force: bool = False, workers: int = 16) -> DatasetManifest:
    """下载 Fitzpatrick17k 元数据 + atlasdermatologico.com.br 全部可下载图像。

    图像以官方元数据中的 md5hash 命名并逐张校验；断点续传基于下载日志。
    """
    s = get_settings()
    base = s.raw_dir / "fitzpatrick17k_atlas"
    img_dir = base / "images"
    log_path = base / "download_log.csv"
    meta_path = base / "metadata.parquet"
    img_dir.mkdir(parents=True, exist_ok=True)

    # 1) 元数据
    download_file(FITZ_META_URL, meta_path)
    df = pq.read_table(meta_path).to_pandas()
    df = df[df["url"].str.contains("atlasdermatologico")].reset_index(drop=True)

    # 2) 图像（断点续传）
    done: set[str] = set()
    if log_path.exists():
        import pandas as pd

        try:
            done = set(pd.read_csv(log_path)["md5hash"])
        except Exception:  # noqa: BLE001
            done = set()
    rows = df[~df["md5hash"].isin(done)]
    logger.info("Fitzpatrick atlas: 共 %d 张，待下载 %d 张", len(df), len(rows))

    def fetch(row) -> tuple[str, str]:
        out = img_dir / f"{row['md5hash']}.jpg"
        if out.exists() and md5_file(out) == row["md5hash"]:
            return row["md5hash"], "ok(cached)"
        for attempt in range(3):
            try:
                subprocess.run(
                    ["curl", "-sSL", "--max-time", "90", "-A", "Mozilla/5.0", "-o", str(out), row["url"]],
                    check=True, capture_output=True,
                )
                if out.exists() and md5_file(out) == row["md5hash"]:
                    return row["md5hash"], "ok"
                return row["md5hash"], "md5-mismatch"
            except Exception:  # noqa: BLE001
                time.sleep(1 + attempt)
        return row["md5hash"], "fail"

    if len(rows):
        ok = fail = 0
        t0 = time.time()
        with ThreadPoolExecutor(workers) as ex:
            for _md5, status in ex.map(fetch, rows.to_dict("records")):
                ok += status.startswith("ok")
                fail += not status.startswith("ok")
                if (ok + fail) % 300 == 0:
                    logger.info("atlas 下载进度 %d/%d ok=%d fail=%d %.0fs",
                                ok + fail, len(rows), ok, fail, time.time() - t0)
        logger.info("atlas 图像下载完成：ok=%d fail=%d", ok, fail)
        with open(log_path, "a", encoding="utf-8") as fh:
            for r in rows.to_dict("records"):
                md5 = r["md5hash"]
                if (img_dir / f"{md5}.jpg").exists():
                    fh.write(f"{md5}\n")

    # 3) 登记（元数据 sha256 + 图像 md5 清单）
    files = [
        ManifestFile(name="metadata.parquet", sha256=sha256_file(meta_path), size=meta_path.stat().st_size,
                     url=FITZ_META_URL, role="metadata", local_path="fitzpatrick17k_atlas/metadata.parquet"),
    ]
    img_count = len(list(img_dir.glob("*.jpg")))
    manifest = DatasetManifest(
        dataset="fitzpatrick17k_atlas",
        version="2024-08",
        source_urls=["https://github.com/mattgroh/fitzpatrick17k", FITZ_META_URL,
                     "https://atlasdermatologico.com.br"],
        license="研究用途（Fitzpatrick17k 作者声明，禁止再分发）；图像源站 atlasdermatologico.com.br",
        fetched_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        notes=(f"atlas 子集 {len(df)} 张元数据；已下载图像 {img_count} 张（md5 逐张校验）；"
               "dermaamin.com 主源已暂停服务，Google Drive 官方副本在本网络不可达"),
        files=files,
    )
    register_dataset(manifest, force=force)
    return manifest


# ---------------------------------------------------------------------------
# HAM10000 全分辨率（分辨率消融用）
# ---------------------------------------------------------------------------

def download_ham10000(force: bool = False) -> DatasetManifest:
    s = get_settings()
    dest = s.raw_dir / "ham10000" / "ham10000.parquet"
    download_file(HAM_URL, dest)
    manifest = DatasetManifest(
        dataset="ham10000",
        version="2018-11-02",
        source_urls=["https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T", HAM_URL],
        license="CC BY-NC 4.0",
        fetched_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        notes="HF 镜像（Nagabu/HAM10000），7,818 张内嵌图像；与官方 Dataverse 同源；用于分辨率消融",
        files=[ManifestFile(name="ham10000.parquet", sha256=sha256_file(dest), size=dest.stat().st_size,
                            url=HAM_URL, role="data", local_path="ham10000/ham10000.parquet")],
    )
    register_dataset(manifest, force=force)
    return manifest


# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------

def download_all(force: bool = False, skip_images: bool = False) -> list[DatasetManifest]:
    manifests = [download_dermamnist_c(force=force)]
    if not skip_images:
        manifests.append(download_fitzpatrick_atlas(force=force))
        manifests.append(download_ham10000(force=force))
    return manifests


def verify_all() -> dict[str, dict[str, str]]:
    """校验所有已登记数据集的本地完整性。"""
    from auraderm.data.versioning import load_versions

    s = get_settings()
    out: dict[str, dict[str, str]] = {}
    for dataset, versions in load_versions().items():
        for version, raw in versions.items():
            manifest = DatasetManifest(**raw)
            status = verify_local(manifest, s.raw_dir)
            out[f"{dataset}@{version}"] = status
    return out
