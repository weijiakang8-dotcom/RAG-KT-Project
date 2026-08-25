"""数据版本登记与完整性校验。

规则：
- 每个数据集以 (dataset, version) 为键登记；
- 同一 (dataset, version) 的内容不可变：内容不同的重复登记直接拒绝；
- 每次登记记录：来源 URL、许可证、逐文件 SHA256/md5、大小、获取时间；
- `verify` 可对本地产物做全量完整性校验。

存放于 `data/manifests/versions.json`（防覆盖，修改需显式 `force` 并写审计）。
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field

from auraderm.config import get_settings

logger = logging.getLogger(__name__)

ALGORITHMS = {"sha256", "md5"}


class DataVersionConflict(Exception):
    """同一 (dataset, version) 已存在且内容不一致。"""


class ManifestFile(BaseModel):
    name: str
    sha256: str | None = None
    md5: str | None = None
    size: int | None = None
    url: str | None = None
    role: str = "data"  # data / code / metadata / checksum
    local_path: str = ""  # 相对数据目录的路径


class DatasetManifest(BaseModel):
    dataset: str
    version: str
    source_urls: list[str] = Field(default_factory=list)
    license: str = ""
    fetched_at: str = ""
    notes: str = ""
    files: list[ManifestFile] = Field(default_factory=list)

    def total_size(self) -> int:
        return sum(f.size or 0 for f in self.files)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def md5_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def _versions_path() -> Path:
    return get_settings().manifest_dir / "versions.json"


def load_versions() -> dict[str, dict[str, dict]]:
    """返回 {dataset: {version: manifest_dict}}。"""
    p = _versions_path()
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {}


def register_dataset(manifest: DatasetManifest, force: bool = False) -> bool:
    """登记一个数据集版本。同键同内容幂等；同键不同内容拒绝（force 可覆盖并写审计）。

    返回 True 表示"本次新增或内容未变"，False 表示被 force 覆盖。
    """
    versions = load_versions()
    existing = versions.get(manifest.dataset, {}).get(manifest.version)
    if existing is not None:
        if existing == manifest.model_dump():
            logger.info("dataset %s@%s 已登记且内容一致，跳过", manifest.dataset, manifest.version)
            return True
        if not force:
            raise DataVersionConflict(
                f"dataset {manifest.dataset}@{manifest.version} 已存在且内容不同："
                f"拒绝静默覆盖。如确需更新请显式 force（会留下审计记录）。"
            )
        logger.warning("dataset %s@%s 被 force 覆盖（原内容保留在审计日志）", manifest.dataset, manifest.version)
        _append_audit("version_force_overwrite", {"dataset": manifest.dataset, "version": manifest.version})

    versions.setdefault(manifest.dataset, {})[manifest.version] = manifest.model_dump()
    _versions_path().write_text(json.dumps(versions, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("登记数据集版本 %s@%s（%d 个文件，%.1f MB）",
                manifest.dataset, manifest.version, len(manifest.files), manifest.total_size() / 1e6)
    return True


def get_manifest(dataset: str, version: str | None = None) -> DatasetManifest | None:
    versions = load_versions()
    ds = versions.get(dataset, {})
    if not ds:
        return None
    key = version or sorted(ds.keys())[-1]
    raw = ds.get(key)
    return DatasetManifest(**raw) if raw else None


def verify_local(manifest: DatasetManifest, base_dir: Path) -> dict[str, str]:
    """按清单校验本地文件，返回 {filename: ok|missing|sha256-mismatch|md5-mismatch|size-mismatch}。"""
    result: dict[str, str] = {}
    for f in manifest.files:
        p = base_dir / f.local_path if f.local_path else base_dir / f.name
        if not p.exists():
            result[f.name] = "missing"
            continue
        if f.sha256 and sha256_file(p) != f.sha256:
            result[f.name] = "sha256-mismatch"
            continue
        if f.md5 and md5_file(p) != f.md5:
            result[f.name] = "md5-mismatch"
            continue
        if f.size is not None and p.stat().st_size != f.size:
            result[f.name] = "size-mismatch"
            continue
        result[f.name] = "ok"
    return result


def _append_audit(action: str, payload: dict) -> None:
    p = get_settings().manifest_dir / "audit.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"ts": time.time(), "action": action, **payload}, ensure_ascii=False) + "\n")


@dataclass
class _Dummy:  # 兼容旧代码引用
    pass
