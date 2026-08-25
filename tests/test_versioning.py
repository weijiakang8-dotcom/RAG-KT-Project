"""配置与数据版本登记测试。"""

from __future__ import annotations

import pytest

from auraderm.data.versioning import (
    DatasetManifest,
    DataVersionConflict,
    ManifestFile,
    load_versions,
    register_dataset,
    sha256_file,
)


def test_settings_paths_under_tmp_root(tmp_settings):
    assert str(tmp_settings.root_dir).endswith("auraderm_test_root")
    assert tmp_settings.raw_dir == tmp_settings.root_dir / "data" / "raw"
    assert tmp_settings.experiments_dir == tmp_settings.root_dir / "experiments"


def test_register_and_conflict(tmp_settings, tmp_path):
    f = tmp_path / "a.bin"
    f.write_bytes(b"hello")
    m = DatasetManifest(
        dataset="test_ds", version="v1", license="MIT",
        files=[ManifestFile(name="a.bin", sha256=sha256_file(f), size=f.stat().st_size,
                            local_path="x/a.bin")],
    )
    assert register_dataset(m) is True
    # 幂等：相同内容再次登记成功
    assert register_dataset(m) is True
    # 冲突：不同内容拒绝
    m2 = DatasetManifest(
        dataset="test_ds", version="v1", license="MIT",
        files=[ManifestFile(name="a.bin", sha256="deadbeef", size=1, local_path="x/a.bin")],
    )
    with pytest.raises(DataVersionConflict):
        register_dataset(m2)
    # 不同版本允许
    m3 = DatasetManifest(
        dataset="test_ds", version="v2", license="MIT",
        files=[ManifestFile(name="a.bin", sha256=sha256_file(f), size=f.stat().st_size)],
    )
    assert register_dataset(m3) is True
    versions = load_versions()
    assert "test_ds" in versions and set(versions["test_ds"]) == {"v1", "v2"}


def test_sha256_file(tmp_path):
    p = tmp_path / "f.txt"
    p.write_text("auraderm")
    import hashlib

    assert sha256_file(p) == hashlib.sha256(b"auraderm").hexdigest()
