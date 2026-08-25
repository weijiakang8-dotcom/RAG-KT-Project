"""pytest 全局配置：隔离的临时根目录 + 关闭 LLM + 共享 fixtures。

所有测试不依赖网络与真实数据集（真实数据实验通过 CLI 手动运行）。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

# 必须在导入任何 auraderm 模块前设置（Settings 首次实例化时读取）
_TMP_ROOT = Path("/tmp/auraderm_test_root")
_TMP_ROOT.mkdir(parents=True, exist_ok=True)
os.environ["AURADERM_ROOT_DIR"] = str(_TMP_ROOT)
os.environ["AURADERM_LLM_ENABLED"] = "false"
os.environ["AURADERM_LLM_API_KEY"] = ""
os.environ["AURADERM_LLM_BASE_URL"] = ""

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


@pytest.fixture(scope="session", autouse=True)
def _clean_tmp_root():
    import shutil

    if _TMP_ROOT.exists():
        shutil.rmtree(_TMP_ROOT)
    _TMP_ROOT.mkdir(parents=True, exist_ok=True)
    yield
    # 保留目录便于调试


@pytest.fixture()
def tmp_settings():
    from auraderm.config import get_settings

    s = get_settings()
    s.ensure_dirs()
    return s


@pytest.fixture()
def synthetic_patients_df():
    import polars as pl

    return pl.DataFrame({
        "patient_id": ["P001", "P001", "P002", "P003", "P004"],
        "patient_name": ["张三", "张三", "李四", "王五", "赵六"],
        "age": [30, 30, None, 150, 25],
        "phone": ["13812345678", "13812345678", None, "13900000000", "unknown"],
        "first_visit_date": ["2024-01-01", "2024-01-01", "2024/02/02", "2024年3月3日", "20240304"],
        "notes": ["正常", "正常", "电话 13711112222 回访", "ok@example.com", "无"],
    })


@pytest.fixture()
def small_image_data():
    """64 张 28×28 合成图像（2 类，可学习）。"""
    from auraderm.synthetic.generator import generate_synthetic_images

    imgs, labels = generate_synthetic_images(64, 28, classes=2, seed=7)
    return imgs, labels
