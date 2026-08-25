"""通用工具：matplotlib 中文字体配置（缺失时静默回退，不报错）。"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_CJK_FONTS = [
    "/System/Library/Fonts/PingFang.ttc",          # macOS
    "/System/Library/Fonts/STHeiti Light.ttc",     # macOS
    "/System/Library/Fonts/Hiragino Sans GB.ttc",  # macOS
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",  # Linux
    "C:/Windows/Fonts/msyh.ttc",                   # Windows
]


def setup_cjk_font() -> bool:
    """尝试注册系统中文字体；成功返回 True，失败返回 False（图表用英文兜底）。"""
    try:
        from matplotlib import font_manager  # noqa: PLC0415

        registered = False
        for path in _CJK_FONTS:
            try:
                import os  # noqa: PLC0415

                if os.path.exists(path):
                    font_manager.fontManager.addfont(path)
                    registered = True
                    break
            except Exception:  # noqa: BLE001
                continue
        if registered:
            import matplotlib.pyplot as plt  # noqa: PLC0415

            plt.rcParams["font.sans-serif"] = ["PingFang SC", "Hiragino Sans GB",
                                               "Noto Sans CJK SC", "Microsoft YaHei", "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
        return registered
    except Exception:  # noqa: BLE001
        return False
