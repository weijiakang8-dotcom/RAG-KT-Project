"""全局配置（pydantic-settings）。

所有路径默认相对项目根目录；可通过环境变量 `AURADERM_*` 或 `.env` 覆盖。
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# 项目根目录：src/auraderm/config.py -> 上溯三级
ROOT_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AURADERM_",
        env_file=str(ROOT_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ---- 目录 ----
    root_dir: Path = ROOT_DIR
    data_dir: Path = ROOT_DIR / "data"
    raw_dir: Path = ROOT_DIR / "data" / "raw"
    governed_dir: Path = ROOT_DIR / "data" / "governed"
    synthetic_dir: Path = ROOT_DIR / "data" / "synthetic"
    uploads_dir: Path = ROOT_DIR / "data" / "uploads"
    manifest_dir: Path = ROOT_DIR / "data" / "manifests"
    dictionary_dir: Path = ROOT_DIR / "data" / "dictionaries"
    experiments_dir: Path = ROOT_DIR / "experiments"
    models_dir: Path = ROOT_DIR / "models"

    # ---- 通用 ----
    default_seed: int = 42
    log_level: str = "INFO"

    # ---- LLM 增强（可选；无 key 时自动降级） ----
    llm_enabled: bool = False
    llm_base_url: str = ""  # 例如 https://api.deepseek.com/v1
    llm_api_key: str = ""
    llm_model: str = "deepseek-chat"
    llm_timeout_seconds: float = 30.0
    llm_max_tokens: int = 800

    # ---- 可观测性（Langfuse；未配置时本地 tracing 兜底） ----
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "http://127.0.0.1:3010"

    # ---- API ----
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    api_title: str = "AuraDerm API"
    cors_origins: list[str] = ["*"]

    # ---- ML ----
    device: str = ""  # 空 = 自动选择 (mps/cuda/cpu)

    def model_post_init(self, __context: object) -> None:
        # 目录统一派生自 root_dir（便于测试隔离：AURADERM_ROOT_DIR 指向临时目录即可）
        r = self.root_dir
        self.data_dir = r / "data"
        self.raw_dir = r / "data" / "raw"
        self.governed_dir = r / "data" / "governed"
        self.synthetic_dir = r / "data" / "synthetic"
        self.uploads_dir = r / "data" / "uploads"
        self.manifest_dir = r / "data" / "manifests"
        self.dictionary_dir = r / "data" / "dictionaries"
        self.experiments_dir = r / "experiments"
        self.models_dir = r / "models"

    def ensure_dirs(self) -> None:
        """创建全部数据/实验/模型目录（幂等）。"""
        for d in [
            self.data_dir,
            self.raw_dir,
            self.governed_dir,
            self.synthetic_dir,
            self.uploads_dir,
            self.manifest_dir,
            self.dictionary_dir,
            self.experiments_dir,
            self.models_dir,
            self.experiments_dir / "runs",
            self.experiments_dir / "results",
        ]:
            d.mkdir(parents=True, exist_ok=True)

    @property
    def resolved_device(self) -> str:
        if self.device:
            return self.device
        try:
            import torch  # noqa: PLC0415

            if torch.backends.mps.is_available():
                return "mps"
            if torch.cuda.is_available():
                return "cuda"
        except Exception:  # noqa: BLE001
            pass
        return "cpu"


def setup_logging(level: str | None = None) -> None:
    """统一日志格式：时间 级别 模块 消息。"""
    logging.basicConfig(
        level=getattr(logging, (level or Settings().log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    s = Settings()
    s.ensure_dirs()
    # 兼容：旧环境变量注入
    if not s.llm_enabled and os.environ.get("OPENAI_API_KEY"):
        s.llm_enabled = True
        s.llm_api_key = s.llm_api_key or os.environ["OPENAI_API_KEY"]
    return s
