"""推理封装：加载 checkpoint + 配置 → 单条/批量预测（API 与 CLI 共用）。"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import torch

from auraderm.ml.models import build_model

logger = logging.getLogger(__name__)

DISCLAIMER = (
    "本预测仅为内部风险初筛辅助，不构成医学诊断或治疗建议；"
    "结果需由具备资质的专业人员复核。"
)


class InferenceModel:
    """从实验产物目录加载模型（best.pt + config.json）。"""

    def __init__(self, model_dir: Path, device: str = "") -> None:
        self.model_dir = Path(model_dir)
        ckpt = torch.load(self.model_dir / "best.pt", map_location="cpu", weights_only=False)
        self.config = ckpt.get("config", {})
        if (self.model_dir / "config.json").exists():
            self.config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.binary = bool(self.config.get("binary", True))
        num_classes = 2 if self.binary else 7
        self.model = build_model(self.config.get("model_name", "efficientnet_b0"),
                                 num_classes=num_classes, pretrained=False)
        self.model.load_state_dict(ckpt["state_dict"])
        self.device = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cpu"))
        self.model.to(self.device).eval()
        self.model_id = f"{self.model_dir.parent.name}/{self.model_dir.name}"
        logger.info("加载推理模型 %s（device=%s）", self.model_id, self.device)

    def _tensor(self, img) -> torch.Tensor:  # noqa: ANN001
        from PIL import Image  # noqa: PLC0415

        if not isinstance(img, Image.Image):
            img = Image.open(img)
        img = img.convert("RGB").resize((224, 224), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        return (t - mean) / std

    def predict_one(self, img) -> dict:  # noqa: ANN001
        """单条推理：返回概率、风险档位、模型信息与免责声明。"""
        x = self._tensor(img).to(self.device)
        with torch.no_grad():
            logits = self.model(x)
            probs = torch.softmax(logits, dim=1)[0]
        if self.binary:
            prob = float(probs[1].item())
            label = "malignant" if prob >= 0.5 else "benign"
        else:
            label = str(int(probs.argmax().item()))
            prob = float(probs.max().item())
        if prob >= 0.6:
            risk_level = "high"
        elif prob >= 0.3:
            risk_level = "medium"
        else:
            risk_level = "low"
        return {
            "probability": round(prob, 4),
            "label": label,
            "risk_level": risk_level,
            "binary": self.binary,
            "model_id": self.model_id,
            "model_version": self.config.get("data_version", "unknown"),
            "suggestion": ("建议皮肤科会诊" if risk_level == "high"
                           else "常规复核" if risk_level == "medium" else "常规流程"),
            "disclaimer": DISCLAIMER,
        }

    def predict_batch(self, images_dir: Path) -> list[dict]:
        out = []
        for p in sorted(images_dir.glob("*")):
            if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            try:
                r = self.predict_one(p)
                r["image"] = p.name
                out.append(r)
            except Exception as e:  # noqa: BLE001
                logger.warning("预测失败 %s: %s", p.name, e)
        return out
