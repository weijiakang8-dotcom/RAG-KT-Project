"""可解释性：Grad-CAM 热力图（真实模型输出）。

说明：热力图用于展示模型关注区域，是模型调试/审计辅助，不构成任何医学解释。
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class GradCAM:
    """针对特征提取器最后一个卷积层的 Grad-CAM。"""

    def __init__(self, model: torch.nn.Module, device: torch.device) -> None:
        self.model = model.eval().to(device)
        self.device = device
        self.target_layer = self._find_target_layer(model)
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        if self.target_layer is not None:
            self.target_layer.register_forward_hook(self._fwd_hook)
            self.target_layer.register_full_backward_hook(self._bwd_hook)

    def _find_target_layer(self, model: torch.nn.Module) -> torch.nn.Module | None:
        # EfficientNet: features 最后一层；ResNet: layer4；SmallCNN: features 最后一层
        if hasattr(model, "features"):
            return list(model.features.children())[-1]
        if hasattr(model, "layer4"):
            return model.layer4[-1]
        return None

    def _fwd_hook(self, _m, _i, out) -> None:  # noqa: ANN001
        self._activations = out.detach()

    def _bwd_hook(self, _m, _gi, _go) -> None:  # noqa: ANN001
        self._gradients = _go[0].detach()

    def heatmap(self, x: torch.Tensor, target_class: int | None = None) -> np.ndarray:
        """输入单样本张量（1,C,H,W，已归一化），返回 0-255 热力图（H,W）。"""
        self._activations = self._gradients = None
        x = x.to(self.device).requires_grad_(True)
        out = self.model(x)
        if target_class is None:
            target_class = int(out.argmax(dim=1).item())
        self.model.zero_grad()
        out[0, target_class].backward(retain_graph=False)
        if self._activations is None or self._gradients is None:
            return np.zeros((x.shape[2], x.shape[3]), dtype=np.float32)
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self._activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=(x.shape[2], x.shape[3]), mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam


def overlay_heatmap(image_np: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """图像（H,W,3 0-255 uint8）叠加热力图。"""
    import matplotlib.cm as cm  # noqa: PLC0415

    hm = cm.jet(heatmap)[..., :3]
    img = image_np.astype(np.float32) / 255.0
    return (255 * (alpha * hm + (1 - alpha) * img)).astype(np.uint8)


def explain_images(model: torch.nn.Module, loader, device: torch.device, out_dir: Path,
                   n_examples: int = 8, binary: bool = True) -> list[Path]:
    """对测试集前 n 个样本生成热力图（真实模型输出）。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    cam_model = GradCAM(model, device)
    paths: list[Path] = []
    for i, (xb, y) in enumerate(loader):
        if i >= n_examples:
            break
        x = xb[:1].to(device)  # 单样本（Grad-CAM 逐样本计算）
        with torch.no_grad():
            logits = model(x)
            prob = float(torch.softmax(logits, dim=1)[0, 1].item()) if binary else float(
                torch.softmax(logits, dim=1)[0].max().item())
            pred = int(logits.argmax(dim=1).item())
        # 还原 0-255 图像（逐通道标量运算，规避 torch 广播异常）
        img_t = x[0].clone().cpu()
        for c in range(3):
            img_t[c] = img_t[c] * 0.229 + 0.485
        img_t = img_t.clamp(0, 1)
        img_np = (img_t.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        hm = cam_model.heatmap(x, target_class=pred)
        overlay = overlay_heatmap(img_np, hm)
        p = out_dir / f"explain_{i:02d}_true{y[0].item()}_pred{pred}_p{prob:.2f}.png"
        from PIL import Image  # noqa: PLC0415

        Image.fromarray(overlay).save(p)
        paths.append(p)
    return paths
