"""ML 冒烟测试：合成图像上的小 CNN 训练/评估/推理闭环（CI 可跑，标记 smoke）。"""

from __future__ import annotations

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.smoke


def _make_loaders(imgs: np.ndarray, labels: np.ndarray, batch: int = 16):
    from torch.utils.data import DataLoader, TensorDataset

    x = torch.from_numpy(imgs).permute(0, 3, 1, 2).float() / 255.0
    x = torch.nn.functional.interpolate(x, size=(32, 32), mode="bilinear", align_corners=False)
    ds = TensorDataset(x, torch.from_numpy(labels).long())
    n = len(ds)
    return (DataLoader(ds, batch_size=batch, shuffle=True),
            DataLoader(ds, batch_size=batch, shuffle=False), n)


def test_small_cnn_train_and_evaluate(small_image_data):
    imgs, labels = small_image_data
    train_loader, eval_loader, n = _make_loaders(imgs, labels)
    from auraderm.ml.evaluate import bootstrap_ci, evaluate_binary, full_evaluation
    from auraderm.ml.models import SmallCNN, count_parameters
    from auraderm.ml.train import predict_probs

    torch.manual_seed(0)
    model = SmallCNN(num_classes=2)
    assert count_parameters(model) > 0
    criterion = torch.nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    device = torch.device("cpu")
    for _epoch in range(2):
        model.train()
        for x, y in train_loader:
            opt.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            opt.step()
    probs, preds = predict_probs(model, eval_loader, device, binary=True)
    m = evaluate_binary(probs, labels)
    assert m["auc"] > 0.5  # 合成数据上应高于随机
    assert "confusion_matrix" in m
    ci = bootstrap_ci(probs, labels, lambda label, p: float(np.mean((p >= 0.5) == (label == 1))), n_boot=50, seed=1)
    assert ci["ci_low"] <= ci["estimate"] <= ci["ci_high"]

    import tempfile

    with tempfile.TemporaryDirectory() as td:
        out = full_evaluation(probs, labels, out_dir=td, n_boot=50, label_names=("良性", "恶性"))
        assert out["auc"] == m["auc"]
        import os

        pngs = [f for f in os.listdir(td) if f.endswith(".png")]
        assert len(pngs) == 4  # roc_pr / calibration / confusion / thresholds


def test_inference_model_roundtrip(tmp_settings, small_image_data):
    """训练小模型 → 保存 → InferenceModel 加载 → 单条预测。"""
    imgs, labels = small_image_data
    train_loader, _, _ = _make_loaders(imgs, labels)
    from auraderm.ml.models import SmallCNN
    from auraderm.ml.predict import DISCLAIMER, InferenceModel

    torch.manual_seed(0)
    model = SmallCNN(num_classes=2)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    criterion = torch.nn.CrossEntropyLoss()
    for _ in range(2):
        for x, y in train_loader:
            opt.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            opt.step()
    run_dir = tmp_settings.experiments_dir / "runs" / "test_task" / "run-1"
    run_dir.mkdir(parents=True)
    import json

    cfg = {"model_name": "small_cnn", "binary": True, "data_version": "synthetic-test"}
    torch.save({"state_dict": model.state_dict(), "config": cfg}, run_dir / "best.pt")
    (run_dir / "config.json").write_text(json.dumps(cfg, ensure_ascii=False))

    inf = InferenceModel(run_dir, device="cpu")
    from PIL import Image

    img = Image.fromarray(imgs[0])
    r = inf.predict_one(img)
    assert 0.0 <= r["probability"] <= 1.0
    assert r["risk_level"] in {"low", "medium", "high"}
    assert "disclaimer" in r and DISCLAIMER.startswith("本预测")
