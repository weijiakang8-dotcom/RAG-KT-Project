"""元数据基线：仅用临床元数据（年龄/性别/部位/诊断依据）预测恶性风险。

用途：证明"影像信息不可替代"——元数据模型显著弱于图像模型，作为消融对照。
使用真实数据（DermaMNIST-C 元数据 CSV 的官方 split），与图像实验严格同源。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from auraderm.config import get_settings
from auraderm.ml.dataset import MALIGNANT_CLASSES

logger = logging.getLogger(__name__)


def run_metadata_baseline(out_dir: Path | None = None, seed: int = 42,
                          feat_cols: list[str] | None = None, variant: str = "") -> dict:
    """XGBoost 元数据基线：预测恶性风险。

    特征说明：
    - 默认 `full` 变体包含 age/sex/localization/dx_type —— 其中 dx_type（诊断依据）与标签
      存在潜在泄漏关联（病理确认流程与诊断相关），其 AUC 偏高，仅作"最坏情况"参考；
    - `clean` 变体只用 age/sex/localization —— 无泄漏的干净对照。
    """
    s = get_settings()
    meta_path = s.raw_dir / "dermamnist_c" / "combined_metadata_corrected.csv"
    if not meta_path.exists():
        raise FileNotFoundError("缺少 DermaMNIST-C 元数据，请先运行 auraderm download")
    df = pd.read_csv(meta_path)
    df["target"] = df["dx"].map(lambda x: 1 if x in MALIGNANT_CLASSES else 0)
    if feat_cols is None:
        feat_cols = ["age", "sex", "localization", "dx_type"] if variant != "clean" \
            else ["age", "sex", "localization"]
    cat_cols = [c for c in feat_cols if c != "age"]
    X = df[feat_cols]
    y = df["target"].values

    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), ["age"]),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])
    import xgboost as xgb  # noqa: PLC0415

    tr = df["split"] == "train"
    te = df["split"] == "test"
    X_tr = pre.fit_transform(X[tr])
    X_te = pre.transform(X[te])
    clf = xgb.XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05,
                            subsample=0.8, colsample_bytree=0.8,
                            scale_pos_weight=(y[tr] == 0).sum() / max(1, (y[tr] == 1).sum()),
                            random_state=seed, n_jobs=1, eval_metric="auc")
    clf.fit(X_tr, y[tr])
    probs_te = clf.predict_proba(X_te)[:, 1]

    from auraderm.ml.evaluate import bootstrap_ci, evaluate_binary  # noqa: PLC0415

    m = evaluate_binary(probs_te, y[te])
    m["auc_ci"] = bootstrap_ci(probs_te, y[te], roc_auc_score, seed=seed)
    m["model"] = "xgboost_metadata"
    m["variant"] = variant or ("full" if "dx_type" in feat_cols else "clean")
    m["feat_cols"] = feat_cols
    m["n_train"] = int(tr.sum())
    m["n_test"] = int(te.sum())

    # 特征重要性（gain，基于独热后的特征名）
    fnames = [str(x) for x in pre.get_feature_names_out()]
    importance = sorted(zip(fnames, clf.feature_importances_.tolist(), strict=False),
                        key=lambda z: -z[1])[:15]
    m["feature_importance"] = [{"feature": f, "gain": round(float(g), 4)} for f, g in importance]

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "metadata_baseline.json").write_text(
            json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
        np.save(out_dir / "meta_test_probs.npy", probs_te)
        np.save(out_dir / "meta_test_labels.npy", y[te])
    logger.info("元数据基线完成: AUC=%.4f (n_test=%d)", m.get("auc", -1), int(te.sum()))
    return m
