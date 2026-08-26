"""业务预测任务（合成数据演示）：咨询转化预测。

**重要定位（synthetic demonstration）**：
- 训练/评估数据为 Aura Clinic 合成数据，`synthetic=true`；
- 本模型的**价值是验证平台的端到端数据处理、特征构建、训练、推理与展示能力**，
  不证明任何真实机构预测效果；指标不得作为真实业务结论；
- 真实数据缺口说明见 docs/product_requirements.md（无公开可下载的医美机构
  运营/转化/复诊患者级数据）。

任务定义：基于咨询/客户特征预测"咨询是否转化"（converted）。
特征：客户（年龄组/性别/渠道/同意状态）、咨询（类型/部位/需求标签/风险标记）、
预约（到诊状态）等治理后事实层的可用字段。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from auraderm.config import get_settings
from auraderm.experiment.registry import RunRegistry

logger = logging.getLogger(__name__)

MODEL_NAME = "xgb_conversion_demo"
FEATURE_VERSION = "1.0.0"


def build_features(governed_dir: Path) -> pd.DataFrame:
    """从治理后事实层构建特征矩阵（确定性）。

    返回 DataFrame：consultation_id（行 id）、target（converted）、特征列。
    """
    c = governed_dir / "customers.parquet"
    a = governed_dir / "appointments.parquet"
    k = governed_dir / "consultations.parquet"
    t = governed_dir / "treatments.parquet"
    missing = [p.name for p in (c, a, k, t) if not p.exists()]
    if missing:
        raise FileNotFoundError(f"缺少治理后事实层: {missing}（先运行 auraderm govern）")

    customers = pd.read_parquet(c)
    appointments = pd.read_parquet(a)
    consults = pd.read_parquet(k)
    treats = pd.read_parquet(t)

    # 目标：converted（布尔，可能含 NULL → 剔除）
    df = consults.copy()
    df["target"] = df["converted"].astype("boolean").astype("Int64")
    df = df[df["target"].notna()].copy()
    df["target"] = df["target"].astype(int)

    # 客户特征
    cust_feat = customers[["customer_id", "age_group", "gender", "source_channel", "consent_status"]].copy()
    # 预约特征：客户历史到诊/爽约次数
    ap = appointments.copy()
    ap["is_arrived"] = (ap["status"] == "arrived").astype(int)
    ap["is_noshow"] = (ap["status"] == "noshow").astype(int)
    ap_agg = ap.groupby("customer_id").agg(
        n_appointments=("appointment_id", "count"),
        n_arrived=("is_arrived", "sum"),
        n_noshow=("is_noshow", "sum"),
    ).reset_index()
    # 治疗特征：客户历史治疗数
    treat_agg = treats.groupby("customer_id").size().rename("n_treatments").reset_index()

    df = df.merge(cust_feat, on="customer_id", how="left")
    df = df.merge(ap_agg, on="customer_id", how="left")
    df = df.merge(treat_agg, on="customer_id", how="left")
    for col in ["n_appointments", "n_arrived", "n_noshow", "n_treatments"]:
        df[col] = df[col].fillna(0).astype(int)

    # 派生特征
    df["arrival_ratio"] = (df["n_arrived"] / (df["n_appointments"] + 1)).round(4)
    df["noshow_ratio"] = (df["n_noshow"] / (df["n_appointments"] + 1)).round(4)
    df["has_risk_flag"] = df["risk_flags"].notna().astype(int)
    df["n_need_tags"] = df["need_tags"].fillna("").str.split(",").apply(len)

    return df


def train_conversion_model(seed: int = 42, out_dir: Path | None = None) -> dict:
    """训练转化预测模型（XGBoost，时间切分：consult_date 前 80% 训练 / 后 20% 测试）。"""
    s = get_settings()
    df = build_features(s.synthetic_dir / "governed")
    df["consult_date"] = pd.to_datetime(df["consult_date"], errors="coerce")
    df = df[df["consult_date"].notna()].sort_values("consult_date").reset_index(drop=True)

    split_at = int(len(df) * 0.8)
    tr, te = df.iloc[:split_at], df.iloc[split_at:]

    feat_cols = [
        "age_group", "gender", "source_channel", "consent_status", "consult_type", "focus_area",
        "n_appointments", "n_arrived", "n_noshow", "n_treatments",
        "arrival_ratio", "noshow_ratio", "has_risk_flag", "n_need_tags",
    ]
    X_tr, y_tr = tr[feat_cols], tr["target"].values
    X_te, y_te = te[feat_cols], te["target"].values

    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    cat_cols = ["age_group", "gender", "source_channel", "consent_status", "consult_type", "focus_area"]
    num_cols = [c for c in feat_cols if c not in cat_cols]
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])
    import xgboost as xgb  # noqa: PLC0415

    X_tr_p = pre.fit_transform(X_tr)
    X_te_p = pre.transform(X_te)
    clf = xgb.XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05,
                            subsample=0.8, colsample_bytree=0.8,
                            scale_pos_weight=(y_tr == 0).sum() / max(1, (y_tr == 1).sum()),
                            random_state=seed, n_jobs=1, eval_metric="auc")
    clf.fit(X_tr_p, y_tr)
    probs = clf.predict_proba(X_te_p)[:, 1]

    from auraderm.ml.evaluate import bootstrap_ci, evaluate_binary  # noqa: PLC0415

    m = evaluate_binary(probs, y_te)
    m["auc_ci"] = bootstrap_ci(probs, y_te, roc_auc_score, seed=seed)
    m.update({
        "model": MODEL_NAME,
        "feature_version": FEATURE_VERSION,
        "data": "synthetic.aura_clinic",
        "synthetic": True,
        "split": {"method": "time-based (consult_date 80/20)", "n_train": int(len(tr)), "n_test": int(len(te))},
    })
    fnames = [str(x) for x in pre.get_feature_names_out()]
    m["feature_importance"] = [
        {"feature": f, "gain": round(float(g), 4)}
        for f, g in sorted(zip(fnames, clf.feature_importances_.tolist(), strict=False),
                           key=lambda z: -z[1])[:12]
    ]

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "model.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
        np.save(out_dir / "test_probs.npy", probs)
        np.save(out_dir / "test_labels.npy", y_te)
        te[["consultation_id", "target"]].assign(probability=probs).to_csv(
            out_dir / "test_predictions.csv", index=False)
        # 保存可复用的推理管线（joblib）
        import joblib  # noqa: PLC0415

        joblib.dump({"pre": pre, "clf": clf, "feat_cols": feat_cols, "seed": seed},
                    out_dir / "pipeline.joblib")
    logger.info("转化预测模型完成: AUC=%.4f (synthetic demo)", m.get("auc", -1))
    return m


class ConversionPredictor:
    """转化预测推理封装（合成演示）。"""

    def __init__(self, model_dir: Path) -> None:
        import joblib  # noqa: PLC0415

        self.model_dir = Path(model_dir)
        bundle = joblib.load(self.model_dir / "pipeline.joblib")
        self.pre, self.clf = bundle["pre"], bundle["clf"]
        self.feat_cols = bundle["feat_cols"]
        self.meta = json.loads((self.model_dir / "model.json").read_text(encoding="utf-8"))

    def predict_record(self, record: dict) -> dict:
        """单条推理：输入 canonical 咨询/客户字段，输出转化概率与档位。"""
        df = pd.DataFrame([{k: record.get(k) for k in self.feat_cols}])
        for col in ["n_appointments", "n_arrived", "n_noshow", "n_treatments"]:
            df[col] = int(df[col].fillna(0).iloc[0])
        df["arrival_ratio"] = (df["n_arrived"] / (df["n_appointments"] + 1)).round(4)
        df["noshow_ratio"] = (df["n_noshow"] / (df["n_appointments"] + 1)).round(4)
        df["has_risk_flag"] = 1 if record.get("risk_flags") else 0
        df["n_need_tags"] = len(str(record.get("need_tags", "")).split(",")) if record.get("need_tags") else 0
        p = float(self.clf.predict_proba(self.pre.transform(df[self.feat_cols]))[0, 1])
        band = "high" if p >= 0.6 else ("medium" if p >= 0.35 else "low")
        return {
            "probability": round(p, 4),
            "risk_level": band,
            "label": "likely_converted" if p >= 0.5 else "likely_not_converted",
            "model": self.meta.get("model", MODEL_NAME),
            "feature_version": self.meta.get("feature_version"),
            "data": "synthetic.aura_clinic",
            "synthetic": True,
            "suggestion": ("优先人工跟进（高转化倾向）" if band == "high"
                           else "常规跟进" if band == "medium" else "低优先跟进"),
            "disclaimer": "本预测基于合成演示数据训练，仅用于平台流程演示，"
                          "不代表真实机构转化效果，不构成任何商业或医疗决策依据。",
        }

    def predict_batch(self, records: list[dict]) -> list[dict]:
        return [self.predict_record(r) for r in records]


def train_and_register(seed: int = 42) -> dict:
    """训练并登记实验（task=conversion_demo，synthetic 标记）。"""
    reg = RunRegistry()
    run_id = reg.start(MODEL_NAME, {"seed": seed, "model": MODEL_NAME, "feature_version": FEATURE_VERSION,
                                    "data": "synthetic.aura_clinic"},
                       data_versions={"synthetic.aura_clinic": "2.0.0"})
    run_dir = reg.run_dir(MODEL_NAME, run_id)
    m = train_conversion_model(seed=seed, out_dir=run_dir)
    reg.artifact(MODEL_NAME, run_id, run_dir / "model.json")
    reg.artifact(MODEL_NAME, run_id, run_dir / "pipeline.joblib")
    reg.finalize(MODEL_NAME, run_id, m)
    return {**m, "run_id": run_id}
