"""FastAPI 服务：健康检查、数据集/质量/指标/字典/预测/LLM/实验/审计。"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from auraderm import __version__
from auraderm.config import Settings, get_settings

logger = logging.getLogger(__name__)

_model_cache: dict[str, Any] = {}


def _latest_model_dir() -> Path | None:
    """从实验登记中找到最新的恶性风险模型（summary 含 test.auc）。"""
    s = get_settings()
    override = s.root_dir / "models" / "latest"
    if override.exists():
        return override
    runs = s.experiments_dir / "runs" / "malignancy"
    if not runs.exists():
        return None
    candidates = []
    for d in runs.iterdir():
        if (d / "best.pt").exists() and (d / "summary.json").exists():
            candidates.append(d)
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def _get_model():
    from auraderm.ml.predict import InferenceModel  # noqa: PLC0415

    if "model" in _model_cache:
        return _model_cache["model"]
    d = _latest_model_dir()
    if d is None:
        raise HTTPException(status_code=503, detail="未找到训练好的模型（先运行 auraderm train）")
    _model_cache["model"] = InferenceModel(d)
    return _model_cache["model"]


class MetricQuestion(BaseModel):
    question: str


class IssueExplain(BaseModel):
    dataset: str
    rule_id: str


@asynccontextmanager
async def lifespan(_app: FastAPI):
    s = get_settings()
    s.ensure_dirs()
    logger.info("AuraDerm API 启动（version=%s, device=%s）", __version__, s.resolved_device)
    yield
    _model_cache.clear()


def create_app(settings: Settings | None = None) -> FastAPI:
    s = settings or get_settings()
    app = FastAPI(title=s.api_title, version=__version__,
                  description="AuraDerm 医美数据治理与分析平台 API（本地优先，核心功能无需 LLM）",
                  lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=s.cors_origins,
                       allow_methods=["*"], allow_headers=["*"])

    # ---------------- 健康检查 ----------------
    @app.get("/health")
    def health() -> dict:
        from auraderm.data.versioning import load_versions  # noqa: PLC0415

        versions = load_versions()
        return {
            "status": "ok",
            "version": __version__,
            "device": s.resolved_device,
            "datasets_registered": len(versions),
            "model_ready": _latest_model_dir() is not None,
            "llm_enabled": bool(s.llm_enabled and s.llm_api_key and s.llm_base_url),
            "synthetic_present": (s.synthetic_dir / "manifest.json").exists(),
        }

    # ---------------- 数据集与版本 ----------------
    @app.get("/api/v1/datasets")
    def datasets() -> list[dict]:
        from auraderm.data.versioning import (  # noqa: PLC0415
            DatasetManifest,
            load_versions,
            verify_local,
        )

        out = []
        for ds, versions in load_versions().items():
            for ver, raw in versions.items():
                m = DatasetManifest(**raw)
                status = verify_local(m, s.raw_dir)
                ok = all(v == "ok" for v in status.values())
                out.append({
                    "dataset": ds, "version": ver, "license": m.license,
                    "files": len(m.files), "total_mb": round(m.total_size() / 1e6, 1),
                    "integrity": "ok" if ok else "partial/missing",
                    "notes": m.notes,
                })
        return out

    # ---------------- 质量报告 ----------------
    @app.get("/api/v1/quality/{dataset}/latest")
    def quality_latest(dataset: str) -> dict:
        from auraderm.governance.engine import load_quality_history  # noqa: PLC0415

        df = load_quality_history(dataset)
        if df.is_empty():
            raise HTTPException(status_code=404, detail=f"无 {dataset} 的质量报告（先运行 auraderm govern）")
        rows = df.sort("generated_at", descending=True).head(1).to_dicts()
        return {"dataset": dataset, **rows[0]}

    @app.get("/api/v1/quality/{dataset}/history")
    def quality_history(dataset: str) -> list[dict]:
        from auraderm.governance.engine import load_quality_history  # noqa: PLC0415

        df = load_quality_history(dataset).sort("generated_at")
        return df.to_dicts()

    # ---------------- 数据字典 ----------------
    @app.get("/api/v1/dictionary/{dataset}")
    def dictionary(dataset: str) -> list[dict]:
        from auraderm.data.dictionary import load_dictionary  # noqa: PLC0415

        d = load_dictionary(dataset)
        if not d:
            raise HTTPException(status_code=404, detail="字典不存在（先运行 auraderm dict）")
        return d

    # ---------------- 指标 ----------------
    @app.get("/api/v1/metrics/{module}")
    def metrics(module: str) -> dict:
        from auraderm.analytics import metrics as M  # noqa: PLC0415

        fn = {"patient": M.patient_summary, "procedure": M.procedure_summary,
              "satisfaction": M.satisfaction_summary, "conversion": M.conversion_summary,
              "monthly": M.monthly_trends, "quality": M.quality_trend}.get(module)
        if fn is None:
            raise HTTPException(status_code=404, detail=f"未知指标模块: {module}")
        return fn()

    # ---------------- 预测 ----------------
    @app.post("/api/v1/predict")
    async def predict(file: UploadFile = File(...)) -> dict:
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="空文件")
        from io import BytesIO  # noqa: PLC0415

        from PIL import Image  # noqa: PLC0415

        try:
            img = Image.open(BytesIO(content))
            img.load()
        except Exception as e:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=f"无法解析图像: {e}") from e
        model = _get_model()
        r = model.predict_one(img)
        r["input_image"] = file.filename
        return r

    # ---------------- 可解释性 ----------------
    @app.post("/api/v1/explain")
    async def explain(file: UploadFile = File(...)) -> dict:
        content = await file.read()
        from io import BytesIO  # noqa: PLC0415

        from PIL import Image  # noqa: PLC0415

        try:
            img = Image.open(BytesIO(content)).convert("RGB")
        except Exception as e:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=f"无法解析图像: {e}") from e
        model = _get_model()
        x = model._tensor(img)

        from auraderm.ml.explain import GradCAM, overlay_heatmap  # noqa: PLC0415

        cam = GradCAM(model.model, model.device)
        hm = cam.heatmap(x, target_class=1)
        import numpy as np  # noqa: PLC0415

        overlay = overlay_heatmap(np.asarray(img.resize((224, 224))), hm)
        from io import BytesIO as BIO  # noqa: PLC0415

        from PIL import Image as PILImage  # noqa: PLC0415

        buf = BIO()
        PILImage.fromarray(overlay).save(buf, format="PNG")
        import base64  # noqa: PLC0415

        return {"heatmap_png_base64": base64.b64encode(buf.getvalue()).decode(),
                "disclaimer": "热力图仅用于模型审计，不构成医学解释"}

    # ---------------- 实验登记 ----------------
    @app.get("/api/v1/experiments")
    def experiments() -> list[dict]:
        from auraderm.experiment.registry import RunRegistry  # noqa: PLC0415

        return RunRegistry().list_runs()

    # ---------------- LLM 增强（可降级） ----------------
    @app.post("/api/v1/llm/metric-question")
    def metric_question(body: MetricQuestion) -> dict:
        from auraderm.analytics import metrics as M  # noqa: PLC0415
        from auraderm.llm.client import make_client  # noqa: PLC0415

        client = make_client(s)
        all_metrics = {
            "patient": M.patient_summary(), "procedure": M.procedure_summary(),
            "satisfaction": M.satisfaction_summary(), "conversion": M.conversion_summary(),
            "monthly": M.monthly_trends(), "quality": M.quality_trend(),
        }
        return client.answer_metric_question(body.question, all_metrics)

    @app.post("/api/v1/llm/explain-issue")
    def explain_issue(body: IssueExplain) -> dict:
        from auraderm.llm.client import make_client  # noqa: PLC0415

        # 最新报告快照（data/governed/quality_reports/<dataset>_<id>.json 含完整 results）
        snap_dir = s.governed_dir / "quality_reports"
        snaps = sorted(snap_dir.glob(f"{body.dataset}_*.json")) if snap_dir.exists() else []
        if not snaps:
            raise HTTPException(status_code=404, detail="无质量报告（先运行 auraderm govern/quality）")
        import json as _json  # noqa: PLC0415

        report = _json.loads(snaps[-1].read_text(encoding="utf-8"))
        issue = next((r for r in report.get("results", []) if r.get("rule_id") == body.rule_id), None)
        if issue is None:
            raise HTTPException(status_code=404, detail=f"规则 {body.rule_id} 不在最新报告中")
        return make_client(s).explain_issue(issue, body.dataset)

    # ---------------- 审计 ----------------
    @app.get("/api/v1/audit")
    def audit() -> list[dict]:
        from auraderm.governance.audit import read_audit  # noqa: PLC0415

        return read_audit(limit=100)

    return app


app = create_app()
