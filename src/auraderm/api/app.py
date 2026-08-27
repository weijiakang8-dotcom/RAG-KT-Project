"""FastAPI 服务：健康检查、数据集/schema/字典/治理/分析/预测/解释/模型/LLM/审计。"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from auraderm import __version__
from auraderm.config import Settings, get_settings

logger = logging.getLogger(__name__)


def _count_rows(p: Path) -> int:
    """估算行数：csv/parquet 读行数；npz 返回 0（体积字段）。"""
    if not p.exists():
        return 0
    try:
        if p.suffix == ".parquet":
            import pyarrow.parquet as pq  # noqa: PLC0415

            return pq.ParquetFile(p).metadata.num_rows
        if p.suffix == ".csv":
            return sum(1 for _ in open(p, encoding="utf-8")) - 1
    except Exception:  # noqa: BLE001
        return 0
    return 0

_model_cache: dict[str, Any] = {}
_metric_cache: dict[str, tuple[float, Any]] = {}


def clear_metric_cache() -> None:
    """清空指标 TTL 缓存（测试与治理后强制刷新用）。"""
    _metric_cache.clear()


def _cached(key: str, fn, ttl: float = 30.0) -> Any:
    import time as _time  # noqa: PLC0415

    now = _time.time()
    hit = _metric_cache.get(key)
    if hit and now - hit[0] < ttl:
        return hit[1]
    val = fn()
    _metric_cache[key] = (now, val)
    return val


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


class QualityRunRequest(BaseModel):
    entity: str = "customers"
    rule_set: str = "clinic_canonical"
    phase: str = "before"  # before / after


class PredictRecordRequest(BaseModel):
    record: dict


class AgentRequest(BaseModel):
    input: str
    session_id: str = "demo"


class RagAskRequest(BaseModel):
    question: str
    top_k: int = 4
    use_llm: bool = True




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
    # gzip：静态资源与 API 响应压缩（前端 bundle 2.1MB → ~500KB）
    from fastapi.middleware.gzip import GZipMiddleware  # noqa: PLC0415

    app.add_middleware(GZipMiddleware, minimum_size=500)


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
            "appointments": M.appointments_summary(),
            "patient": M.customer_summary(), "procedure": M.treatments_summary(),
            "satisfaction": M.followups_summary(), "conversion": M.conversion_summary(),
            "monthly": M.monthly_trends(), "quality": M.quality_trend(),
            "lifecycle": M.customer_lifecycle(),
        }
        return client.answer_metric_question(body.question, all_metrics)

    @app.post("/api/v1/llm/stream")
    def llm_stream(body: MetricQuestion):
        """流式指标问答（SSE）：data: {"chunk"|"meta"|"done"}。"""
        from starlette.responses import StreamingResponse  # noqa: PLC0415

        def gen():
            from auraderm.analytics import metrics as M2  # noqa: PLC0415
            from auraderm.llm.client import make_client  # noqa: PLC0415

            client = make_client(s)
            all_metrics = {
                "appointments": M2.appointments_summary(),
                "patient": M2.customer_summary(), "procedure": M2.treatments_summary(),
                "satisfaction": M2.followups_summary(), "conversion": M2.conversion_summary(),
                "monthly": M2.monthly_trends(), "quality": M2.quality_trend(),
                "lifecycle": M2.customer_lifecycle(),
            }
            for chunk, meta in client.answer_metric_question_stream(body.question, all_metrics):
                if meta is not None:
                    yield f"data: {json.dumps({'meta': meta}, ensure_ascii=False)}\n\n"
                elif chunk:
                    yield f"data: {json.dumps({'chunk': chunk}, ensure_ascii=False)}\n\n"
            yield "data: {\"done\": true}\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    @app.post("/api/quality/fix")
    def api_quality_fix() -> dict:
        """执行一键修复（确定性标准化），返回修复后的各实体体检结果。"""
        import polars as pl  # noqa: PLC0415

        from auraderm.governance.engine import QualityEngine  # noqa: PLC0415
        from auraderm.governance.fixes import run_standardization  # noqa: PLC0415

        fixed = run_standardization()
        tables = {name: pl.read_parquet(p) for name, p in fixed.items()}
        results = {}
        for name in CANONICAL_ENTITIES:
            if name in tables:
                report = QualityEngine("clinic_canonical").run(
                    tables[name], f"{name}(修复后)", tables=tables, entity=name, phase="after")
                results[name] = {"score": report.score, "status": report.status,
                                 "summary": report.summary}
        return {"fixed_tables": list(fixed.keys()), "after": results}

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

    # ---------------- 真实数据接入（用户上传） ----------------
    @app.post("/api/ingest/preview")
    async def api_ingest_preview(file: UploadFile = File(...),
                                 entity: str = "customers") -> dict:
        """上传文件 → 解析 + schema 推断 + 自动映射建议（不落盘）。"""
        from auraderm.ingest.service import (
            ENTITY_CN,
            infer_schema,
            parse_upload,
            suggest_mapping,
        )

        if entity not in ENTITY_CN:
            raise HTTPException(status_code=400, detail=f"entity 必须是 {list(ENTITY_CN)}")
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="空文件")
        tmp = s.uploads_dir / ".preview" / file.filename
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_bytes(content)
        try:
            df = parse_upload(tmp)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=f"文件解析失败: {e}") from e
        finally:
            tmp.unlink(missing_ok=True)
        mapping, unmapped = suggest_mapping(df, entity)
        return {
            "filename": file.filename,
            "entity": entity,
            "entity_cn": ENTITY_CN[entity],
            "rows": len(df),
            "columns": list(df.columns),
            "schema": infer_schema(df),
            "suggested_mapping": mapping,
            "unmapped_columns": unmapped,
            "note": "上传数据仅保存在本地，不进入 git、不发送任何外部服务；建议上传前脱敏。",
        }

    @app.post("/api/ingest/confirm")
    async def api_ingest_confirm(file: UploadFile = File(...),
                                 entity: str = Form("customers"),
                                 dataset_name: str = Form(""),
                                 mapping_json: str = Form("")) -> dict:
        """确认映射并落盘接入（source=user.uploaded）。"""
        from auraderm.ingest.service import ingest_file

        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="空文件")
        tmp = s.uploads_dir / ".preview" / file.filename
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_bytes(content)
        try:
            mapping = json.loads(mapping_json) if mapping_json else {}
            r = ingest_file(tmp, entity, mapping=mapping or None,
                            dataset_name=dataset_name or None)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        finally:
            tmp.unlink(missing_ok=True)
        return r.to_dict()

    @app.get("/api/ingest/datasets")
    def api_ingest_datasets() -> list[dict]:
        from auraderm.ingest.service import list_uploads  # noqa: PLC0415

        return list_uploads()

    # =====================================================================
    # 平台 API v2（/api/...）：数据集/schema/治理/分析/预测/解释/模型卡
    # =====================================================================

    CANONICAL_ENTITIES = ["customers", "appointments", "consultations", "treatments", "follow_ups"]

    # ---------------- 数据集 ----------------
    @app.get("/api/datasets")
    def api_datasets() -> list[dict]:
        from auraderm.canonical.model import ENTITIES  # noqa: PLC0415

        s = get_settings()
        out = []
        for name in CANONICAL_ENTITIES + ["staff", "daily_operations"]:
            raw = s.synthetic_dir / "raw" / f"{name}.csv"
            gov = s.synthetic_dir / "governed" / f"{name}.parquet"
            out.append({
                "dataset_id": name,
                "name": name,
                "nature": "synthetic.aura_clinic" if raw.exists() or gov.exists() else "unavailable",
                "synthetic": True,
                "schema_version": "2.0.0",
                "rows_raw": _count_rows(raw) if raw.exists() else 0,
                "rows_governed": _count_rows(gov) if gov.exists() else 0,
                "columns": ENTITIES.get(name).columns if name in ENTITIES else [],
            })
        out.append({
            "dataset_id": "dermamnist_c",
            "name": "DermaMNIST-C（修正版）",
            "nature": "real.public",
            "synthetic": False,
            "schema_version": "2024-06-11",
            "rows_raw": _count_rows(s.raw_dir / "dermamnist_c" / "dermamnist_corrected_28.npz"),
            "columns": [],
        })
        return out

    @app.get("/api/datasets/{dataset_id}/schema")
    def api_dataset_schema(dataset_id: str) -> dict:
        from auraderm.canonical.model import get_entity, schema_dict  # noqa: PLC0415

        if dataset_id in CANONICAL_ENTITIES:
            e = get_entity(dataset_id)
            return {"dataset_id": dataset_id, "schema_version": "2.0.0", "entity": e.to_dict()}
        if dataset_id == "schema":
            return schema_dict()
        raise HTTPException(status_code=404, detail=f"未知数据集: {dataset_id}")

    @app.get("/api/datasets/{dataset_id}/dictionary")
    def api_dataset_dictionary(dataset_id: str) -> list[dict]:
        from auraderm.data.dictionary import load_dictionary  # noqa: PLC0415

        name = {"customers": "customers", "appointments": "appointments",
                "consultations": "consultations", "treatments": "treatments",
                "follow_ups": "follow_ups"}.get(dataset_id)
        d = load_dictionary(name) if name else []
        if not d:
            # 按 canonical schema 生成字典（列级）
            from auraderm.canonical.model import get_entity  # noqa: PLC0415

            e = get_entity(dataset_id)
            return [{"column": c.name, "dtype": c.dtype, "required": c.required,
                     "pk": c.pk, "fk": c.fk, "enum": c.enum, "mask": c.mask} for c in e.columns]
        return d

    # ---------------- 治理 ----------------
    @app.post("/api/quality/run")
    def api_quality_run(body: QualityRunRequest) -> dict:
        import polars as pl  # noqa: PLC0415

        from auraderm.governance.engine import QualityEngine  # noqa: PLC0415

        if body.entity not in CANONICAL_ENTITIES:
            raise HTTPException(status_code=400, detail=f"entity 必须是 {CANONICAL_ENTITIES}")
        s = get_settings()
        base = s.synthetic_dir / ("governed" if body.phase == "after" else "raw")
        p = base / (f"{body.entity}.parquet" if body.phase == "after" else f"{body.entity}.csv")
        if not p.exists():
            raise HTTPException(status_code=404, detail=f"数据不存在: {p}（先 auraderm synth/govern）")
        df = pl.read_parquet(p) if body.phase == "after" else pl.read_csv(p)
        tables: dict[str, pl.DataFrame] = {}
        for name in CANONICAL_ENTITIES:
            tp = base / f"{name}.csv"
            tp2 = base / f"{name}.parquet"
            if tp.exists():
                tables[name] = pl.read_csv(tp)
            elif tp2.exists():
                tables[name] = pl.read_parquet(tp2)
        if (s.synthetic_dir / "raw" / "staff.csv").exists():
            tables["staff"] = pl.read_csv(s.synthetic_dir / "raw" / "staff.csv")
        report = QualityEngine(rule_set=body.rule_set).run(
            df, f"{body.entity}({body.phase})", tables=tables, entity=body.entity, phase=body.phase)
        return report.to_dict()

    @app.get("/api/quality/{run_id}")
    def api_quality_run_get(run_id: str) -> dict:
        from auraderm.governance.engine import get_quality_run  # noqa: PLC0415

        try:
            return get_quality_run(run_id)
        except FileNotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e)) from e

    @app.get("/api/quality/{run_id}/issues")
    def api_quality_issues(run_id: str) -> list[dict]:
        from auraderm.governance.engine import get_quality_run  # noqa: PLC0415

        try:
            run = get_quality_run(run_id)
        except FileNotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e)) from e
        return [r for r in run.get("results", []) if r["status"] != "passed"]

    @app.get("/api/quality/{run_id}/report")
    def api_quality_report(run_id: str) -> dict:
        from auraderm.governance.engine import QualityReport, get_quality_run  # noqa: PLC0415

        try:
            run = get_quality_run(run_id)
        except FileNotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e)) from e
        report = QualityReport(**{k: v for k, v in run.items()
                                  if k in QualityReport.__dataclass_fields__})
        return {"run_id": run_id, "markdown": report.to_markdown()}

    # ---------------- 分析 ----------------
    @app.get("/api/analytics/overview")
    def api_analytics_overview() -> dict:
        from auraderm.analytics import metrics as M  # noqa: PLC0415

        return _cached("api_analytics_overview", lambda: M.overview())

    @app.get("/api/analytics/appointments")
    def api_analytics_appointments() -> dict:
        from auraderm.analytics import metrics as M  # noqa: PLC0415

        return _cached("api_analytics_appointments", lambda: M.appointments_summary())

    @app.get("/api/analytics/treatments")
    def api_analytics_treatments() -> dict:
        from auraderm.analytics import metrics as M  # noqa: PLC0415

        return _cached("api_analytics_treatments", lambda: M.treatments_summary())

    @app.get("/api/analytics/followups")
    def api_analytics_followups() -> dict:
        from auraderm.analytics import metrics as M  # noqa: PLC0415

        return _cached("api_analytics_followups", lambda: M.followups_summary())

    @app.get("/api/analytics/customers")
    def api_analytics_customers() -> dict:
        from auraderm.analytics import metrics as M  # noqa: PLC0415

        return _cached("api_analytics_customers", lambda: M.customer_summary())

    @app.get("/api/analytics/lifecycle")
    def api_analytics_lifecycle() -> dict:
        from auraderm.analytics import metrics as M  # noqa: PLC0415

        return _cached("api_analytics_lifecycle", lambda: M.customer_lifecycle())

    @app.get("/api/analytics/conversion")
    def api_analytics_conversion() -> dict:
        from auraderm.analytics import metrics as M  # noqa: PLC0415

        return _cached("api_analytics_conversion", lambda: M.conversion_summary())

    @app.get("/api/analytics/monthly")
    def api_analytics_monthly() -> dict:
        from auraderm.analytics import metrics as M  # noqa: PLC0415

        return _cached("api_analytics_monthly", lambda: M.monthly_trends())

    @app.get("/api/analytics/quality")
    def api_analytics_quality() -> dict:
        from auraderm.analytics import metrics as M  # noqa: PLC0415

        return _cached("api_analytics_quality", lambda: M.quality_trend())

    # ---------------- 预测 ----------------
    def _save_prediction(kind: str, payload: dict) -> dict:
        """预测记录落盘（append-only jsonl），返回带 prediction_id 的记录。"""
        import time as _time  # noqa: PLC0415


        pred_id = f"{kind}-{int(_time.time()*1000)}"
        record_entry = {"prediction_id": pred_id, "kind": kind,
                        "ts": _time.strftime("%Y-%m-%dT%H:%M:%S"), **payload}
        p = s.governed_dir / "predictions.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record_entry, ensure_ascii=False) + "\n")
        return record_entry

    @app.post("/api/predict/image")
    async def api_predict_image(file: UploadFile = File(...)) -> dict:
        from io import BytesIO  # noqa: PLC0415

        from PIL import Image  # noqa: PLC0415

        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="空文件")
        try:
            img = Image.open(BytesIO(content))
            img.load()
        except Exception as e:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=f"无法解析图像: {e}") from e
        model = _get_model()
        r = model.predict_one(img)
        # 保存输入图像副本（供 explanations 重新生成 Grad-CAM）
        img_dir = s.uploads_dir / "predictions"
        img_dir.mkdir(parents=True, exist_ok=True)
        pred = _save_prediction("image", {"model_id": r["model_id"], "probability": r["probability"],
                                          "label": r["label"], "risk_level": r["risk_level"],
                                          "input_file": file.filename})
        img_path = img_dir / f"{pred['prediction_id']}.png"
        img.convert("RGB").save(img_path)
        return {**pred, **{k: v for k, v in r.items() if k != "model_id"}}

    @app.post("/api/predict/record")
    def api_predict_record(body: PredictRecordRequest) -> dict:
        from auraderm.experiment.registry import RunRegistry  # noqa: PLC0415
        from auraderm.ml.business import ConversionPredictor  # noqa: PLC0415

        runs = RunRegistry().list_runs("xgb_conversion_demo")
        if not runs:
            raise HTTPException(status_code=503, detail="无业务预测模型（先 auraderm train-conversion）")
        model_dir = s.experiments_dir / "runs" / "xgb_conversion_demo" / runs[-1]["run_id"]
        r = ConversionPredictor(model_dir).predict_record(body.record)
        return _save_prediction("record", r)

    @app.post("/api/predict/batch")
    async def api_predict_batch(files: list[UploadFile] = File(...)) -> list[dict]:
        out = []
        for f in files:
            content = await f.read()
            if not content:
                continue
            from io import BytesIO  # noqa: PLC0415

            from PIL import Image  # noqa: PLC0415

            try:
                img = Image.open(BytesIO(content))
                img.load()
                model = _get_model()
                r = model.predict_one(img)
                r["input_file"] = f.filename
                out.append(r)
            except Exception as e:  # noqa: BLE001
                out.append({"input_file": f.filename, "error": str(e)[:120]})
        return out

    # ---------------- 模型 ----------------
    @app.get("/api/models")
    def api_models() -> list[dict]:
        from auraderm.experiment.registry import RunRegistry  # noqa: PLC0415

        reg = RunRegistry()
        out = []
        for task in ["malignancy", "xgb_conversion_demo", "metadata_baseline_clean"]:
            for r in reg.list_runs(task):
                if not r["summary"]:
                    continue
                out.append({
                    "model_id": f"{task}/{r['run_id']}",
                    "task": task,
                    "run_id": r["run_id"],
                    "config": r["config"],
                    "summary": r["summary"],
                })
        return out

    def _find_model(model_id: str) -> dict:
        from auraderm.experiment.registry import RunRegistry  # noqa: PLC0415

        reg = RunRegistry()
        for task in ["malignancy", "xgb_conversion_demo", "metadata_baseline_clean"]:
            for r in reg.list_runs(task):
                if f"{task}/{r['run_id']}" == model_id:
                    return r
        raise HTTPException(status_code=404, detail=f"模型不存在: {model_id}")

    @app.get("/api/models/{model_id:path}/metrics")
    def api_model_metrics(model_id: str) -> dict:
        return _find_model(model_id).get("summary", {})

    @app.get("/api/models/{model_id:path}")
    def api_model_detail(model_id: str) -> dict:
        return _find_model(model_id)

    # ---------------- 解释与模型卡 ----------------
    @app.get("/api/explanations/{prediction_id}")
    def api_explanation(prediction_id: str) -> dict:
        import json as _json  # noqa: PLC0415

        p = s.governed_dir / "predictions.jsonl"
        if not p.exists():
            raise HTTPException(status_code=404, detail="无预测记录")
        record_entry = None
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                e = _json.loads(line)
                if e.get("prediction_id") == prediction_id:
                    record_entry = e
                    break
        if record_entry is None:
            raise HTTPException(status_code=404, detail=f"预测记录不存在: {prediction_id}")
        result = {"prediction": record_entry,
                  "disclaimer": "预测为内部风险初筛辅助，不构成诊断或治疗建议；需专业人员复核。"}
        if record_entry.get("kind") == "image":
            img_path = s.uploads_dir / "predictions" / f"{prediction_id}.png"
            if img_path.exists():
                try:
                    import base64  # noqa: PLC0415
                    from io import BytesIO  # noqa: PLC0415

                    from PIL import Image  # noqa: PLC0415

                    model = _get_model()
                    img = Image.open(img_path).convert("RGB")
                    x = model._tensor(img)

                    from auraderm.ml.explain import GradCAM, overlay_heatmap  # noqa: PLC0415

                    cam = GradCAM(model.model, model.device)
                    hm = cam.heatmap(x, target_class=1)
                    import numpy as np  # noqa: PLC0415

                    overlay = overlay_heatmap(np.asarray(img.resize((224, 224))), hm)
                    buf = BytesIO()
                    Image.fromarray(overlay).save(buf, format="PNG")
                    result["grad_cam_png_base64"] = base64.b64encode(buf.getvalue()).decode()
                except Exception as e:  # noqa: BLE001
                    result["grad_cam_error"] = str(e)[:200]
        return result

    @app.get("/api/model-card")
    def api_model_card() -> dict:
        md = (s.root_dir / "docs" / "MODEL_CARD.md")
        text = md.read_text(encoding="utf-8") if md.exists() else "模型卡缺失"
        from auraderm.ml.predict import DISCLAIMER  # noqa: PLC0415

        return {"model_card_markdown": text, "disclaimer": DISCLAIMER,
                "positioning": "皮肤镜域内验证案例；不是临床诊断系统。"}

    # ---------------- 可观测性 ----------------
    @app.get("/api/observability/traces")
    def api_observability_traces(kind: str | None = None, limit: int = 100) -> list[dict]:
        from auraderm.observability.trace import list_traces  # noqa: PLC0415

        return list_traces(kind=kind, limit=limit)

    @app.get("/api/observability/summary")
    def api_observability_summary() -> dict:
        from auraderm.observability.trace import trace_summary  # noqa: PLC0415

        return trace_summary()

    # ---------------- RAG（知识库问答） ----------------
    @app.post("/api/rag/ask")
    def api_rag_ask(body: RagAskRequest) -> dict:
        """RAG 问答：混合检索 + 引用来源（LLM 或离线模板）。"""
        from auraderm.rag.qa import ask  # noqa: PLC0415

        if not body.question.strip():
            raise HTTPException(status_code=400, detail="question 不能为空")
        return ask(body.question, top_k=body.top_k, use_llm=body.use_llm)

    @app.get("/api/rag/knowledge")
    def api_rag_knowledge() -> dict:
        """知识库统计与检索器状态。"""
        from auraderm.rag.knowledge_base import load_knowledge_base  # noqa: PLC0415

        entries = load_knowledge_base()
        return {"n_entries": len(entries),
                "by_type": {t: sum(1 for e in entries if e.get("type") == t) for t in
                            {e.get("type") for e in entries}}}

    @app.get("/api/rag/evaluate")
    def api_rag_evaluate() -> dict:
        """运行 RAG 评测（离线路径，55 题）。"""
        from auraderm.rag.evaluation import run_rag_evaluation  # noqa: PLC0415

        rep = run_rag_evaluation(out_dir=s.experiments_dir / "rag" / "eval", use_llm=False)
        return {k: v for k, v in rep.items() if k != "detail"}

    # ---------------- Agent（客户跟进） ----------------
    @app.post("/api/agent/followup")
    def api_agent_followup(body: AgentRequest) -> dict:
        """执行客户跟进 Agent（LangGraph 编排，只读白名单工具）。"""
        from auraderm.agent.core import run_followup_agent  # noqa: PLC0415

        if not body.input.strip():
            raise HTTPException(status_code=400, detail="input 不能为空")
        return run_followup_agent(body.input, body.session_id)

    @app.get("/api/agent/traces")
    def api_agent_traces() -> list[dict]:
        from auraderm.agent.core import list_traces  # noqa: PLC0415

        return list_traces()

    @app.get("/api/agent/tools")
    def api_agent_tools() -> list[dict]:
        from auraderm.agent import tools  # noqa: PLC0415

        return tools.list_tools()

    # ---------------- React 前端（web/dist，SPA） ----------------
    from fastapi.responses import FileResponse  # noqa: PLC0415
    from fastapi.staticfiles import StaticFiles  # noqa: PLC0415

    dist_candidates = [s.root_dir / "web" / "dist",
                       Path(__file__).resolve().parents[3] / "web" / "dist"]
    web_dist = next((p for p in dist_candidates if (p / "index.html").exists()), None)
    if web_dist:
        logger.info("React 前端已挂载: %s", web_dist)
        if (web_dist / "assets").exists():
            app.mount("/assets", StaticFiles(directory=web_dist / "assets"), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        def spa(full_path: str) -> Any:
            target = (web_dist / full_path) if full_path else web_dist / "index.html"
            if full_path and target.is_file():
                return FileResponse(target)
            return FileResponse(web_dist / "index.html")

    return app


app = create_app()
