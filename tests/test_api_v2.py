"""平台 API v2 测试（/api/... 端点：数据集/schema/治理/分析/预测/模型/解释）。"""

from __future__ import annotations

import pytest

from auraderm.api.app import create_app

pytestmark = pytest.mark.smoke


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    return TestClient(create_app())


@pytest.fixture(autouse=True)
def _seed_and_govern(tmp_settings):
    """每个测试前确保合成数据/治理事实层/转换模型就绪（幂等）。"""
    from auraderm.governance.fixes import run_standardization
    from auraderm.synthetic.generator import write_clinic_dataset

    if not (tmp_settings.synthetic_dir / "governed" / "customers.parquet").exists():
        write_clinic_dataset(seed=21, n_customers=60, n_treatments=120)
        run_standardization()
    from auraderm.experiment.registry import RunRegistry  # noqa: PLC0415

    if not RunRegistry().list_runs("xgb_conversion_demo"):
        from auraderm.ml.business import train_and_register  # noqa: PLC0415

        train_and_register(seed=42)
    yield


def test_datasets_list(client):
    r = client.get("/api/datasets")
    assert r.status_code == 200
    body = r.json()
    assert any(d["dataset_id"] == "customers" and d["synthetic"] for d in body)
    assert any(d["dataset_id"] == "dermamnist_c" and not d["synthetic"] for d in body)


def test_dataset_schema(client):
    r = client.get("/api/datasets/customers/schema")
    assert r.status_code == 200
    assert r.json()["schema_version"] == "2.0.0"
    cols = {c["name"] for c in r.json()["entity"]["columns"]}
    assert "customer_id" in cols and "consent_status" in cols


def test_dataset_dictionary(client):
    r = client.get("/api/datasets/appointments/dictionary")
    assert r.status_code == 200
    assert any(c["column"] == "appointment_id" for c in r.json())


def test_quality_run_and_get(client):
    r = client.post("/api/quality/run", json={"entity": "customers",
                                              "rule_set": "clinic_canonical", "phase": "before"})
    assert r.status_code == 200
    d = r.json()
    assert "report_id" in d and "score" in d
    assert d["status"] in ("passed", "warning", "failed")
    rid = d["report_id"]
    assert client.get(f"/api/quality/{rid}").status_code == 200
    issues = client.get(f"/api/quality/{rid}/issues")
    assert issues.status_code == 200
    assert all(i["status"] != "passed" for i in issues.json())
    rep = client.get(f"/api/quality/{rid}/report")
    assert rep.status_code == 200
    assert "质量总分" in rep.json()["markdown"]
    # 404
    assert client.get("/api/quality/not-exist").status_code == 404


def test_quality_run_bad_entity(client):
    r = client.post("/api/quality/run", json={"entity": "nope", "rule_set": "clinic_canonical",
                                              "phase": "before"})
    assert r.status_code == 400


def test_analytics_endpoints(client):
    for path in ["/api/analytics/overview", "/api/analytics/appointments",
                 "/api/analytics/treatments", "/api/analytics/followups",
                 "/api/analytics/customers", "/api/analytics/lifecycle"]:
        r = client.get(path)
        assert r.status_code == 200, path
        assert r.json().get("synthetic") is True or "synthetic" in r.json()


def test_analytics_formula(client):
    """手工构造预约表验证到诊率公式（覆盖 governed 优先读取）。"""
    from auraderm.api.app import clear_metric_cache

    clear_metric_cache()
    import polars as pl

    from auraderm.config import get_settings

    s = get_settings()
    (s.synthetic_dir / "governed").mkdir(parents=True, exist_ok=True)
    pl.DataFrame({
        "appointment_id": ["A1", "A2", "A3", "A4"],
        "customer_id": ["C1", "C1", "C2", "C3"],
        "scheduled_time": ["2024-01-01 10:00"] * 4,
        "arrival_time": ["2024-01-01 10:05", "2024-01-01 10:10", None, None],
        "status": ["arrived", "arrived", "noshow", "cancelled"],
        "consultant_id": ["S1", "S1", "S1", "S1"],
        "clinic": ["滨江店"] * 4,
        "department": ["皮肤科"] * 4,
        "source": ["电话"] * 4,
    }).write_parquet(s.synthetic_dir / "governed" / "appointments.parquet")
    r = client.get("/api/analytics/appointments")
    assert r.status_code == 200
    assert r.json()["arrival_rate"] == 50.0
    assert r.json()["no_show_rate"] == 25.0


def test_predict_record_and_explanation(client):
    record = {"age_group": "26-35", "gender": "female", "source_channel": "微信",
              "consent_status": "granted", "consult_type": "初诊", "focus_area": "面部",
              "n_appointments": 2, "n_arrived": 2, "n_noshow": 0, "n_treatments": 1,
              "risk_flags": None, "need_tags": "祛斑"}
    r = client.post("/api/predict/record", json={"record": record})
    assert r.status_code == 200
    body = r.json()
    assert body["synthetic"] is True
    assert 0.0 <= body["probability"] <= 1.0
    assert "disclaimer" in body
    pid = body["prediction_id"]
    exp = client.get(f"/api/explanations/{pid}")
    assert exp.status_code == 200
    assert exp.json()["prediction"]["prediction_id"] == pid


def test_models_endpoints(client):
    r = client.get("/api/models")
    assert r.status_code == 200
    ids = [m["model_id"] for m in r.json()]
    assert any("xgb_conversion_demo" in i for i in ids)
    if ids:
        assert client.get(f"/api/models/{ids[0]}").status_code == 200
        assert client.get(f"/api/models/{ids[0]}/metrics").status_code == 200
    assert client.get("/api/models/not-exist").status_code == 404


def test_model_card(client):
    r = client.get("/api/model-card")
    assert r.status_code == 200
    assert "模型卡" in r.json()["model_card_markdown"]
    assert "不是临床诊断系统" in r.json()["positioning"]


def test_predict_image_requires_model(client):
    """模型缺失时返回 503（确定性错误码，而非 500）。"""
    from io import BytesIO

    from PIL import Image

    buf = BytesIO()
    Image.fromarray(__import__("numpy").zeros((28, 28, 3), dtype="uint8")).save(buf, format="PNG")
    r = client.post("/api/predict/image", files={"file": ("t.png", buf.getvalue(), "image/png")})
    assert r.status_code in (503, 200)
