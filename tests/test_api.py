"""API 测试（httpx TestClient，无需网络）。"""

from __future__ import annotations

import pytest

from auraderm.api.app import create_app

pytestmark = pytest.mark.smoke


@pytest.fixture(scope="module")
def client():
    app = create_app()
    from fastapi.testclient import TestClient

    return TestClient(app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "version" in body


def test_predict_requires_model(client, small_image_data):
    from io import BytesIO

    from PIL import Image

    img = Image.fromarray(small_image_data[0][0])
    buf = BytesIO()
    img.save(buf, format="PNG")
    r = client.post("/api/v1/predict", files={"file": ("t.png", buf.getvalue(), "image/png")})
    # 未训练模型时返回 503（确定性提示），而不是 500
    assert r.status_code in (503, 400)


def test_metrics_unknown_module(client):
    r = client.get("/api/v1/metrics/not_a_module")
    assert r.status_code == 404


def test_llm_metric_question_fallback(client):
    from auraderm.synthetic.generator import write_clinic_dataset

    write_clinic_dataset(seed=9, n_customers=30, n_treatments=50)
    r = client.post("/api/v1/llm/metric-question", json={"question": "客户总数是多少？"})
    assert r.status_code == 200
    body = r.json()
    assert body["source"] == "template"  # LLM 未启用 → 确定性模板
    assert "客户总数" in body["text"] or "客户" in body["text"]


def test_llm_explain_issue_fallback(client):
    import polars as pl

    from auraderm.governance.engine import QualityEngine

    engine = QualityEngine(rule_set="generic")
    engine.run(pl.DataFrame({"a": [1, 2]}), "llm_test_ds")
    r = client.post("/api/v1/llm/explain-issue", json={"dataset": "llm_test_ds", "rule_id": "naming_snake"})
    assert r.status_code == 200
    assert r.json()["source"] == "template"
