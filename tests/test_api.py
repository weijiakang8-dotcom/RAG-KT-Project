"""Inference API tests: real checkpoint on synthetic data, no mocks in output."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from rag_kt.api import ApiSettings, Predictor, create_app
from rag_kt.experiment import RunConfig, run_experiment


class FakeRetriever:
    """Deterministic stand-in for the MiniLM retriever (vector dimension stays 384)."""

    id_to_text = {i: f"pedagogical text {i}" for i in range(5)}

    class encoder:
        @staticmethod
        def encode(texts):
            rng = np.random.default_rng(0)
            return rng.normal(size=(len(texts), 384)).astype(np.float32)


@pytest.fixture
def trained_synthetic(tmp_path, synthetic_assist_csv, monkeypatch):
    monkeypatch.setenv("RAG_KT_DATA_DIR", str(synthetic_assist_csv))
    monkeypatch.chdir(tmp_path)
    run_experiment(
        RunConfig(
            model_name="dkt",
            quick=False,
            epochs=1,
            device="cpu",
            results_root="experiments/results",
            checkpoint_root="experiments/checkpoints",
        ),
        seeds=[42],
    )
    return tmp_path


def _make_client(tmp_path, monkeypatch):
    monkeypatch.setattr("rag_kt.api.Knowledge_Retriever", FakeRetriever)
    app = create_app(
        ApiSettings(
            model_name="dkt",
            seed=42,
            device="cpu",
            checkpoint_root=str(tmp_path / "experiments" / "checkpoints"),
            results_root=str(tmp_path / "experiments" / "results"),
            num_steps=5,
        )
    )
    return TestClient(app)


def test_api_endpoints(trained_synthetic, synthetic_assist_csv, monkeypatch):
    client = _make_client(trained_synthetic, monkeypatch)

    assert client.get("/health").json()["status"] == "ok"

    meta = client.get("/api/metadata").json()
    assert meta["model"] == "dkt"
    assert meta["num_users"] == 24
    assert meta["num_skills"] == 5
    assert meta["experiment"]["test"]["auc"] is not None

    users = client.get("/api/users").json()
    assert len(users) == 24

    skills = client.get("/api/skills").json()
    assert len(skills) == 5
    assert skills[0]["pedagogical_text"]

    explanation = client.get(
        "/api/predict", params={"user_id": users[0], "top_k": 2}
    ).json()
    assert explanation["num_explained_steps"] == 5
    step = explanation["steps"][0]
    assert "predicted_prob" in step and "top_skills" in step
    assert len(step["top_skills"]) == 2

    missing = client.get("/api/predict", params={"user_id": "999999"})
    assert missing.status_code == 404


def test_predictor_requires_checkpoint(tmp_path, synthetic_assist_csv, monkeypatch):
    monkeypatch.setattr("rag_kt.api.Knowledge_Retriever", FakeRetriever)
    monkeypatch.setenv("RAG_KT_DATA_DIR", str(synthetic_assist_csv))
    with pytest.raises(FileNotFoundError):
        Predictor(
            ApiSettings(
                model_name="dkt",
                device="cpu",
                checkpoint_root=str(tmp_path / "nope"),
                results_root=str(tmp_path / "nope"),
            )
        )
