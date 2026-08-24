"""End-to-end training smoke: real pipeline (CSV -> preprocess -> train) on
synthetic data. Intentionally not a benchmark; it only proves the pipeline runs.
"""

from __future__ import annotations

import pickle

import pytest

from rag_kt.cli import main


@pytest.mark.smoke
def test_dkt_train_quick_smoke(synthetic_assist_csv, tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_KT_DATA_DIR", str(synthetic_assist_csv))
    monkeypatch.chdir(tmp_path)

    rc = main(["train", "--model_name", "dkt", "--quick"])
    assert rc == 0

    metrics_path = tmp_path / "ckpts" / "dkt" / "ASSIST2009_100pct" / "aucs.pkl"
    assert metrics_path.exists()
    aucs = pickle.loads(metrics_path.read_bytes())
    assert len(aucs) == 1
    assert 0.0 <= aucs[0] <= 1.0
