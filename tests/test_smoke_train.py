"""End-to-end training smoke: real pipeline (CSV -> preprocess -> train) on
synthetic data. Intentionally not a benchmark; it only proves the pipeline runs.
"""

from __future__ import annotations

import json

import pytest

from rag_kt.cli import main


@pytest.mark.smoke
def test_dkt_train_quick_smoke(synthetic_assist_csv, tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_KT_DATA_DIR", str(synthetic_assist_csv))
    monkeypatch.chdir(tmp_path)

    rc = main(["train", "--model_name", "dkt", "--quick"])
    assert rc == 0

    results_dir = tmp_path / "experiments" / "results" / "ASSIST2009" / "dkt"
    results_dir = results_dir / "ratio_1"
    run_files = sorted(results_dir.glob("run_seed_*.json"))
    assert len(run_files) == 1
    result = json.loads(run_files[0].read_text())
    assert result["quick"] is True
    assert result["best_epoch"] == 1
    assert 0.0 <= result["test"]["auc"] <= 1.0
    assert result["dataset_sha256"]
    assert result["config_hash"]
    assert (results_dir / "summary.csv").exists()
    assert (results_dir / "aggregate.csv").exists()
