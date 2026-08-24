"""Experiment protocol: seeds, val selection, single test eval, JSON/CSV output."""

from __future__ import annotations

import csv
import json

from rag_kt.experiment import RunConfig, run_experiment, run_seed, set_global_seed


def test_set_global_seed_is_deterministic():
    import torch

    set_global_seed(123)
    a = torch.randn(4)
    set_global_seed(123)
    b = torch.randn(4)
    assert torch.equal(a, b)


def test_run_seed_protocol_fields(synthetic_assist_csv, tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_KT_DATA_DIR", str(synthetic_assist_csv))
    monkeypatch.chdir(tmp_path)

    result = run_seed(
        RunConfig(
            model_name="dkt",
            seed=7,
            quick=True,
            device="cpu",
            results_root="experiments/results",
            checkpoint_root="experiments/checkpoints",
        )
    )
    assert result["best_epoch"] == 1
    assert result["seed"] == 7
    assert set(result["test"]) == {"auc", "loss", "num_predictions", "cold_start"}
    assert set(result["test"]["cold_start"]) == {
        "p0",
        "p1_5",
        "p6_10",
        "p11_20",
        "p21_50",
        "p51_plus",
    }
    assert result["dataset_sha256"]
    assert result["config_hash"]
    assert result["n_train_users"] + result["n_val_users"] + result["n_test_users"] == 24

    run_file = (
        tmp_path
        / "experiments"
        / "results"
        / "ASSIST2009"
        / "dkt"
        / "quick"
        / "ratio_1"
        / "run_seed_7.json"
    )
    assert run_file.exists()
    assert json.loads(run_file.read_text())["seed"] == 7


def test_run_experiment_multi_seed_writes_csv(synthetic_assist_csv, tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_KT_DATA_DIR", str(synthetic_assist_csv))
    monkeypatch.chdir(tmp_path)

    outcome = run_experiment(
        RunConfig(model_name="dkt", quick=False, epochs=1, device="cpu"),
        seeds=[1, 2],
    )
    assert len(outcome["runs"]) == 2
    summary = csv.DictReader(open(outcome["summary_csv"]))
    rows = list(summary)
    assert [r["seed"] for r in rows] == ["1", "2"]
    agg = list(csv.DictReader(open(outcome["aggregate_csv"])))
    assert {r["metric"] for r in agg} == {"test_auc", "test_loss"}
    assert agg[0]["n_seeds"] == "2"
