"""Training entry point used by the ``rag-kt train`` CLI command.

The heavy lifting lives in :mod:`rag_kt.experiment`; this module only translates
CLI arguments into a :class:`~rag_kt.experiment.RunConfig` and runs the
multi-seed experiment protocol.
"""

from __future__ import annotations

from pathlib import Path

from rag_kt.experiment import RunConfig, run_experiment


def main(
    model_name: str = "dkt",
    dataset_name: str = "ASSIST2009",
    data_ratio: float = 1.0,
    quick: bool = False,
    max_users: int | None = None,
    config_path: str | Path | None = None,
    seeds: list[int] | None = None,
    epochs: int | None = None,
    device: str = "auto",
    results_root: str = "experiments/results",
) -> int:
    """Run the experiment protocol and return 0 on success."""

    cfg = RunConfig(
        dataset_name=dataset_name,
        model_name=model_name,
        data_ratio=data_ratio,
        quick=quick,
        max_users=max_users,
        config_path=config_path,
        epochs=epochs,
        device=device,
        results_root=results_root,
    )
    run_experiment(cfg, seeds=seeds)
    return 0


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Trustworthy RAG-KT experiment protocol"
    )
    parser.add_argument(
        "--model_name", default="dkt", choices=["dkt", "rag_dkt"]
    )
    parser.add_argument(
        "--dataset_name", default="ASSIST2009", choices=["ASSIST2009"]
    )
    parser.add_argument("--data_ratio", type=float, default=1.0)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--max-users", type=int, default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--results-root", default="experiments/results")
    args = parser.parse_args()
    raise SystemExit(
        main(
            model_name=args.model_name,
            dataset_name=args.dataset_name,
            data_ratio=args.data_ratio,
            quick=args.quick,
            max_users=args.max_users,
            config_path=args.config,
            seeds=args.seeds,
            epochs=args.epochs,
            device=args.device,
            results_root=args.results_root,
        )
    )
