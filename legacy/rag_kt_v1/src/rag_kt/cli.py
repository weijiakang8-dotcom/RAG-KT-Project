"""Command-line interface for RAG-KT."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from rag_kt import __version__
from rag_kt.experiment import DEFAULT_CONFIG_PATH, DEFAULT_SEEDS


def _print_info() -> None:
    from rag_kt.data_loaders.assist2009 import DATASET_DIR
    from rag_kt.retriever import DEFAULT_KB_PATH

    project_root = Path(__file__).resolve().parents[2]
    data_dir = Path(os.environ.get("RAG_KT_DATA_DIR", DATASET_DIR))
    csv_path = data_dir / "skill_builder_data.csv"
    print(f"rag-kt version   : {__version__}")
    print(f"project root     : {project_root}")
    print(f"config           : {DEFAULT_CONFIG_PATH}")
    print(f"knowledge base   : {DEFAULT_KB_PATH}")
    print(f"data dir         : {data_dir}")
    if csv_path.exists():
        print(f"dataset          : {csv_path} ({csv_path.stat().st_size / 1e6:.1f} MB)")
    else:
        print("dataset          : MISSING - run `uv run python scripts/download_data.py`")


def _cmd_train(args: argparse.Namespace) -> int:
    from rag_kt.train import main as train_main

    return train_main(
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


def _cmd_explain(args: argparse.Namespace) -> int:
    from rag_kt.explain import explain_to_json

    explanation = explain_to_json(
        model_name=args.model_name,
        seed=args.seed,
        user_id=args.user_id,
        top_k=args.top_k,
        out_path=args.out,
        data_ratio=args.data_ratio,
        device=args.device,
        num_steps=args.num_steps,
    )
    print(
        f"[OK] explained {explanation['num_explained_steps']} steps "
        f"for user {explanation['user_id']} -> {args.out}"
    )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from rag_kt.api import app

    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def _cmd_dashboard(args: argparse.Namespace) -> int:
    import subprocess
    import sys

    dashboard_path = Path(__file__).resolve().parents[2] / "app" / "dashboard.py"
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(dashboard_path),
        "--server.address",
        args.host,
        "--server.port",
        str(args.port),
    ]
    raise SystemExit(subprocess.call(cmd))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag-kt", description="RAG-KT CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("version", help="print version and exit")
    sub.add_parser("info", help="show environment and data status")

    p_train = sub.add_parser("train", help="train / evaluate a model")
    p_train.add_argument(
        "--model_name", choices=["dkt", "rag_dkt"], default="dkt"
    )
    p_train.add_argument("--dataset_name", choices=["ASSIST2009"], default="ASSIST2009")
    p_train.add_argument("--data_ratio", type=float, default=1.0)
    p_train.add_argument("--quick", action="store_true", help="1 epoch smoke run")
    p_train.add_argument(
        "--max-users",
        type=int,
        default=None,
        help="limit dataset to the first N users (for quick runs)",
    )
    p_train.add_argument("--config", type=Path, default=None)
    p_train.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help=f"seed list (default: {DEFAULT_SEEDS})",
    )
    p_train.add_argument("--epochs", type=int, default=None)
    p_train.add_argument(
        "--device", default="auto", choices=["auto", "cuda", "mps", "cpu"]
    )
    p_train.add_argument("--results-root", default="experiments/results")

    p_explain = sub.add_parser("explain", help="explain a trained checkpoint for one user")
    p_explain.add_argument("--model_name", choices=["dkt", "rag_dkt"], default="dkt")
    p_explain.add_argument("--seed", type=int, default=42)
    p_explain.add_argument("--user-id", required=True)
    p_explain.add_argument("--data-ratio", type=float, default=1.0)
    p_explain.add_argument("--top-k", type=int, default=3)
    p_explain.add_argument("--num-steps", type=int, default=None)
    p_explain.add_argument(
        "--device", default="auto", choices=["auto", "cuda", "mps", "cpu"]
    )
    p_explain.add_argument(
        "--out",
        type=Path,
        default=Path("experiments/interpretability/explanation.json"),
    )

    p_serve = sub.add_parser("serve", help="run the inference API (uvicorn)")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)

    p_dash = sub.add_parser("dashboard", help="run the Streamlit dashboard")
    p_dash.add_argument("--host", default="127.0.0.1")
    p_dash.add_argument("--port", type=int, default=8501)

    args = parser.parse_args(argv)
    if args.command == "version":
        print(f"rag-kt {__version__}")
        return 0
    if args.command == "info":
        _print_info()
        return 0
    if args.command == "train":
        return _cmd_train(args)
    if args.command == "explain":
        return _cmd_explain(args)
    if args.command == "serve":
        return _cmd_serve(args)
    if args.command == "dashboard":
        return _cmd_dashboard(args)
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
