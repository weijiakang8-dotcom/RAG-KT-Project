"""RAG-KT inference API.

Serves real predictions from a checkpoint trained by the experiment protocol.
There is deliberately no mocked fallback: if the checkpoint or dataset is
missing, the API answers with an explicit error so a demo can never silently
show fabricated numbers.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Query

from rag_kt import __version__
from rag_kt.data_loaders.assist2009 import UserSequences, load_user_sequences
from rag_kt.experiment import load_config, resolve_device
from rag_kt.explain import build_explanation, load_checkpoint
from rag_kt.retriever import Knowledge_Retriever


@dataclass
class ApiSettings:
    model_name: str = "dkt"
    seed: int = 42
    data_ratio: float = 1.0
    device: str = "auto"
    checkpoint_root: str = "experiments/checkpoints"
    results_root: str = "experiments/results"
    top_k: int = 3
    num_steps: int | None = None

    @classmethod
    def from_env(cls) -> ApiSettings:
        return cls(
            model_name=os.environ.get("RAG_KT_MODEL", "dkt"),
            seed=int(os.environ.get("RAG_KT_SEED", "42")),
            data_ratio=float(os.environ.get("RAG_KT_DATA_RATIO", "1.0")),
            device=os.environ.get("RAG_KT_DEVICE", "auto"),
            checkpoint_root=os.environ.get(
                "RAG_KT_CHECKPOINT_ROOT", "experiments/checkpoints"
            ),
            results_root=os.environ.get("RAG_KT_RESULTS_ROOT", "experiments/results"),
            top_k=int(os.environ.get("RAG_KT_TOP_K", "3")),
            num_steps=(
                int(os.environ["RAG_KT_NUM_STEPS"])
                if os.environ.get("RAG_KT_NUM_STEPS")
                else None
            ),
        )


class Predictor:
    """Loads the dataset, checkpoint, and knowledge base once; serves queries."""

    def __init__(self, settings: ApiSettings):
        self.settings = settings
        self.data: UserSequences = load_user_sequences()
        self.config = load_config()
        self.device = torch.device(resolve_device(settings.device))
        self.model, _, _ = load_checkpoint(
            model_name=settings.model_name,
            seed=settings.seed,
            data_ratio=settings.data_ratio,
            device=settings.device,
            checkpoint_root=settings.checkpoint_root,
        )
        self.model.to(self.device)
        self.model.eval()

        self.retriever = Knowledge_Retriever()
        self.kb_vectors = np.asarray(
            self.retriever.encoder.encode(
                [
                    self.retriever.id_to_text.get(
                        int(s), "General mathematical principle."
                    )
                    for s in range(self.data.num_q)
                ]
            ),
            dtype=np.float32,
        )

    def predict_user(
        self, user_id: int, top_k: int | None = None, num_steps: int | None = None
    ) -> dict[str, Any]:
        return build_explanation(
            self.model,
            self.data,
            user_id,
            seq_len=int(self.config["train_config"]["seq_len"]),
            top_k=top_k or self.settings.top_k,
            device=self.device,
            kb_vectors=self.kb_vectors,
            num_steps=num_steps or self.settings.num_steps,
        )

    def skills(self) -> list[dict[str, Any]]:
        return [
            {
                "skill_id": int(i),
                "skill_name": str(self.data.q_list[i]),
                "pedagogical_text": self.retriever.id_to_text.get(
                    i, "General mathematical principle."
                ),
            }
            for i in range(self.data.num_q)
        ]

    def users(self, limit: int = 1000) -> list[str]:
        return [str(u) for u in self.data.u_list[:limit]]

    def metadata(self) -> dict[str, Any]:
        ratio_dir = f"ratio_{self.settings.data_ratio:g}"
        run_file = (
            Path(self.settings.results_root)
            / "ASSIST2009"
            / self.settings.model_name
            / ratio_dir
            / f"run_seed_{self.settings.seed}.json"
        )
        run: dict[str, Any] = {}
        if run_file.exists():
            run = json.loads(run_file.read_text(encoding="utf-8"))
        return {
            "version": __version__,
            "model": self.settings.model_name,
            "seed": self.settings.seed,
            "data_ratio": self.settings.data_ratio,
            "device": self.settings.device,
            "dataset": "ASSIST2009",
            "dataset_sha256": self.data.dataset_sha256,
            "num_users": self.data.num_u,
            "num_skills": self.data.num_q,
            "checkpoint": (
                str(
                    Path(self.settings.checkpoint_root)
                    / "ASSIST2009"
                    / self.settings.model_name
                    / ratio_dir
                    / f"seed_{self.settings.seed}.pt"
                )
            ),
            "experiment": run or None,
        }


def create_app(settings: ApiSettings | None = None) -> FastAPI:
    settings = settings or ApiSettings.from_env()
    app = FastAPI(title="RAG-KT Inference API", version=__version__)
    app.state.settings = settings

    @lru_cache
    def _predictor() -> Predictor:
        return Predictor(settings)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "model": settings.model_name, "seed": settings.seed}

    @app.get("/api/metadata")
    def metadata() -> dict[str, Any]:
        try:
            return _predictor().metadata()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/api/skills")
    def skills() -> list[dict[str, Any]]:
        return _predictor().skills()

    @app.get("/api/users")
    def users(limit: int = Query(default=1000, ge=1, le=5000)) -> list[str]:
        return _predictor().users(limit=limit)

    @app.get("/api/predict")
    def predict(
        user_id: str,
        top_k: int = Query(default=3, ge=1, le=10),
        num_steps: int | None = Query(default=None, ge=1, le=500),
    ) -> dict[str, Any]:
        try:
            return _predictor().predict_user(
                user_id=int(user_id), top_k=top_k, num_steps=num_steps
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


app = create_app()
