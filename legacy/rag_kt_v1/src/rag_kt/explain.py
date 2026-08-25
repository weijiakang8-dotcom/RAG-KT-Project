"""Per-user, per-step explanation artifacts from a trained checkpoint.

The dashboard (Phase 3) and interview demos consume the JSON produced by
``rag-kt explain``. Everything here is real model output: predicted mastery
probabilities come from a checkpoint trained by the Phase 1 protocol, and the
nearest-skill lists come from the actual knowledge-base embeddings.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import Module

from rag_kt.data_loaders.assist2009 import UserSequences, load_user_sequences
from rag_kt.experiment import build_model, load_config, resolve_device
from rag_kt.models.rag_dkt import RAG_DKT
from rag_kt.models.utils import match_seq_len


def _cosine_top_k(
    vectors: np.ndarray, query_idx: int, top_k: int
) -> list[tuple[int, float]]:
    """Top-k nearest skill indices (excluding self) by cosine similarity."""

    v = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    sims = v @ v[query_idx]
    sims[query_idx] = -np.inf
    order = np.argsort(-sims)[:top_k]
    return [(int(i), float(sims[i])) for i in order]


def build_explanation(
    model: Module,
    data: UserSequences,
    user_id: Any,
    seq_len: int,
    top_k: int = 3,
    device: torch.device | str = "cpu",
    kb_vectors: np.ndarray | None = None,
    num_steps: int | None = None,
) -> dict[str, Any]:
    """Explain the next-step predictions for one user.

    For every observed prefix of the user's sequence, the model predicts the
    probability of the next skill being answered correctly. If ``kb_vectors``
    is given, the top-k nearest skills (by cosine similarity in the MiniLM
    space) are attached to each step as interpretable context.
    """

    if isinstance(user_id, str):
        try:
            user_id = int(user_id)
        except ValueError:
            pass
    if user_id not in data.u2idx:
        raise KeyError(f"user_id {user_id} not found in dataset")
    idx = data.u2idx[user_id]
    q_seq = data.q_seqs[idx]
    r_seq = data.r_seqs[idx]
    if len(q_seq) < 2:
        raise ValueError(f"user {user_id} has fewer than 2 interactions")

    q_segs, r_segs = match_seq_len([q_seq], [r_seq], seq_len)
    q_seg = q_segs[0]
    r_seg = r_segs[0]
    active = int(np.count_nonzero(q_seg != -1)) - 1  # minus the shifted target
    max_steps = min(active, num_steps or active)
    device = torch.device(device)
    model = model.to(device)
    model.eval()

    knowledge_matrix = None
    if isinstance(model, RAG_DKT) and kb_vectors is not None:
        knowledge_matrix = torch.tensor(kb_vectors, dtype=torch.float32).to(device)

    q2name = {v: k for k, v in data.q2idx.items()}
    steps: list[dict[str, Any]] = []
    with torch.no_grad():
        for t in range(max_steps):
            ctx_q = torch.tensor(q_seg[: t + 1], dtype=torch.long).unsqueeze(0).to(device)
            ctx_r = torch.tensor(r_seg[: t + 1], dtype=torch.long).unsqueeze(0).to(device)
            if knowledge_matrix is not None:
                retrieved = knowledge_matrix[ctx_q]
                y = model(ctx_q, ctx_r, retrieved)
            else:
                y = model(ctx_q, ctx_r)
            target_q = int(q_seg[t + 1])
            prob = float(y[0, t, target_q].item())
            step: dict[str, Any] = {
                "step": t,
                "skill_id": target_q,
                "skill_name": q2name[target_q],
                "correct": int(r_seg[t + 1]),
                "predicted_prob": round(prob, 6),
            }
            if kb_vectors is not None:
                step["top_skills"] = [
                    {
                        "skill_id": skill_id,
                        "skill_name": q2name[skill_id],
                        "similarity": round(sim, 4),
                    }
                    for skill_id, sim in _cosine_top_k(kb_vectors, target_q, top_k)
                ]
            steps.append(step)

    return {
        "user_id": str(user_id),
        "num_observed_interactions": len(q_seq),
        "num_explained_steps": len(steps),
        "top_k": top_k,
        "steps": steps,
    }


def load_checkpoint(
    model_name: str,
    seed: int,
    data_ratio: float,
    device: str,
    checkpoint_root: str = "experiments/checkpoints",
    config_path: str | Path | None = None,
) -> tuple[Module, torch.device, int]:
    """Load the best checkpoint produced by the experiment protocol."""

    config = load_config(config_path)
    num_q = len(load_user_sequences().q_list)
    device_name = resolve_device(device)
    device = torch.device(device_name)
    model = build_model(model_name, num_q, config).to(device)
    ckpt = (
        Path(checkpoint_root)
        / "ASSIST2009"
        / model_name
        / f"ratio_{data_ratio:g}"
        / f"seed_{seed}.pt"
    )
    if not ckpt.exists():
        raise FileNotFoundError(
            f"checkpoint not found: {ckpt}. Train first via `rag-kt train`."
        )
    model.load_state_dict(torch.load(ckpt, map_location=device))
    return model, device, num_q


def explain_to_json(
    model_name: str,
    seed: int,
    user_id: Any,
    top_k: int,
    out_path: str | Path,
    data_ratio: float = 1.0,
    device: str = "auto",
    num_steps: int | None = None,
) -> dict[str, Any]:
    """End-to-end helper used by the CLI: data -> checkpoint -> JSON."""

    from rag_kt.retriever import Knowledge_Retriever

    data = load_user_sequences()
    model, device, _ = load_checkpoint(
        model_name, seed, data_ratio, device
    )
    retriever = Knowledge_Retriever()
    kb_vectors = np.asarray(
        retriever.encoder.encode(
            [
                retriever.id_to_text.get(int(s), "General mathematical principle.")
                for s in range(data.num_q)
            ]
        ),
        dtype=np.float32,
    )
    explanation = build_explanation(
        model,
        data,
        user_id,
        seq_len=int(load_config()["train_config"]["seq_len"]),
        top_k=top_k,
        device=device,
        kb_vectors=kb_vectors,
        num_steps=num_steps,
    )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(explanation, f, indent=2, ensure_ascii=False)
    return explanation
