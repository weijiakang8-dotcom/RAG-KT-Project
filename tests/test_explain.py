"""Explanation artifact generation on synthetic data."""

from __future__ import annotations

import json

import numpy as np

from rag_kt.data_loaders.assist2009 import load_user_sequences
from rag_kt.explain import _cosine_top_k, build_explanation
from rag_kt.models.dkt import DKT


def test_cosine_top_k_excludes_self():
    vectors = np.array(
        [
            [1.0, 0.0],
            [0.99, 0.01],
            [0.0, 1.0],
            [0.01, 0.99],
        ],
        dtype=np.float32,
    )
    top = _cosine_top_k(vectors, 0, top_k=2)
    assert [i for i, _ in top] == [1, 3]


def test_build_explanation_structure(synthetic_assist_csv, tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_KT_DATA_DIR", str(synthetic_assist_csv))
    data = load_user_sequences()
    user_id = data.u_list[0]

    model = DKT(num_q=data.num_q, emb_size=8, hidden_size=8)
    kb_vectors = np.random.default_rng(0).normal(size=(data.num_q, 384)).astype(
        np.float32
    )
    explanation = build_explanation(
        model,
        data,
        str(user_id),
        seq_len=8,
        top_k=2,
        device="cpu",
        kb_vectors=kb_vectors,
        num_steps=3,
    )
    assert explanation["user_id"] == str(user_id)
    assert len(explanation["steps"]) == 3
    step = explanation["steps"][0]
    assert {"step", "skill_id", "skill_name", "correct", "predicted_prob", "top_skills"} <= set(
        step
    )
    assert len(step["top_skills"]) == 2
    assert 0.0 <= step["predicted_prob"] <= 1.0

    out = tmp_path / "explanation.json"
    out.write_text(json.dumps(explanation))
    assert json.loads(out.read_text())["num_explained_steps"] == 3
