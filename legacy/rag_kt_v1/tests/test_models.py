"""Unit tests for model forward passes."""

from __future__ import annotations

import torch

from rag_kt.models.dkt import DKT
from rag_kt.models.rag_dkt import RAG_DKT


def test_dkt_forward_shape():
    model = DKT(num_q=5, emb_size=8, hidden_size=8)
    q = torch.tensor([[0, 1, 2, 3, 4, 0]])
    r = torch.tensor([[1, 0, 1, 0, 1, 1]])
    y = model(q, r)
    assert y.shape == (1, 6, 5)
    assert torch.isfinite(y).all()
    assert (y >= 0).all() and (y <= 1).all()


def test_rag_dkt_forward_shape():
    model = RAG_DKT(num_q=5, emb_size=8, hidden_size=8)
    q = torch.tensor([[0, 1, 2, 3, 4, 0]])
    r = torch.tensor([[1, 0, 1, 0, 1, 1]])
    retrieved = torch.randn(1, 6, 384)
    y = model(q, r, retrieved)
    assert y.shape == (1, 6, 5)
    assert torch.isfinite(y).all()
