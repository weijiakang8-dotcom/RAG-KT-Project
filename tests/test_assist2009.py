"""Unit tests for the ASSIST2009 loader on synthetic data."""

from __future__ import annotations

import pickle

import numpy as np

from rag_kt.data_loaders.assist2009 import ASSIST2009


def test_preprocess_from_csv(synthetic_assist_csv):
    ds = ASSIST2009(seq_len=8, dataset_dir=str(synthetic_assist_csv))
    assert ds.num_u == 24
    assert ds.num_q == 5
    assert len(ds) > 0
    assert (synthetic_assist_csv / "q_seqs.pkl").exists()
    q, r = ds[0]
    assert q.dtype == np.int64 and r.dtype == np.int64
    assert q.min() >= 0 and q.max() < 5
    assert set(np.unique(r)) <= {0, 1}


def test_max_users_limits_sequences(synthetic_assist_csv):
    ds = ASSIST2009(seq_len=8, dataset_dir=str(synthetic_assist_csv), max_users=5)
    assert ds.num_u == 5
    # caches are already written by the first test; loading + slicing must work too
    assert (synthetic_assist_csv / "q_seqs.pkl").exists()
    assert ds.num_u == 5


def test_cached_loading_matches_preprocess(synthetic_assist_csv):
    ds1 = ASSIST2009(seq_len=8, dataset_dir=str(synthetic_assist_csv), max_users=5)
    # Force cache path: pkls exist, so a fresh instance must load them
    ds2 = ASSIST2009(seq_len=8, dataset_dir=str(synthetic_assist_csv), max_users=5)
    assert len(ds1) == len(ds2)
    with open(synthetic_assist_csv / "q2idx.pkl", "rb") as f:
        q2idx = pickle.load(f)
    assert isinstance(q2idx, dict) and len(q2idx) == 5
