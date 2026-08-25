"""Unit tests for sequence segmentation and collation."""

from __future__ import annotations

import numpy as np
import torch

from rag_kt.models.utils import collate_fn, match_seq_len


def test_match_seq_len_segments_long_sequences():
    q = np.arange(13)
    r = np.ones(13)
    q_out, r_out = match_seq_len([q], [r], seq_len=5)
    assert len(q_out) == 3
    assert all(len(s) == 6 for s in q_out)
    assert np.array_equal(q_out[0], q[:6])
    assert np.array_equal(q_out[1], q[6:12])
    assert np.array_equal(q_out[2][:1], q[12:])
    assert (q_out[2][1:] == -1).all()
    assert np.array_equal(r_out[2][:1], r[12:])
    assert (r_out[2][1:] == -1).all()


def test_match_seq_len_pads_short_sequence():
    q = np.array([0, 1, 2])
    q_out, r_out = match_seq_len([q], [np.array([1, 0, 1])], seq_len=5)
    assert len(q_out) == 1
    assert len(q_out[0]) == 6
    assert (q_out[0][3:] == -1).all()


def test_collate_fn_pads_and_masks():
    batch = [
        (np.array([0, 1, 2]), np.array([1, 0, 1])),
        (np.array([3, 4]), np.array([0, 1])),
    ]
    q, r, qshft, rshft, mask = collate_fn(batch)
    assert q.shape == (2, 2)
    assert mask.shape == q.shape
    # padded positions are zeroed and masked out
    assert mask[1, 1] == 0
    assert q[1, 1] == 0
    # active positions are preserved
    assert q[0, 0] == 0
    assert qshft[0, 0] == 1
    assert qshft[1, 0] == 4
    assert mask[0].all()
    assert q.dtype == torch.float32
