"""User-level split guarantees."""

from __future__ import annotations

from rag_kt.data_loaders.assist2009 import load_user_sequences, split_sequences_by_user


def test_split_is_disjoint_and_deterministic(synthetic_assist_csv, monkeypatch):
    monkeypatch.setenv("RAG_KT_DATA_DIR", str(synthetic_assist_csv))
    data = load_user_sequences()

    s1 = split_sequences_by_user(data, train_ratio=0.7, val_ratio=0.15, seed=7)
    s2 = split_sequences_by_user(data, train_ratio=0.7, val_ratio=0.15, seed=7)
    s3 = split_sequences_by_user(data, train_ratio=0.7, val_ratio=0.15, seed=8)

    for split in ("train", "val", "test"):
        assert set(s1[split].u_list) == set(s2[split].u_list)

    assert set(s1["train"].u_list).isdisjoint(s1["val"].u_list)
    assert set(s1["train"].u_list).isdisjoint(s1["test"].u_list)
    assert set(s1["val"].u_list).isdisjoint(s1["test"].u_list)
    assert sum(len(s.u_list) for s in s1.values()) == len(data.u_list)
    assert set(s3["train"].u_list) != set(s1["train"].u_list)


def test_user_sequence_stays_inside_one_split(synthetic_assist_csv, monkeypatch):
    monkeypatch.setenv("RAG_KT_DATA_DIR", str(synthetic_assist_csv))
    data = load_user_sequences()
    splits = split_sequences_by_user(data, seed=0)
    all_q = []
    for split in ("train", "val", "test"):
        all_q.extend(splits[split].q_seqs)
    assert len(all_q) == len(data.q_seqs)
    assert sorted(len(q) for q in all_q) == sorted(len(q) for q in data.q_seqs)
