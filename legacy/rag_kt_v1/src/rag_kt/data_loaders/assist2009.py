"""ASSISTments 2009-2010 Skill Builder loader with user-level splitting.

The raw CSV is not distributed with the repository (see ``scripts/download_data.py``).
Derived per-user sequence caches (``*_seqs.pkl`` etc.) are written next to the CSV
and are also git-ignored.
"""

from __future__ import annotations

import os
import pickle
import random
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from torch.utils.data import Dataset

from rag_kt.models.utils import match_seq_len

# Suppress pandas DtypeWarnings for clean execution logs
warnings.filterwarnings('ignore', category=pd.errors.DtypeWarning)

DATASET_DIR = "data/ASSIST2009/"


@dataclass
class UserSequences:
    """Per-user interaction sequences plus id mappings."""

    q_seqs: list[np.ndarray]
    r_seqs: list[np.ndarray]
    q_list: np.ndarray
    u_list: np.ndarray
    q2idx: dict[Any, int]
    u2idx: dict[Any, int]
    dataset_sha256: str = ""
    cache_files: list[str] = field(default_factory=list)

    @property
    def num_q(self) -> int:
        return len(self.q_list)

    @property
    def num_u(self) -> int:
        return len(self.u_list)


def _resolve_dir(dataset_dir: str | None) -> str:
    return dataset_dir or os.environ.get("RAG_KT_DATA_DIR") or DATASET_DIR


def _sha256_of(path: str) -> str:
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_user_sequences(
    dataset_dir: str | None = None, max_users: int | None = None
) -> UserSequences:
    """Load per-user sequences, building and caching pkl artifacts on first use.

    ``max_users`` keeps only the first N users (sorted user ids) and is intended
    for quick/smoke runs; the pkl caches are always built for the full CSV.
    """

    dataset_dir = _resolve_dir(dataset_dir)
    dataset_path = os.path.join(dataset_dir, "skill_builder_data.csv")
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(
            f"Dataset CSV not found at {dataset_path}. "
            "Run `uv run python scripts/download_data.py` first."
        )

    cache_paths = {
        key: os.path.join(dataset_dir, f"{key}.pkl")
        for key in ("q_seqs", "r_seqs", "q_list", "u_list", "q2idx", "u2idx")
    }
    cached = all(os.path.exists(p) for p in cache_paths.values())
    if cached:
        with open(cache_paths["q_seqs"], "rb") as f:
            q_seqs = pickle.load(f)
        with open(cache_paths["r_seqs"], "rb") as f:
            r_seqs = pickle.load(f)
        with open(cache_paths["q_list"], "rb") as f:
            q_list = pickle.load(f)
        with open(cache_paths["u_list"], "rb") as f:
            u_list = pickle.load(f)
        with open(cache_paths["q2idx"], "rb") as f:
            q2idx = pickle.load(f)
        with open(cache_paths["u2idx"], "rb") as f:
            u2idx = pickle.load(f)
        q_seqs = list(q_seqs)
        r_seqs = list(r_seqs)
    else:
        q_seqs, r_seqs, q_list, u_list, q2idx, u2idx = _preprocess_csv(
            dataset_path, dataset_dir
        )

    if max_users:
        q_seqs = q_seqs[:max_users]
        r_seqs = r_seqs[:max_users]
        u_list = np.asarray(u_list[:max_users])

    q_list = np.asarray(q_list)
    u_list = np.asarray(u_list)
    q_seqs = [np.asarray(s, dtype=np.int64) for s in q_seqs]
    r_seqs = [np.asarray(s, dtype=np.int64) for s in r_seqs]

    return UserSequences(
        q_seqs=q_seqs,
        r_seqs=r_seqs,
        q_list=q_list,
        u_list=u_list,
        q2idx=q2idx,
        u2idx=u2idx,
        dataset_sha256=_sha256_of(dataset_path),
        cache_files=list(cache_paths.values()),
    )


def _preprocess_csv(dataset_path: str, dataset_dir: str):
    """Parse the raw CSV into per-user sequences and persist the pkl caches."""

    df = (
        pd.read_csv(dataset_path, encoding="ISO-8859-1", low_memory=False)
        .dropna(subset=["skill_name"])
        .drop_duplicates(subset=["order_id", "skill_name"])
        .sort_values(by=["order_id"])
    )
    u_list = np.unique(df["user_id"].values)
    q_list = np.unique(df["skill_name"].values)
    u2idx = {u: idx for idx, u in enumerate(u_list)}
    q2idx = {q: idx for idx, q in enumerate(q_list)}

    q_seqs = []
    r_seqs = []
    for u in u_list:
        df_u = df[df["user_id"] == u]
        q_seqs.append(np.array([q2idx[q] for q in df_u["skill_name"]]))
        r_seqs.append(df_u["correct"].values)

    artifacts = {
        "q_seqs": q_seqs,
        "r_seqs": r_seqs,
        "q_list": q_list,
        "u_list": u_list,
        "q2idx": q2idx,
        "u2idx": u2idx,
    }
    for key, value in artifacts.items():
        with open(os.path.join(dataset_dir, f"{key}.pkl"), "wb") as f:
            pickle.dump(value, f)
    return q_seqs, r_seqs, q_list, u_list, q2idx, u2idx


def split_sequences_by_user(
    data: UserSequences,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, UserSequences]:
    """Split users (and their full sequences) into disjoint train/val/test sets.

    Users are shuffled once with ``seed``; a user's entire interaction sequence
    belongs to exactly one split. This is the anti-leakage guarantee of the
    experiment protocol (see docs/REPRODUCIBILITY.md).
    """

    if not 0 < train_ratio + val_ratio < 1:
        raise ValueError("train_ratio + val_ratio must be in (0, 1); test gets the rest.")

    n_users = len(data.u_list)
    indices = list(range(n_users))
    random.Random(seed).shuffle(indices)
    n_train = int(round(n_users * train_ratio))
    n_val = int(round(n_users * val_ratio))
    assignments = {
        "train": indices[:n_train],
        "val": indices[n_train : n_train + n_val],
        "test": indices[n_train + n_val :],
    }

    splits: dict[str, UserSequences] = {}
    for name, idx in assignments.items():
        splits[name] = UserSequences(
            q_seqs=[data.q_seqs[i] for i in idx],
            r_seqs=[data.r_seqs[i] for i in idx],
            q_list=data.q_list,
            u_list=np.asarray([data.u_list[i] for i in idx]),
            q2idx=data.q2idx,
            u2idx=data.u2idx,
            dataset_sha256=data.dataset_sha256,
        )
    return splits


class SequenceDataset(Dataset):
    """In-memory dataset of variable-length sequences (before collation)."""

    def __init__(self, q_seqs: list[np.ndarray], r_seqs: list[np.ndarray]):
        if len(q_seqs) != len(r_seqs):
            raise ValueError("q_seqs and r_seqs must have the same length")
        self.q_seqs = q_seqs
        self.r_seqs = r_seqs

    def __getitem__(self, index: int):
        return self.q_seqs[index], self.r_seqs[index]

    def __len__(self) -> int:
        return len(self.q_seqs)


class ASSIST2009(Dataset):
    """Legacy compatibility wrapper: all users as a single sequence dataset.

    New experiments should use :func:`load_user_sequences` +
    :func:`split_sequences_by_user` + :class:`SequenceDataset` instead, so that
    the user-level split is explicit and testable.
    """

    def __init__(self, seq_len, dataset_dir=None, max_users=None) -> None:
        super().__init__()
        self.data = load_user_sequences(dataset_dir=dataset_dir, max_users=max_users)
        self.q_seqs, self.r_seqs = match_seq_len(
            self.data.q_seqs, self.data.r_seqs, seq_len
        )
        self.num_q = self.data.num_q
        self.num_u = self.data.num_u
        self.len = len(self.q_seqs)

    def __getitem__(self, index):
        return self.q_seqs[index], self.r_seqs[index]

    def __len__(self):
        return self.len
