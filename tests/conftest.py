"""Shared fixtures for tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def synthetic_assist_csv(tmp_path):
    """Build a tiny ASSIST2009-shaped CSV (users x skills x correctness)."""
    rng = np.random.default_rng(7)
    rows = []
    order_id = 1
    for user_id in range(1, 25):
        n = int(rng.integers(8, 18))
        skills = rng.integers(1, 6, size=n)
        correct = rng.integers(0, 2, size=n)
        for skill, c in zip(skills, correct, strict=True):
            rows.append(
                {
                    "order_id": order_id,
                    "user_id": user_id,
                    "skill_name": f"Skill {skill}",
                    "correct": int(c),
                }
            )
            order_id += 1
    df = pd.DataFrame(rows)
    data_dir = tmp_path / "ASSIST2009"
    data_dir.mkdir()
    df.to_csv(data_dir / "skill_builder_data.csv", index=False)
    return data_dir
