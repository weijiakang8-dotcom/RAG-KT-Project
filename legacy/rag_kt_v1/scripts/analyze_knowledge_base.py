"""Analyze the packaged math knowledge base: embeddings, nearest skills, clusters.

Real encoder output (all-MiniLM-L6-v2) over the actual knowledge base.
Writes:
  - experiments/results/ASSIST2009/kb/nearest_skills.json   (committed)
  - experiments/results/ASSIST2009/kb/embedding_stats.json  (committed)
  - experiments/figures/kb_cosine_similarity.png            (git-ignored, regenerable)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rag_kt.retriever import Knowledge_Retriever

RESULTS_JSON = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "results"
    / "ASSIST2009"
    / "kb"
    / "nearest_skills.json"
)
STATS_JSON = RESULTS_JSON.with_name("embedding_stats.json")
FIGURE_PNG = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "figures"
    / "kb_cosine_similarity.png"
)


def main() -> int:
    retriever = Knowledge_Retriever()
    docs = retriever.kb_data
    texts = [d["pedagogical_text"] for d in docs]
    names = [d["skill_name"] for d in docs]
    vectors = np.asarray(retriever.encoder.encode(texts), dtype=np.float32)

    v = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    sim = v @ v.T
    sim_no_self = sim - np.eye(len(docs)) * 2.0

    nearest = []
    for i, name in enumerate(names):
        order = np.argsort(-sim_no_self[i])[:5]
        nearest.append(
            {
                "skill_id": i,
                "skill_name": name,
                "top5": [
                    {
                        "skill_id": int(j),
                        "skill_name": names[int(j)],
                        "similarity": round(float(sim[i, j]), 4),
                    }
                    for j in order
                ],
            }
        )

    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.write_text(
        json.dumps(nearest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    STATS_JSON.write_text(
        json.dumps(
            {
                "n_skills": len(docs),
                "embedding_dim": int(vectors.shape[1]),
                "mean_cosine_sim": round(float(np.mean(sim_no_self)), 4),
                "std_cosine_sim": round(float(np.std(sim_no_self)), 4),
                "min_cosine_sim": round(float(np.min(sim_no_self)), 4),
                "max_cosine_sim": round(float(np.max(sim_no_self)), 4),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    FIGURE_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(sim, cmap="viridis", vmin=-0.1, vmax=1.0)
    ax.set_title("ASSIST2009 knowledge-base skill cosine similarity (MiniLM)")
    ax.set_xlabel("skill id")
    ax.set_ylabel("skill id")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(FIGURE_PNG, dpi=150)
    plt.close(fig)

    print(
        f"[OK] {len(docs)} skills, mean cosine sim "
        f"{np.mean(sim_no_self):.3f} -> {RESULTS_JSON}"
    )
    print(f"[OK] heatmap -> {FIGURE_PNG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
