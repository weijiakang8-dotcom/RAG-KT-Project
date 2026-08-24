# experiments/

Machine-readable experiment artifacts that are safe to commit.

```text
experiments/
├── configs/       # experiment configurations (canonical configs live in src/rag_kt/resources/configs)
├── results/       # final metrics as JSON/CSV (committed after Phase 1/2)
├── checkpoints/   # model weights (git-ignored)
└── figures/       # plots derived from committed metrics (git-ignored)
```

Rules:

- Metrics files in `results/` are committed so interviews and CI can inspect them.
- Model weights and figures are regenerable and git-ignored.
- Any result in `results/` must be reproducible from the pinned dataset checksum,
  the config, and the seed recorded in the same file.

Layout per configuration:

```text
experiments/results/<dataset>/<model>/ratio_<data_ratio>/
├── run_seed_<seed>.json   # full protocol record (epoch log, val selection, final test)
├── summary.csv            # one row per seed
├── aggregate.csv          # mean/std/min/max over seeds
└── cold_start.csv         # per-seed AUC by observed-prefix-length bucket
```

Knowledge-base interpretability artifacts live under
`experiments/results/ASSIST2009/kb/` (nearest-skill JSON + embedding stats),
and per-user explanation JSONs under `experiments/interpretability/`.
