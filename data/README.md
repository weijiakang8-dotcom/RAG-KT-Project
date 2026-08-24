# data/

This directory holds the raw ASSISTments 2009-2010 Skill Builder dataset and is
**not committed to git** (about 79 MB for the CSV plus derived pickle caches).

## Layout

```text
data/
└── ASSIST2009/
    ├── skill_builder_data.csv   # raw dataset (downloadable)
    ├── q_seqs.pkl, r_seqs.pkl   # derived sequence caches (regenerated automatically)
    ├── q_list.pkl, u_list.pkl   # skill/user id mappings
    └── q2idx.pkl, u2idx.pkl     # id -> index mappings
```

## Getting the data

```bash
uv run python scripts/download_data.py
```

The script downloads the official file from a byte-identical mirror, verifies
the SHA256 against [`SHA256SUMS`](SHA256SUMS), and refuses to keep the file on a
mismatch. `--verify-only` checks an existing local copy.

Expected checksum:

```text
408698925fc3488672431e4c19b9b16808b6a25760f8e41ad4d3d6257ad0832a  ASSIST2009/skill_builder_data.csv
```

## Dataset attribution

ASSISTments 2009-2010 Skill Builder data is published by the ASSISTments Data
project: <https://sites.google.com/site/assistmentsdata/>. Check their terms of
use before redistributing the data. See [docs/ATTRIBUTION.md](../docs/ATTRIBUTION.md).
