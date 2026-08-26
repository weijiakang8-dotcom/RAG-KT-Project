# Attribution & Provenance

## Upstream code: `hcnoh/knowledge-tracing-collection-pytorch` (MIT)

The following modules are derived from
[hcnoh/knowledge-tracing-collection-pytorch](https://github.com/hcnoh/knowledge-tracing-collection-pytorch)
by Hyungcheol Noh (MIT License, Copyright (c) 2022):

- `src/rag_kt/models/dkt.py` (DKT architecture and training loop)
- `src/rag_kt/models/utils.py` (`match_seq_len`, `collate_fn`)
- `src/rag_kt/data_loaders/assist2009.py` (sequence parsing/preprocessing skeleton)
- the original training driver (`src/rag_kt/train.py` before the Phase 1
  experiment rework)

Their MIT license text is preserved in the repository root [`LICENSE`](../LICENSE).
The original README is archived at
[`archive/legacy_artifacts/README-v1-thesis.md`](../archive/legacy_artifacts/README-v1-thesis.md).

## Dataset: ASSISTments 2009-2010 Skill Builder

- Published by the ASSISTments Data project:
  <https://sites.google.com/site/assistmentsdata/home/assistment-2009-2010-data>
- ~525k raw interactions; 4,151 students; 110 skills after the standard
  deduplication in the loader.
- The repository does **not** redistribute the raw CSV. `scripts/download_data.py`
  downloads it and verifies the pinned SHA256.
- Please consult ASSISTments' terms of use before redistributing the data.

## This repository's own contributions

- RAG-DKT architecture (`src/rag_kt/models/rag_dkt.py`): fusing per-skill
  semantic vectors (BM25 + sentence-transformer) with the DKT sequential path.
- Production engineering: package layout, CLI, tests, CI, Docker, experiment
  protocol, and honest reproducibility tooling.

Nothing in this repository claims that the baseline algorithms or the dataset
are original contributions of this project.
