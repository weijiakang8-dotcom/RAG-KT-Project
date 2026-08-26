# Reproducibility Protocol (contract for Phases 1-2)

This document defines the experiment protocol that the training pipeline
implements. It is enforced by tests and by the experiment runner
(`src/rag_kt/experiment.py`).

## Data split

- Splits are performed **by `user_id`** (`split_sequences_by_user`), never by
  random interaction/segment.
- `train` / `val` / `test` are disjoint user sets (e.g. 70 / 15 / 15).
- Sequences of a user are never split across partitions.

## Randomness

- A fixed global seed is set once at the start of every run (`python` random,
  `numpy`, `torch`, DataLoader generator, cuDNN when CUDA), recorded in the
  results file. The same seed determines the user split, the training data
  shuffling, and weight initialization.
- Every configuration is run with **at least 3 seeds**; the mean and standard
  deviation are reported.

## Model selection

- The **validation** set is used for checkpoint/model selection (early stopping,
  hyper-parameter choice).
- The **test** set is evaluated exactly once per seed, with the final selected
  checkpoint, and reported as-is.

## Metrics and artifacts

- Every run writes `experiments/results/<dataset>/<model>/<run>.json` containing
  config hash, seed, dataset checksum, per-epoch val metrics, and final test
  metrics (AUC, loss).
- Results are namespaced per configuration:
  `experiments/results/<dataset>/<model>/ratio_<data_ratio>/`.
- Aggregated tables (mean ± std over seeds) are written to CSV and committed.
- Performance claims must state the exact setup (dataset split, seeds, device,
  wall-clock vs inference-step semantics). No "48,000x" style headline numbers
  without a full benchmark definition.

## Cold-start evaluation (Phase 2)

- **Sparse training**: `--data_ratio` keeps only a fraction of *training users*
  (val/test users are unchanged) to simulate data scarcity.
- **Cold-start prefix buckets**: on the single final test evaluation, AUC is also
  computed per observed-prefix-length bucket (`p0`, `p1_5`, `p6_10`, `p11_20`,
  `p21_50`, `p51_plus`), where prefix length is the number of interactions seen
  before the predicted step. A bucket with fewer than two classes is reported
  as NaN rather than dropped or fabricated. These are recorded in
  `run_seed_*.json` and `cold_start.csv`.

## Cost control

- `--quick` runs one epoch on a user-limited subset for smoke checks.
- Full sweeps run only after a successful quick-mode run.
