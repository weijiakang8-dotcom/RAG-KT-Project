# Reproducibility Protocol (contract for Phases 1-2)

This document defines the experiment protocol that the training pipeline must
implement. It is enforced by tests and by the experiment runner.

## Data split

- Splits are performed **by `user_id`**, never by random interaction/segment.
- `train` / `val` / `test` are disjoint user sets (e.g. 70 / 15 / 15).
- Sequences of a user are never split across partitions.

## Randomness

- A fixed global seed is set once at the start of every run (`python` random,
  `numpy`, `torch`, and DataLoader workers), recorded in the results file.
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
- Aggregated tables (mean ± std over seeds) are written to CSV and committed.
- Performance claims must state the exact setup (dataset split, seeds, device,
  wall-clock vs inference-step semantics). No "48,000x" style headline numbers
  without a full benchmark definition.

## Cost control

- `--quick` runs one epoch on a user-limited subset for smoke checks.
- Full sweeps run only after a successful quick-mode run.
