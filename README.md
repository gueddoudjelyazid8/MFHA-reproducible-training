# MFHA Hierarchical Attention Reference Release

This repository packages a runnable, dependency-light reference implementation of the hierarchical attention workflow described below:

1. Text sequence `T` is encoded with a bidirectional LSTM.
2. Intra-modal attention pools the text states into `z_T`.
3. The image `I` is reshaped into visual regions, projected with a dense layer, and pooled with intra-modal attention into `z_I`.
4. Inter-modal attention fuses `[z_T, z_I]` into `z_F`.
5. A classifier is trained on top of `z_F`.

The code is intentionally compact and NumPy-only so it can be audited easily and reproduced in restricted environments.

## Repository layout

- `train.py`: entry point for training.
- `configs/synthetic_experiment.json`: default experiment configuration.
- `src/mfha/model.py`: BiLSTM, hierarchical attention, and Adam optimizer.
- `src/mfha/data.py`: synthetic multimodal dataset used for the reproducible example release.
- `src/mfha/trainer.py`: training loop, early stopping, and convergence diagnostics.
- `runs/`: emitted metrics, seed manifests, and summaries.
- `docs/REPRODUCIBILITY.md`: protocol for seeds, diagnostics, and release checks.

## Quick start

Use the bundled Python runtime available in Codex:

```powershell
C:\Users\PC\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe train.py
```

Expected outputs:

- `runs/mfha_synthetic_reference/metrics.jsonl`
- `runs/mfha_synthetic_reference/summary.json`
- `runs/mfha_synthetic_reference/seed_manifest.json`
- `runs/mfha_synthetic_reference/run_manifest.json`

## Notes on scope

This release uses a synthetic dataset so the package is self-contained and reproducible without external downloads. The model implementation follows the algorithmic structure of the MFHA pipeline directly, including:

- bidirectional recurrent text encoding,
- text intra-modal attention,
- image-region projection plus image intra-modal attention,
- inter-modal attention for fusion.

For research use on a real benchmark, replace `make_synthetic_dataset` in `src/mfha/data.py` with your dataset loader while preserving the same seed and diagnostic protocol.

