# Reproducibility Protocol

## Goal

This document defines the minimum protocol required to reproduce MFHA training runs released from this repository.

## Random seed protocol

Do not use a single seed for every stochastic component. The release separates random streams by responsibility:

- `master_seed`: global process seed and `PYTHONHASHSEED` anchor.
- `dataset_seed`: synthetic sample generation and dataset split permutation.
- `init_seed`: parameter initialization.
- `training_seed`: minibatch order for every epoch.
- `evaluation_seed`: reserved for future stochastic evaluation steps.

Why this matters:

- It prevents hidden coupling between dataset creation and parameter initialization.
- It makes partial reruns easier to reason about.
- It lets you identify which stochastic source changed when a run diverges.

## Deterministic execution checklist

Before publishing a run:

1. Record the exact config file and its SHA-256 hash.
2. Record all five seeds in `seed_manifest.json`.
3. Record the Python and NumPy versions used for the run.
4. Keep the same platform for strict bitwise comparisons.
5. Avoid introducing stochastic layers in evaluation unless they are tied to `evaluation_seed`.

## Convergence diagnostics

Every run emits per-epoch metrics to `metrics.jsonl` and a compact summary to `summary.json`.

Track at least the following:

- `train_loss`
- `val_loss`
- `train_accuracy`
- `val_accuracy`
- `overfit_gap`
- `grad_norm_mean`
- `grad_norm_max_before_clip`
- `update_norm_mean`
- `parameter_norm`
- attention entropy for the text, image, and fusion attentions

Interpretation guidance:

- A steadily decreasing smoothed validation loss suggests the optimizer is still making progress.
- Large `grad_norm_max_before_clip` spikes combined with flat loss often indicate unstable optimization.
- Very low attention entropy early in training can mean the attention heads collapsed too soon.
- A widening `overfit_gap` indicates memorization pressure even when training loss improves.

## Release checklist

1. Run `train.py` with a frozen config.
2. Confirm the emitted summary and seed manifest are present.
3. Re-run the same command once more.
4. Diff the new `summary.json` against the previous one.
5. If the metrics differ, inspect the environment and any recent code changes before release.

## Mapping to Algorithm 1

- Steps 2-4: `forward_single()` builds `H_T`, computes text attention weights, and returns `z_T`.
- Steps 5-8: `forward_single()` reshapes the image into regions, applies the dense projection, computes image attention, and returns `z_I`.
- Steps 9-11: `forward_single()` stacks `[z_T, z_I]`, applies fusion attention, and produces `z_F`.

