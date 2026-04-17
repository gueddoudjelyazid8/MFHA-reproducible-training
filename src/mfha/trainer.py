from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np

from .data import DatasetSplit, iterate_minibatches, make_synthetic_dataset
from .model import AdamOptimizer, HierarchicalAttentionMFHA
from .utils import (
    accuracy_from_logits,
    append_jsonl,
    clip_gradients,
    cross_entropy_loss,
    entropy,
    grad_global_norm,
    moving_average,
    parameter_norm,
    save_json,
    set_reproducibility_env,
    stable_seed_stream,
    update_norm,
)


@dataclass
class EvaluationResult:
    loss: float
    accuracy: float
    attention_entropy_text: float
    attention_entropy_image: float
    attention_entropy_fusion: float


def _evaluate(model: HierarchicalAttentionMFHA, split: DatasetSplit, batch_size: int) -> EvaluationResult:
    losses: List[float] = []
    accuracies: List[float] = []
    entropies_text: List[float] = []
    entropies_image: List[float] = []
    entropies_fusion: List[float] = []

    for start in range(0, split.size(), batch_size):
        tokens = split.tokens[start : start + batch_size]
        images = split.images[start : start + batch_size]
        labels = split.labels[start : start + batch_size]
        logits, caches = model.forward_batch(tokens, images)
        loss, _ = cross_entropy_loss(logits, labels)
        losses.append(loss)
        accuracies.append(accuracy_from_logits(logits, labels))
        for cache in caches:
            entropies_text.append(entropy(cache["text_attn_cache"]["alpha"]))
            entropies_image.append(entropy(cache["image_attn_cache"]["alpha"]))
            entropies_fusion.append(entropy(cache["fusion_attn_cache"]["alpha"]))

    return EvaluationResult(
        loss=float(np.mean(losses)),
        accuracy=float(np.mean(accuracies)),
        attention_entropy_text=float(np.mean(entropies_text)),
        attention_entropy_image=float(np.mean(entropies_image)),
        attention_entropy_fusion=float(np.mean(entropies_fusion)),
    )


def run_training(config: Dict, repo_root: Path) -> Dict:
    output_dir = repo_root / config["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    master_seed = config["seeds"]["master_seed"]
    set_reproducibility_env(master_seed)
    streams = stable_seed_stream(config["seeds"])
    dataset = make_synthetic_dataset(config, streams["dataset_seed"])
    model = HierarchicalAttentionMFHA(config, streams["init_seed"])
    optimizer = AdamOptimizer(
        model.params,
        learning_rate=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )

    metrics_path = output_dir / "metrics.jsonl"
    if metrics_path.exists():
        metrics_path.unlink()

    history: List[Dict] = []
    best_val_loss = float("inf")
    best_snapshot = {name: value.copy() for name, value in model.params.items()}
    epochs_without_improvement = 0

    batch_size = config["training"]["batch_size"]

    for epoch in range(1, config["training"]["epochs"] + 1):
        train_losses: List[float] = []
        train_accuracies: List[float] = []
        observed_grad_norms: List[float] = []
        observed_clip_inputs: List[float] = []
        observed_update_norms: List[float] = []

        for tokens, images, labels in iterate_minibatches(
            dataset["train"],
            batch_size=batch_size,
            rng=streams["training_seed"],
            shuffle=config["training"]["shuffle_each_epoch"],
        ):
            logits, caches = model.forward_batch(tokens, images)
            loss, grad_logits = cross_entropy_loss(logits, labels)
            grads = model.backward_batch(grad_logits, caches)
            grad_norm_before_clip = clip_gradients(grads, config["training"]["gradient_clip_norm"])
            updates = optimizer.step(model.params, grads)

            train_losses.append(loss)
            train_accuracies.append(accuracy_from_logits(logits, labels))
            observed_grad_norms.append(grad_global_norm(grads))
            observed_clip_inputs.append(grad_norm_before_clip)
            observed_update_norms.append(update_norm(updates))

        train_loss = float(np.mean(train_losses))
        train_accuracy = float(np.mean(train_accuracies))
        val_result = _evaluate(model, dataset["val"], batch_size=batch_size)
        overfit_gap = val_result.loss - train_loss
        metric = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_result.loss,
            "val_accuracy": val_result.accuracy,
            "overfit_gap": overfit_gap,
            "grad_norm_mean": float(np.mean(observed_grad_norms)),
            "grad_norm_max_before_clip": float(np.max(observed_clip_inputs)),
            "update_norm_mean": float(np.mean(observed_update_norms)),
            "parameter_norm": parameter_norm(model.params),
            "text_attention_entropy": val_result.attention_entropy_text,
            "image_attention_entropy": val_result.attention_entropy_image,
            "fusion_attention_entropy": val_result.attention_entropy_fusion,
        }
        append_jsonl(metrics_path, metric)
        history.append(metric)

        if val_result.loss < best_val_loss - 1e-6:
            best_val_loss = val_result.loss
            best_snapshot = {name: value.copy() for name, value in model.params.items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config["training"]["early_stopping_patience"]:
                break

    model.params.update(best_snapshot)
    test_result = _evaluate(model, dataset["test"], batch_size=batch_size)

    train_loss_curve = [row["train_loss"] for row in history]
    val_loss_curve = [row["val_loss"] for row in history]
    smoothed_val = moving_average(val_loss_curve, window=min(3, len(val_loss_curve)))
    convergence_summary = {
        "epochs_ran": len(history),
        "best_val_loss": best_val_loss,
        "final_train_loss": train_loss_curve[-1],
        "final_val_loss": val_loss_curve[-1],
        "final_test_loss": test_result.loss,
        "final_test_accuracy": test_result.accuracy,
        "smoothed_val_loss_tail": smoothed_val[-3:],
        "loss_monotonicity_fraction": float(
            np.mean(np.diff(smoothed_val) <= 0.0) if len(smoothed_val) > 1 else 1.0
        ),
        "attention_entropy": {
            "text": test_result.attention_entropy_text,
            "image": test_result.attention_entropy_image,
            "fusion": test_result.attention_entropy_fusion,
        },
    }

    save_json(output_dir / "summary.json", convergence_summary)
    save_json(
        output_dir / "seed_manifest.json",
        {
            "master_seed": config["seeds"]["master_seed"],
            "dataset_seed": config["seeds"]["dataset_seed"],
            "init_seed": config["seeds"]["init_seed"],
            "training_seed": config["seeds"]["training_seed"],
            "evaluation_seed": config["seeds"]["evaluation_seed"],
            "notes": [
                "Dataset generation, parameter initialization, and minibatch order use distinct RNG streams.",
                "The evaluation path is deterministic because there is no stochastic layer in inference.",
                "Re-running with the same config and bundled NumPy runtime should reproduce metrics bit-for-bit on the same platform.",
            ],
        },
    )

    return {
        "history": history,
        "summary": convergence_summary,
        "dataset_sizes": {name: split.size() for name, split in dataset.items()},
    }

