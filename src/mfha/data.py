from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterator, Tuple

import numpy as np


@dataclass
class DatasetSplit:
    tokens: np.ndarray
    images: np.ndarray
    labels: np.ndarray

    def size(self) -> int:
        return int(self.labels.shape[0])


def _build_text_prototypes(vocab_size: int, num_classes: int) -> np.ndarray:
    scores = np.zeros((num_classes, vocab_size), dtype=np.float64)
    chunk = vocab_size // num_classes
    for cls in range(num_classes):
        start = cls * chunk
        stop = start + chunk
        scores[cls, start:stop] = 1.0
        scores[cls] -= 0.15
    return scores


def _build_image_prototypes(image_dim: int, num_classes: int, strength: float) -> np.ndarray:
    prototypes = np.zeros((num_classes, image_dim), dtype=np.float64)
    block = image_dim // num_classes
    for cls in range(num_classes):
        start = cls * block
        stop = start + block
        prototypes[cls, start:stop] = strength
        prototypes[cls] -= strength * 0.15
    return prototypes


def make_synthetic_dataset(config: Dict, rng: np.random.Generator) -> Dict[str, DatasetSplit]:
    data_cfg = config["data"]
    num_samples = data_cfg["num_samples"]
    seq_len = data_cfg["seq_len"]
    vocab_size = data_cfg["vocab_size"]
    image_dim = data_cfg["image_regions"] * data_cfg["region_dim"]
    num_classes = data_cfg["num_classes"]
    text_strength = data_cfg["text_signal_strength"]
    image_strength = data_cfg["image_signal_strength"]
    noise_scale = data_cfg["noise_scale"]

    text_proto = _build_text_prototypes(vocab_size, num_classes)
    image_proto = _build_image_prototypes(image_dim, num_classes, image_strength)

    tokens = np.zeros((num_samples, seq_len), dtype=np.int64)
    images = np.zeros((num_samples, image_dim), dtype=np.float64)
    labels = np.zeros(num_samples, dtype=np.int64)

    for idx in range(num_samples):
        label = int(rng.integers(0, num_classes))
        labels[idx] = label

        text_logits = text_proto[label] * text_strength + rng.normal(0.0, 0.25, size=vocab_size)
        text_probs = np.exp(text_logits - text_logits.max())
        text_probs /= text_probs.sum()
        tokens[idx] = rng.choice(vocab_size, size=seq_len, replace=True, p=text_probs)

        base_image = image_proto[label].copy()
        auxiliary_label = (label + 1) % num_classes
        base_image += 0.2 * image_proto[auxiliary_label]
        images[idx] = base_image + rng.normal(0.0, noise_scale, size=image_dim)

    permutation = rng.permutation(num_samples)
    tokens = tokens[permutation]
    images = images[permutation]
    labels = labels[permutation]

    train_stop = int(num_samples * data_cfg["train_fraction"])
    val_stop = train_stop + int(num_samples * data_cfg["val_fraction"])

    return {
        "train": DatasetSplit(tokens[:train_stop], images[:train_stop], labels[:train_stop]),
        "val": DatasetSplit(tokens[train_stop:val_stop], images[train_stop:val_stop], labels[train_stop:val_stop]),
        "test": DatasetSplit(tokens[val_stop:], images[val_stop:], labels[val_stop:]),
    }


def iterate_minibatches(
    split: DatasetSplit,
    batch_size: int,
    rng: np.random.Generator,
    shuffle: bool,
) -> Iterator[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    indices = np.arange(split.size())
    if shuffle:
        rng.shuffle(indices)
    for start in range(0, split.size(), batch_size):
        batch_idx = indices[start : start + batch_size]
        yield split.tokens[batch_idx], split.images[batch_idx], split.labels[batch_idx]

