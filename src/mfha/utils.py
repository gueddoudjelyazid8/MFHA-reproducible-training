from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np


def load_json(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(path: str | Path, payload: Dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def append_jsonl(path: str | Path, payload: Dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


def set_reproducibility_env(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)


def stable_seed_stream(seed_dict: Dict[str, int]) -> Dict[str, np.random.Generator]:
    return {name: np.random.default_rng(seed) for name, seed in seed_dict.items()}


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def cross_entropy_loss(logits: np.ndarray, targets: np.ndarray) -> tuple[float, np.ndarray]:
    probs = softmax(logits, axis=1)
    batch_index = np.arange(targets.shape[0])
    loss = -np.log(probs[batch_index, targets] + 1e-12).mean()
    grad = probs
    grad[batch_index, targets] -= 1.0
    grad /= targets.shape[0]
    return float(loss), grad


def accuracy_from_logits(logits: np.ndarray, targets: np.ndarray) -> float:
    predictions = np.argmax(logits, axis=1)
    return float(np.mean(predictions == targets))


def grad_global_norm(grads: Dict[str, np.ndarray]) -> float:
    total = 0.0
    for grad in grads.values():
        total += float(np.sum(grad * grad))
    return math.sqrt(total)


def clip_gradients(grads: Dict[str, np.ndarray], max_norm: float) -> float:
    before = grad_global_norm(grads)
    if before <= max_norm or before == 0.0:
        return before
    scale = max_norm / before
    for key in grads:
        grads[key] *= scale
    return before


def parameter_norm(params: Dict[str, np.ndarray]) -> float:
    total = 0.0
    for value in params.values():
        total += float(np.sum(value * value))
    return math.sqrt(total)


def update_norm(updates: Dict[str, np.ndarray]) -> float:
    total = 0.0
    for value in updates.values():
        total += float(np.sum(value * value))
    return math.sqrt(total)


def sha256_of_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        digest.update(handle.read())
    return digest.hexdigest()


def moving_average(values: Iterable[float], window: int) -> List[float]:
    values = list(values)
    if not values:
        return []
    result: List[float] = []
    for idx in range(len(values)):
        start = max(0, idx - window + 1)
        result.append(float(np.mean(values[start : idx + 1])))
    return result


def entropy(probabilities: np.ndarray) -> float:
    safe = np.clip(probabilities, 1e-12, 1.0)
    return float(-np.sum(safe * np.log(safe)))

