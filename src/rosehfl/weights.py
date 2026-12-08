"""Models as lists of NumPy arrays, one array per state-dict entry.

This is the format Flower moves between clients and servers. Integer entries
(BatchNorm batch counters) travel with the model but are bookkeeping, not
parameters, so they never enter a distance.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

Weights = list[np.ndarray]


def is_float(layer: np.ndarray) -> bool:
    return np.issubdtype(np.asarray(layer).dtype, np.floating)


def flatten(weights: Sequence[np.ndarray]) -> np.ndarray:
    """Concatenate the floating-point entries into one float64 vector."""
    layers = [layer for layer in weights if is_float(layer)] or list(weights)
    return np.concatenate([np.asarray(layer, dtype=np.float64).ravel() for layer in layers])


def unflatten(flat: np.ndarray, template: Sequence[np.ndarray], fallback: Sequence[np.ndarray]) -> Weights:
    """Inverse of :func:`flatten`: float entries from ``flat``, integer entries copied from ``fallback``."""
    out: Weights = []
    offset = 0
    has_float = any(is_float(layer) for layer in template)
    for layer, other in zip(template, fallback):
        if is_float(layer) or not has_float:
            size = int(np.prod(layer.shape)) if layer.shape else 1
            out.append(flat[offset:offset + size].reshape(layer.shape).astype(layer.dtype))
            offset += size
        else:
            out.append(np.asarray(other).copy())
    return out


def weighted_average(weights_list: Sequence[Sequence[np.ndarray]], coefficients: Sequence[float]) -> Weights:
    """Average of models with the given (unnormalized) coefficients, accumulated in float64."""
    total = float(sum(coefficients))
    if total <= 0.0:
        raise ValueError("weighted_average: coefficients sum to zero")
    first = weights_list[0]
    acc = [np.zeros_like(layer, dtype=np.float64) for layer in first]
    for weights, coefficient in zip(weights_list, coefficients):
        fraction = float(coefficient) / total
        for i, layer in enumerate(weights):
            acc[i] += layer.astype(np.float64) * fraction
    return [layer.astype(first[i].dtype) for i, layer in enumerate(acc)]
