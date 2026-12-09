"""Error-feedback top-k sparsification of model updates (Section III-C).

A sender compresses ``target - reference`` plus its residual from earlier
rounds. Each compressed layer keeps its k largest-magnitude entries as fp16
values with int32 indices; the rest goes back into the residual. Layers listed
as dense (BatchNorm and the classifier head), integer buffers and scalars are
sent in full.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .weights import Weights


@dataclass
class Compressed:
    weights: Weights        # the model the receiver reconstructs
    residuals: Weights      # error-feedback memory for the sender's next upload
    payload_bytes: int      # bytes on the wire


def dense_bytes(weights: Sequence[np.ndarray]) -> int:
    return int(sum(layer.nbytes for layer in weights))


def compress_update(reference: Sequence[np.ndarray], target: Sequence[np.ndarray], keep_ratio: float,
                    residuals: Sequence[np.ndarray] | None, dense_layers: set[int]) -> Compressed:
    if residuals is None:
        residuals = [np.zeros(layer.shape, dtype=np.float32) for layer in target]
    ratio = float(np.clip(keep_ratio, 0.0, 1.0))
    weights: Weights = []
    new_residuals: Weights = []
    payload = 0
    for i, (ref, tgt, res) in enumerate(zip(reference, target, residuals)):
        combined = tgt.astype(np.float32) - ref.astype(np.float32) + np.asarray(res, dtype=np.float32)
        flat = combined.reshape(-1)
        nonzero = np.count_nonzero(flat)
        k = max(1, min(int(np.ceil(ratio * flat.size)), nonzero))
        dense = (i in dense_layers or not np.issubdtype(tgt.dtype, np.floating)
                 or ref.size <= 1 or ratio >= 1.0 or (nonzero > 0 and ratio > 0.0 and k >= flat.size))
        if dense:
            sent = combined.astype(tgt.dtype, copy=False)
            residual = np.zeros_like(combined, dtype=np.float32)
            payload += sent.nbytes
        else:
            kept = np.zeros_like(flat, dtype=np.float32)
            if nonzero > 0 and ratio > 0.0:
                chosen = np.sort(np.argpartition(np.abs(flat), -k)[-k:].astype(np.int32, copy=False))
                values = flat[chosen].astype(np.float16)
                kept[chosen.astype(np.int64)] = values.astype(np.float32)
                payload += values.nbytes + chosen.nbytes
            payload += np.asarray(tgt.shape, dtype=np.int32).nbytes
            sent = kept.reshape(tgt.shape).astype(tgt.dtype, copy=False)
            residual = (combined - sent.astype(np.float32)).astype(np.float32, copy=False)
        weights.append(ref + sent)
        new_residuals.append(residual.copy())
    return Compressed(weights, new_residuals, int(payload))


def payload_ratio(initial: Sequence[np.ndarray], keep_ratio: float, dense_layers: set[int]) -> float:
    """Compressed bytes over dense bytes for one upload, used to price links when planning.

    Measured on a random update of the model, so every entry is nonzero and every
    compressed layer keeps exactly its top-k entries.
    """
    rng = np.random.default_rng(0)
    target = [w + rng.standard_normal(w.shape).astype(w.dtype) if np.issubdtype(w.dtype, np.floating) else w
              for w in initial]
    sent = compress_update(initial, target, keep_ratio, None, dense_layers).payload_bytes
    return sent / dense_bytes(initial)
