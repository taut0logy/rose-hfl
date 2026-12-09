"""Aggregation rules for the edge servers and the cloud.

Every rule takes the uploads of one group, each a list of arrays in state-dict
order, and returns the aggregate in the same layout. Section V of the paper
defines the trust rule (edge) and median-centered clipping (cloud); the other
edge rules are the baselines of Sections VII-B and VII-C.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .weights import Weights, flatten, is_float, unflatten, weighted_average

EDGE_RULES = ("mean", "trust", "median", "trimmed_mean", "krum", "bucketing", "geomed", "norm_bound")
CLOUD_RULES = ("mean", "median", "clip")


# ---------------------------------------------------------------------------
# Edge rules
# ---------------------------------------------------------------------------

def mean(uploads: Sequence[Weights], sizes: Sequence[int]) -> Weights:
    """Data-weighted mean (FedAvg)."""
    return weighted_average(uploads, [float(s) for s in sizes])


def coordinate_median(uploads: Sequence[Weights]) -> Weights:
    return [
        np.median(np.stack([u[i] for u in uploads]), axis=0).astype(uploads[0][i].dtype)
        for i in range(len(uploads[0]))
    ]


def trimmed_mean(uploads: Sequence[Weights], trim_ratio: float) -> Weights:
    """Coordinate-wise mean after dropping the ``trim_ratio`` largest and smallest values."""
    n = len(uploads)
    trim = int(np.floor(trim_ratio * n))
    if 2 * trim >= n:
        return coordinate_median(uploads)
    out = []
    for i in range(len(uploads[0])):
        stacked = np.sort(np.stack([u[i].astype(np.float64) for u in uploads]), axis=0)
        out.append(stacked[trim:n - trim].mean(axis=0).astype(uploads[0][i].dtype))
    return out


def krum(uploads: Sequence[Weights], f: int, m: int) -> Weights:
    """Krum (m = 1) or Multi-Krum: average of the m uploads with the lowest Krum score."""
    n = len(uploads)
    if n <= f + 2:
        return coordinate_median(uploads)
    flats = np.stack([flatten(u) for u in uploads])
    distances = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            distances[i, j] = distances[j, i] = float(np.sum((flats[i] - flats[j]) ** 2))
    neighbours = max(1, n - f - 2)
    scores = np.array([np.sort(distances[i])[1:neighbours + 1].sum() for i in range(n)])
    chosen = [uploads[int(i)] for i in np.argsort(scores)[:max(1, m)]]
    if len(chosen) == 1:
        return [layer.copy() for layer in chosen[0]]
    return weighted_average(chosen, [1.0] * len(chosen))


def geometric_median(uploads: Sequence[Weights], sizes: Sequence[int],
                     iters: int = 100, smoothing: float = 1e-6, tol: float = 1e-7) -> Weights:
    """Data-weighted geometric median by smoothed Weiszfeld iterations (RFA, Pillutla et al.)."""
    flats = np.stack([flatten(u) for u in uploads])
    a = np.asarray(sizes, dtype=np.float64)
    a = a / a.sum()
    z = (a[:, None] * flats).sum(axis=0)
    for _ in range(iters):
        beta = a / np.maximum(np.linalg.norm(flats - z, axis=1), smoothing)
        z_new = (beta[:, None] * flats).sum(axis=0) / beta.sum()
        converged = np.linalg.norm(z_new - z) <= tol * max(1.0, np.linalg.norm(z))
        z = z_new
        if converged:
            break
    return unflatten(z, uploads[0], coordinate_median(uploads))


def bucketing(uploads: Sequence[Weights], sizes: Sequence[int], bucket_size: int, seed: int) -> Weights:
    """Bucketing (Karimireddy et al.): shuffle, average buckets of ``bucket_size``, take the coordinate median."""
    order = np.random.default_rng(seed).permutation(len(uploads))
    buckets = []
    for start in range(0, len(uploads), bucket_size):
        idx = order[start:start + bucket_size]
        buckets.append(weighted_average([uploads[i] for i in idx], [float(sizes[i]) for i in idx]))
    return coordinate_median(buckets)


def norm_bounding(uploads: Sequence[Weights], sizes: Sequence[int], reference: Weights) -> Weights:
    """Norm bounding (Sun et al.): scale each update down to at most the median update norm."""
    ref = flatten(reference)
    norms = np.array([np.linalg.norm(flatten(u) - ref) for u in uploads])
    bound = float(np.median(norms))
    clipped = []
    for u, norm in zip(uploads, norms):
        factor = min(1.0, bound / norm) if norm > 0 else 1.0
        clipped.append([(r + (layer - r) * factor).astype(layer.dtype) if is_float(layer) else layer
                        for layer, r in zip(u, reference)])
    return weighted_average(clipped, [float(s) for s in sizes])


@dataclass(frozen=True)
class TrustParams:
    """Constants of the trust rule, named as in Section V-A."""

    prior_strength: float = 2.0    # a_0
    cap_quantile: float = 0.9      # q is this quantile of the distances
    size_exponent: float = 0.5     # eta
    epsilon: float = 1e-6
    max_weight_factor: float = 2.0  # lambda: no client gets more than lambda / n


def trust_weights(distances: np.ndarray, sizes: Sequence[int], params: TrustParams = TrustParams()) -> np.ndarray:
    """Weights alpha'_i of Eqs. (4)-(6) for uploads at the given distances from the group median."""
    n = len(distances)
    capped = np.minimum(distances, float(np.quantile(distances, params.cap_quantile))) if n >= 2 else distances
    a0 = params.prior_strength
    b0 = max(float(np.median(capped ** 2)), 1e-12) * (a0 - 1.0)
    sigma2 = ((n - 1) * distances ** 2 + 2.0 * b0) / (n + 2.0 * a0 - 2.0)
    # Log domain without a floor: a floor would cap how small a distant upload's weight can get and
    # break the 1/distance decay of its pull (Proposition 1).
    logits = params.size_exponent * np.log(np.asarray(sizes, dtype=np.float64) + params.epsilon)
    logits -= np.log(sigma2 + params.epsilon)
    logits -= logits.max()
    alpha = np.exp(logits)
    alpha /= alpha.sum() + 1e-12
    cap = params.max_weight_factor / n
    if (alpha > cap).any():
        alpha = np.minimum(alpha, cap)
        alpha /= alpha.sum() + 1e-12
    return alpha


def trust_rule(uploads: Sequence[Weights], sizes: Sequence[int], params: TrustParams = TrustParams()) -> Weights:
    """Edge rule of Section V-A (Algorithm 2): weight each upload by its distance to the coordinate-wise median."""
    center = flatten(coordinate_median(uploads))
    distances = np.array([np.linalg.norm(flatten(u) - center) for u in uploads])
    return weighted_average(uploads, trust_weights(distances, sizes, params).tolist())


@dataclass(frozen=True)
class EdgeRule:
    """An edge aggregation rule and its parameters."""

    name: str = "mean"
    trim_ratio: float = 0.2
    krum_f: int = 1
    krum_m: int = 1          # 0 means n - f (Multi-Krum over all but f uploads)
    bucket_size: int = 2

    def __post_init__(self) -> None:
        if self.name not in EDGE_RULES:
            raise ValueError(f"unknown edge rule {self.name!r}; choose from {EDGE_RULES}")

    def __call__(self, uploads: Sequence[Weights], sizes: Sequence[int], *, reference: Weights, seed: int) -> Weights:
        """Aggregate one edge round. ``reference`` is the model the uploads started from (norm bounding)
        and ``seed`` drives the bucket shuffle of bucketing."""
        if self.name == "mean":
            return mean(uploads, sizes)
        if self.name == "trust":
            return trust_rule(uploads, sizes)
        if self.name == "median":
            return coordinate_median(uploads)
        if self.name == "trimmed_mean":
            return trimmed_mean(uploads, self.trim_ratio)
        if self.name == "krum":
            m = self.krum_m if self.krum_m > 0 else max(1, len(uploads) - self.krum_f)
            return krum(uploads, self.krum_f, m)
        if self.name == "bucketing":
            return bucketing(uploads, sizes, self.bucket_size, seed)
        if self.name == "geomed":
            return geometric_median(uploads, sizes)
        return norm_bounding(uploads, sizes, reference)


# ---------------------------------------------------------------------------
# Cloud rules
# ---------------------------------------------------------------------------

def centered_clipping(uploads: Sequence[Weights], sizes: Sequence[int]) -> Weights:
    """Cloud rule of Section V-B (Algorithm 3): clip every edge upload to the median distance around the
    coordinate-wise median, then take the data-weighted mean."""
    center = [np.median(np.stack(layers), axis=0) for layers in zip(*uploads)]
    float_layers = [is_float(layer) for layer in uploads[0]]
    distances = [
        float(np.sqrt(sum(np.sum((w.astype(np.float64) - c) ** 2)
                          for w, c, f in zip(u, center, float_layers) if f)))
        for u in uploads
    ]
    radius = float(np.median(distances))
    factors = [min(1.0, radius / d) if d > 0 else 1.0 for d in distances]
    clipped = [
        [(c + (w - c) * factor).astype(w.dtype, copy=False) if f else w
         for w, c, f in zip(u, center, float_layers)]
        for u, factor in zip(uploads, factors)
    ]
    return weighted_average(clipped, sizes)


def cloud_aggregate(rule: str, uploads: Sequence[Weights], sizes: Sequence[int],
                    fallback: Weights) -> tuple[Weights, int]:
    """Apply a cloud rule after dropping edge uploads with non-finite values.

    Returns the new cloud model and the number of dropped uploads. If every upload is dropped the
    cloud keeps ``fallback``. Median and clipping need three edges; with fewer, the cloud takes the mean.
    """
    finite = [all(np.all(np.isfinite(layer)) for layer in u) for u in uploads]
    dropped = finite.count(False)
    if dropped == len(uploads):
        return fallback, dropped
    uploads = [u for u, ok in zip(uploads, finite) if ok]
    sizes = [s for s, ok in zip(sizes, finite) if ok]
    if rule == "median" and len(uploads) >= 3:
        return coordinate_median(uploads), dropped
    if rule == "clip" and len(uploads) >= 3:
        return centered_clipping(uploads, sizes), dropped
    return weighted_average(uploads, sizes), dropped
