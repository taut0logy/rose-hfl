"""Byzantine clients and compromised edge servers (Section III-E).

Non-colluding client attacks corrupt one upload and run on the client.
Colluding client attacks see every upload of their edge and craft one shared
upload, so they are simulated where those uploads meet, before compression.
Compromised edge servers replace their upload to the cloud. All attacks change
floating-point entries only and leave integer buffers intact.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from statistics import NormalDist

import numpy as np

from .weights import Weights, flatten, is_float, unflatten, weighted_average

CLIENT_ATTACKS = ("none", "sign_flip", "update_flip", "alie", "minmax", "minsum", "tailored")
COLLUDING_ATTACKS = ("alie", "minmax", "minsum", "tailored")
EDGE_ATTACKS = ("none", "flip", "scaled_flip", "tailored", "rop")

# Scales searched by the tailored attacks: 19 points from 0.1 to 100, plus 0.
TAILOR_GRID = (0.0,) + tuple(float(x) for x in np.geomspace(0.1, 100.0, 19))

# ROP defaults of Ozfatura et al. (lambda = 0.9, rho = 1) and the angles they report.
ROP_LAMBDA = 0.9
ROP_RHO = 1.0
ROP_ANGLES_DEG = (90.0, 120.0, 135.0)

Rule = Callable[[list[Weights]], Weights]


def select_byzantine_clients(num_clients: int, fraction: float, seed: int) -> list[int]:
    """The ceil(fraction * N) Byzantine clients, drawn uniformly per seed before planning."""
    if fraction <= 0:
        return []
    k = min(int(np.ceil(num_clients * fraction)), num_clients)
    return sorted(np.random.RandomState(seed).choice(num_clients, size=k, replace=False).tolist())


# ---------------------------------------------------------------------------
# Non-colluding client attacks (applied by the client to its own upload)
# ---------------------------------------------------------------------------

def sign_flip(weights: Weights) -> Weights:
    """Send -w."""
    return [(-w).astype(w.dtype) if is_float(w) else w for w in weights]


def update_flip(weights: Weights, reference: Weights) -> Weights:
    """Send r - (w - r): the local update reversed around the model r it started from."""
    return [(r - (w - r)).astype(w.dtype) if is_float(w) else w for w, r in zip(weights, reference)]


# ---------------------------------------------------------------------------
# Colluding client attacks (crafted from all uploads of one edge)
# ---------------------------------------------------------------------------

def alie_default_shift(num_clients: int, num_byzantine: int) -> float:
    """z_max of Baruch et al.: the largest shift that keeps the crafted upload inside the majority."""
    s = num_clients // 2 + 1 - num_byzantine
    return float(NormalDist().inv_cdf(min((num_clients - s) / num_clients, 0.999)))


def alie_upload(uploads: Sequence[Weights], z: float) -> Weights:
    """ALIE (Baruch et al.): coordinate-wise mean - z * std of the edge's uploads."""
    return [
        (np.mean(layers, axis=0) - z * np.std(layers, axis=0)).astype(layers[0].dtype)
        if is_float(layers[0]) else np.asarray(layers[0]).copy()
        for layers in zip(*uploads)
    ]


def minmax_upload(uploads: Sequence[Weights], objective: str, iters: int = 60) -> Weights:
    """Min-Max or Min-Sum (Shejwalkar and Houmansadr): mean + gamma * p, with p the unit
    inverse-std direction and gamma as large as the objective allows, found by bisection.

    Min-Max keeps the crafted upload's largest distance to any upload within the largest pairwise
    distance; Min-Sum keeps its summed squared distance within the largest such sum of any upload.
    """
    float_idx = [i for i, w in enumerate(uploads[0]) if is_float(w)]
    flats = np.stack([np.concatenate([np.asarray(u[i], dtype=np.float64).ravel() for i in float_idx])
                      for u in uploads])
    mu = flats.mean(axis=0)
    p = -flats.std(axis=0)
    norm = float(np.linalg.norm(p))
    gamma = 0.0
    if len(flats) >= 2 and norm > 0:
        p /= norm
        sq = (flats * flats).sum(axis=1)
        d2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * flats @ flats.T, 0.0)
        if objective == "minsum":
            bound = float(d2.sum(axis=1).max())
            score = lambda m: float(((flats - m) ** 2).sum())  # noqa: E731
        else:
            bound = float(d2.max())
            score = lambda m: float(((flats - m) ** 2).sum(axis=1).max())  # noqa: E731
        lo = 0.0
        hi = float(np.sqrt(((flats - mu) ** 2).sum(axis=1).max())) + float(np.sqrt(bound)) + 1e-12
        if objective == "minsum":
            hi += float(np.sqrt(bound))
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            if score(mu + mid * p) <= bound:
                lo = mid
            else:
                hi = mid
        gamma = lo
    crafted = mu + gamma * p
    out = [np.asarray(w).copy() for w in uploads[0]]
    offset = 0
    for i in float_idx:
        shape, dtype = uploads[0][i].shape, uploads[0][i].dtype
        size = int(np.prod(shape)) if len(shape) else 1
        out[i] = crafted[offset:offset + size].reshape(shape).astype(dtype)
        offset += size
    return out


def tailored_client_upload(uploads: Sequence[Weights], byzantine: Sequence[bool], reference: Weights,
                           edge_rule: Rule) -> Weights:
    """Aggregation-tailored attack (after Shejwalkar and Houmansadr): every attacker in the edge sends
    r + (1 - gamma) * mu, with mu the mean update of the edge's uploads and gamma chosen from
    TAILOR_GRID to push the edge rule's output farthest from r + mu."""
    r = flatten(reference)
    mu = np.mean([flatten(u) for u in uploads], axis=0) - r
    target = r + mu
    best, best_damage = None, -1.0
    for gamma in TAILOR_GRID:
        crafted = unflatten(r + (1.0 - gamma) * mu, uploads[0], uploads[0])
        candidate = [crafted if bad else u for u, bad in zip(uploads, byzantine)]
        damage = float(np.linalg.norm(flatten(edge_rule(candidate)) - target))
        if not np.isfinite(damage):
            damage = float("inf")  # a non-finite aggregate is the attacker's best outcome
        if best is None or damage > best_damage:
            best, best_damage = crafted, damage
    return best


# ---------------------------------------------------------------------------
# Compromised edge servers (replace their upload to the cloud)
# ---------------------------------------------------------------------------

def flipped_edge_upload(upload: Weights, global_model: Weights, scale: float) -> Weights:
    """g - s * (x_e - g): the edge's cycle update reversed and scaled (s = 1 flip, s = 4 scaled flip)."""
    return [(g - scale * (w - g)).astype(w.dtype, copy=False) if is_float(w) else w
            for w, g in zip(upload, global_model)]


def _most_damaging(candidates, cloud_rule: Rule, target: np.ndarray) -> list[Weights]:
    """The candidate set of edge uploads that moves the cloud output farthest from ``target``."""
    best, best_damage = None, -1.0
    for uploads in candidates:
        damage = float(np.linalg.norm(flatten(cloud_rule(uploads)) - target))
        if not np.isfinite(damage):
            damage = float("inf")
        if damage > best_damage:
            best, best_damage = uploads, damage
    return best


def tailored_edge_uploads(uploads: list[Weights], sizes: Sequence[int], attacked: Sequence[int],
                          global_model: Weights, cloud_rule: Rule) -> list[Weights]:
    """Compromised edges send g - gamma * (x_e - g), with gamma from TAILOR_GRID chosen to push the
    cloud rule's output farthest from the honest edges' data-weighted mean."""
    honest = [i for i in range(len(uploads)) if i not in set(attacked)] or list(range(len(uploads)))
    target = flatten(weighted_average([uploads[i] for i in honest], [sizes[i] for i in honest]))

    def candidates():
        for gamma in TAILOR_GRID:
            out = list(uploads)
            for i in attacked:
                out[i] = [(r - gamma * (w - r)).astype(w.dtype) if is_float(w) else w
                          for w, r in zip(uploads[i], global_model)]
            yield out

    return _most_damaging(candidates(), cloud_rule, target)


def rop_edge_uploads(uploads: list[Weights], sizes: Sequence[int], attacked: Sequence[int],
                     global_model: Weights, previous_update: np.ndarray | None, cloud_rule: Rule,
                     encode: Callable[[Weights], Weights]) -> list[Weights]:
    """Relocated orthogonal perturbation (ROP; Ozfatura et al., Alg. 3), sent by compromised edges.

    In update space around the cloud model g: m_bar is the honest edges' mean update, m_tilde the
    previous cloud update (m_bar in the first attacked cycle), m_hat = lam * m_tilde + (1 - lam) * m_bar,
    p_hat the all-ones vector with its m_hat component removed, and the attack update is
    z * (sin(a) p_hat + cos(a) m_hat / |m_hat|) + rho * m_tilde + (1 - rho) * m_bar.
    The paper fixes z = 1 for its gradient scale; here z = s * |m_bar|, and the angle a and the scale s
    are searched over ROP_ANGLES_DEG x TAILOR_GRID like the tailored attack. Every candidate is
    encoded exactly like an honest edge upload before it is scored.
    """
    g = flatten(global_model)
    honest = [i for i in range(len(uploads)) if i not in set(attacked)] or list(range(len(uploads)))
    m_bar = flatten(weighted_average([uploads[i] for i in honest], [sizes[i] for i in honest])) - g
    usable = previous_update is not None and previous_update.shape == m_bar.shape and np.all(np.isfinite(previous_update))
    m_tilde = previous_update if usable else m_bar
    m_hat = ROP_LAMBDA * m_tilde + (1.0 - ROP_LAMBDA) * m_bar
    norm_hat = float(np.linalg.norm(m_hat))
    p_hat = np.ones_like(m_hat)
    u_hat = np.zeros_like(m_hat)
    if norm_hat > 0:
        u_hat = m_hat / norm_hat
        p_hat = p_hat - float(p_hat @ u_hat) * u_hat
    norm_p = float(np.linalg.norm(p_hat))
    p_hat = p_hat / norm_p if norm_p > 0 else p_hat
    base = ROP_RHO * m_tilde + (1.0 - ROP_RHO) * m_bar
    scale = float(np.linalg.norm(m_bar)) or 1.0
    target = g + m_bar

    def candidates():
        for angle in ROP_ANGLES_DEG:
            a = np.deg2rad(angle)
            delta = np.sin(a) * p_hat + np.cos(a) * u_hat
            for s in TAILOR_GRID:
                flat = g + s * scale * delta + base
                out = list(uploads)
                for i in attacked:
                    out[i] = encode(unflatten(flat, uploads[i], uploads[i]))
                yield out

    return _most_damaging(candidates(), cloud_rule, target)
