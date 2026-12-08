import numpy as np
import pytest

from rosehfl.aggregation import EdgeRule, TrustParams, centered_clipping, cloud_aggregate, trust_weights
from rosehfl.weights import flatten

RULES = [EdgeRule("mean"), EdgeRule("trust"), EdgeRule("median"), EdgeRule("trimmed_mean"),
         EdgeRule("krum", krum_f=2), EdgeRule("krum", krum_f=2, krum_m=0), EdgeRule("bucketing"),
         EdgeRule("geomed"), EdgeRule("norm_bound")]


def uploads(n=10, seed=0):
    rng = np.random.default_rng(seed)
    return [[rng.normal(1.0, 0.1, (4, 3)).astype(np.float32), np.array(n, dtype=np.int64)] for _ in range(n)]


def reference():
    return [np.ones((4, 3), dtype=np.float32), np.array(0, dtype=np.int64)]


@pytest.mark.parametrize("rule", RULES, ids=lambda r: f"{r.name}-{r.krum_m}")
def test_rules_keep_layout_and_identical_inputs(rule):
    same = [uploads(1)[0]] * 6
    out = rule(same, [10] * 6, reference=reference(), seed=0)
    assert [w.dtype for w in out] == [w.dtype for w in same[0]]
    assert np.allclose(out[0], same[0][0], atol=1e-6)


@pytest.mark.parametrize("rule", [r for r in RULES if r.name != "mean"], ids=lambda r: f"{r.name}-{r.krum_m}")
def test_robust_rules_bound_one_huge_outlier(rule):
    ups = uploads(10)
    ups[0] = [np.full((4, 3), 1e6, dtype=np.float32), ups[0][1]]
    out = rule(ups, [10] * 10, reference=reference(), seed=0)
    assert np.abs(out[0] - 1.0).max() < 1e5  # the mean would be about 1e5 away


def test_trust_weights_follow_the_capped_formula():
    distances, sizes = np.array([0.1, 0.2, 0.2, 0.3, 50.0]), [100] * 5
    w = trust_weights(distances, sizes)
    raw = trust_weights(distances, sizes, TrustParams(max_weight_factor=5.0))  # cap 5/5 = 1 never binds
    capped = np.minimum(raw, 2.0 / 5)
    assert np.allclose(w, capped / capped.sum())  # alpha'_i = min(alpha_i, lambda/n) / sum_k min(alpha_k, lambda/n)
    assert np.isclose(w.sum(), 1.0) and w[-1] == w.min()


def test_centered_clipping_limits_outlier_distance():
    ups = uploads(5)
    ups[0] = [ups[0][0] + 100.0, ups[0][1]]
    out = centered_clipping(ups, [1] * 5)
    honest = np.mean([u[0] for u in ups[1:]], axis=0)
    assert np.abs(out[0] - honest).max() < 1.0


def test_cloud_drops_non_finite_uploads():
    ups = uploads(4)
    ups[1] = [np.full((4, 3), np.nan, dtype=np.float32), ups[1][1]]
    out, dropped = cloud_aggregate("clip", ups, [1] * 4, fallback=reference())
    assert dropped == 1 and np.all(np.isfinite(flatten(out)))
    out, dropped = cloud_aggregate("mean", [ups[1]], [1], fallback=reference())
    assert dropped == 1 and np.array_equal(out[0], reference()[0])
