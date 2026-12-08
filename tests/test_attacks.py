import numpy as np

from rosehfl import attacks
from rosehfl.aggregation import EdgeRule, cloud_aggregate
from rosehfl.weights import flatten


def uploads(n=10, seed=0):
    rng = np.random.default_rng(seed)
    return [[rng.normal(1.0, 0.1, (5,)).astype(np.float32), np.array(7, dtype=np.int64)] for _ in range(n)]


def test_byzantine_selection_is_seeded():
    a = attacks.select_byzantine_clients(30, 0.2, 42)
    assert a == attacks.select_byzantine_clients(30, 0.2, 42) and len(a) == 6 and a == sorted(a)
    assert attacks.select_byzantine_clients(30, 0.0, 42) == []


def test_flips_change_float_layers_only():
    w, r = uploads(1)[0], [np.ones(5, dtype=np.float32), np.array(0, dtype=np.int64)]
    assert np.array_equal(attacks.sign_flip(w)[0], -w[0]) and attacks.sign_flip(w)[1] == 7
    assert np.allclose(attacks.update_flip(w, r)[0], 2 * r[0] - w[0])
    assert np.allclose(attacks.flipped_edge_upload(w, r, 4.0)[0], r[0] - 4 * (w[0] - r[0]))


def test_alie_default_shift():
    # Baruch et al.: N = 30 with 6 attackers gives s = 10, z = Phi^-1(20 / 30)
    assert np.isclose(attacks.alie_default_shift(30, 6), 0.4307, atol=1e-4)


def test_minmax_stays_within_bound():
    ups = uploads(8)
    crafted = attacks.minmax_upload(ups, "minmax")
    flats = np.stack([flatten(u) for u in ups])
    worst_pair = max(np.sum((a - b) ** 2) for a in flats for b in flats)
    assert max(np.sum((flatten(crafted) - f) ** 2) for f in flats) <= worst_pair * (1 + 1e-6)
    assert crafted[1] == 7


def test_tailored_attacks_return_the_most_damaging_candidate():
    ups, ref = uploads(6), uploads(1, seed=9)[0]
    rule = lambda c: EdgeRule("mean")(c, [1] * len(c), reference=ref, seed=0)  # noqa: E731
    crafted = attacks.tailored_client_upload(ups, [True, False, False, False, False, False], ref, rule)
    assert crafted is not None
    cloud = lambda c: cloud_aggregate("mean", c, [1] * len(c), ref)[0]  # noqa: E731
    out = attacks.tailored_edge_uploads(ups, [1] * 6, [0], ref, cloud)
    target = flatten(cloud(ups[1:]))
    at_reference = [ref] + ups[1:]  # gamma = 0: the compromised edge sends the cloud model back
    assert np.linalg.norm(flatten(cloud(out)) - target) >= np.linalg.norm(flatten(cloud(at_reference)) - target)
