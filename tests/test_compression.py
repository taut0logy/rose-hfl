import numpy as np

from rosehfl.compression import compress_update, dense_bytes, payload_ratio


def model(seed=0):
    rng = np.random.default_rng(seed)
    return [rng.standard_normal((20, 10)).astype(np.float32), rng.standard_normal(10).astype(np.float32),
            np.array(3, dtype=np.int64)]


def test_error_feedback_loses_nothing():
    ref, tgt = model(0), model(1)
    res = [np.full(w.shape, 0.01, dtype=np.float32) for w in ref]
    c = compress_update(ref, tgt, 0.15, res, dense_layers=set())
    for r, t, old, sent, new in zip(ref, tgt, res, c.weights, c.residuals):
        if np.issubdtype(t.dtype, np.floating):
            # what was sent plus what is kept back equals the update plus the old residual (up to fp16 rounding)
            assert np.allclose((sent - r) + new, (t - r) + old, atol=1e-2)


def test_topk_payload_and_dense_layers():
    ref, tgt = model(0), model(1)
    c = compress_update(ref, tgt, 0.15, None, dense_layers={1})
    k = int(np.ceil(0.15 * 200))
    assert np.count_nonzero(c.weights[0] - ref[0]) == k
    assert np.allclose(c.weights[1], tgt[1], atol=1e-6)  # dense layer sent in full
    assert np.array_equal(c.weights[2], tgt[2])          # integer buffer sent in full
    expected = k * (2 + 4) + 2 * 4 + tgt[1].nbytes + tgt[2].nbytes  # fp16 values, int32 indices, int32 shape
    assert c.payload_bytes == expected


def test_payload_ratio_is_below_one():
    m = model()
    assert 0 < payload_ratio(m, 0.15, set()) < 0.3
    assert dense_bytes(m) == sum(w.nbytes for w in m)
