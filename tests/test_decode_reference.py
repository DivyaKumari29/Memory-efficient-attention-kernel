import numpy as np
import pytest
from reference.decode import decode_reference, split_decode

@pytest.mark.parametrize("n,length", [(1, 1), (7, 7), (300, 300), (1000, 777), (1024, 1), (512, 0)])
@pytest.mark.parametrize("chunk", [1, 64, 256, 300, 4096])
def test_split_matches_plain(n, length, chunk):
    rng = np.random.default_rng(1)
    q = rng.standard_normal(64).astype(np.float32)
    K, V = (rng.standard_normal((n, 64)).astype(np.float32) for _ in range(2))
    ref = decode_reference(q, K, V, length)
    got = split_decode(q, K, V, length, chunk)
    assert np.isfinite(got).all()
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-5)

def test_large_scores_stay_finite():
    rng = np.random.default_rng(2)
    q = (rng.standard_normal(64) * 30).astype(np.float32)
    K, V = (rng.standard_normal((600, 64)).astype(np.float32) for _ in range(2))
    got = split_decode(q, K, V, 600, 128)
    assert np.isfinite(got).all()
    np.testing.assert_allclose(got, decode_reference(q, K, V), rtol=1e-3, atol=1e-4)


def test_grouped_query_head_mapping():
    """Query head h reading K/V head h // g equals attention on repeated K/V (CPU check of the mapping)."""
    import numpy as np
    from reference.decode import decode_reference, split_decode
    rng = np.random.default_rng(0)
    H, Hkv, N, d = 8, 2, 300, 64
    g = H // Hkv
    q = rng.standard_normal((H, d)).astype(np.float32)
    K = rng.standard_normal((Hkv, N, d)).astype(np.float32)
    V = rng.standard_normal((Hkv, N, d)).astype(np.float32)
    for h in range(H):
        kvh = h // g
        expanded_K = np.repeat(K, g, axis=0)[h]
        expanded_V = np.repeat(V, g, axis=0)[h]
        want = decode_reference(q[h], expanded_K, expanded_V, N)
        got = split_decode(q[h], K[kvh], V[kvh], N, 64)
        assert np.allclose(got, want, atol=1e-5)
