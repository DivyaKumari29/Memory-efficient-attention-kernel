import numpy as np
import pytest
from reference.attention import naive_attention, tiled_attention

@pytest.mark.parametrize("n", [1, 31, 32, 33, 100, 257])
@pytest.mark.parametrize("tile", [1, 16, 32, 64])
@pytest.mark.parametrize("causal", [False, True])
def test_tiled_matches_naive(n, tile, causal):
    rng = np.random.default_rng(0)
    Q, K, V = (rng.standard_normal((n, 64)).astype(np.float32) for _ in range(3))
    ref = naive_attention(Q, K, V, causal)
    got = tiled_attention(Q, K, V, tile, causal)
    assert np.isfinite(got).all()
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-5)
