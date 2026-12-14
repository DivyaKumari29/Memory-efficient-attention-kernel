import numpy as np

def naive_attention(Q, K, V, causal=False):
    S = (Q @ K.T) / np.sqrt(Q.shape[1], dtype=np.float32)
    if causal:
        allowed = np.tri(*S.shape, dtype=bool)
        S = np.where(allowed, S, -np.inf)
    S = S - S.max(axis=1, keepdims=True)
    P = np.exp(S)
    return (P @ V) / P.sum(axis=1, keepdims=True)

def tiled_attention(Q, K, V, tile=32, causal=False):
    nq, d = Q.shape
    nk, dv = V.shape
    out = np.zeros((nq, dv), dtype=np.float32)
    scale = 1 / np.sqrt(d, dtype=np.float32)
    for q0 in range(0, nq, tile):
        q = Q[q0:q0 + tile]
        rows = len(q)
        m = np.full((rows, 1), -np.inf, dtype=np.float32)
        l = np.zeros((rows, 1), dtype=np.float32)
        o = np.zeros((rows, dv), dtype=np.float32)
        for k0 in range(0, nk, tile):
            if causal and k0 >= q0 + rows:
                break
            k, v = K[k0:k0 + tile], V[k0:k0 + tile]
            S = (q @ k.T) * scale
            if causal:
                i = np.arange(q0, q0 + rows)[:, None]
                j = np.arange(k0, k0 + len(k))[None, :]
                S = np.where(j <= i, S, -np.inf)
            m_new = np.maximum(m, S.max(axis=1, keepdims=True))
            alpha = np.exp(m - m_new)
            P = np.exp(S - m_new)
            l = alpha * l + P.sum(axis=1, keepdims=True)
            o = alpha * o + P @ v
            m = m_new
        out[q0:q0 + rows] = o / l
    return out
