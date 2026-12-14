"""CPU model of split-sequence (FlashDecoding-style) decoding for ONE query.

Mirrors the CUDA kernels: every split makes a partial (m, l, o), a merge step
combines them. Used to test the algorithm without a GPU.
"""
import numpy as np

def decode_reference(q, K, V, length=None):
    """Plain attention for one query vector q[d] over K[:length], V[:length]."""
    L = len(K) if length is None else length
    if L == 0:
        return np.zeros(V.shape[1], dtype=np.float32)
    s = (K[:L] @ q) / np.sqrt(q.shape[0], dtype=np.float32)
    p = np.exp(s - s.max())
    return (p @ V[:L]) / p.sum()

def split_decode(q, K, V, length, chunk, tile=256):
    """Same math as the GPU kernels: partial results per split, then merge."""
    d = q.shape[0]
    scale = 1 / np.sqrt(d, dtype=np.float32)
    n_splits = max(1, -(-len(K) // chunk))          # ceil(N / chunk)
    parts = []
    for sp in range(n_splits):
        start, end = sp * chunk, min(length, (sp + 1) * chunk)
        m, l, o = -np.inf, np.float32(0), np.zeros(V.shape[1], dtype=np.float32)
        for t0 in range(start, end, tile):          # online softmax inside a split
            t1 = min(end, t0 + tile)
            s = (K[t0:t1] @ q) * scale
            m_new = max(m, s.max())
            alpha = np.exp(m - m_new)               # exp(-inf) = 0 on the first tile
            p = np.exp(s - m_new)
            l = l * alpha + p.sum()
            o = o * alpha + p @ V[t0:t1]
            m = m_new
        parts.append((m, l, o))
    M = max(p[0] for p in parts)
    if M == -np.inf:                                # empty cache
        return np.zeros(V.shape[1], dtype=np.float32)
    l = sum(np.exp(m - M) * li for m, li, _ in parts)
    o = sum(np.exp(m - M) * oi for m, _, oi in parts)
    return (o / l).astype(np.float32)
