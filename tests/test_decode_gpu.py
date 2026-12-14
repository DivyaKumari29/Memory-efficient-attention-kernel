"""GPU tests for KV-cache decoding. Skipped automatically without CUDA/PyTorch."""
import pytest
torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA GPU", allow_module_level=True)
from bindings.loader import load_decode

def reference(q, k, v, lengths):
    out = torch.zeros_like(q, dtype=torch.float64)
    for b in range(q.size(0)):
        L = int(lengths[b])
        if L == 0:
            continue
        s = q[b].double() @ k[b, :, :L].double().transpose(-1, -2) / 8.0
        out[b] = s.softmax(-1) @ v[b, :, :L].double()
    return out

@pytest.fixture(scope="module")
def ext():
    return load_decode()

@pytest.mark.parametrize("N,chunk", [(1, 256), (37, 16), (256, 256), (1000, 64),
                                     (1000, 300), (4096, 512), (4096, 4096), (5000, 1000)])
def test_matches_reference(ext, N, chunk):
    torch.manual_seed(0)
    B, H = 2, 4
    q = torch.randn(B, H, 1, 64, device="cuda")
    k, v = (torch.randn(B, H, N, 64, device="cuda") for _ in range(2))
    lengths = torch.tensor([N, max(1, N // 2)], dtype=torch.int32)
    got = ext.decode(q, k, v, lengths, chunk)
    assert torch.isfinite(got).all()
    assert (got.double() - reference(q, k, v, lengths)).abs().max().item() < 2e-5

def test_split_count_does_not_change_result(ext):
    torch.manual_seed(1)
    q = torch.randn(1, 8, 1, 64, device="cuda")
    k, v = (torch.randn(1, 8, 3000, 64, device="cuda") for _ in range(2))
    L = torch.tensor([3000], dtype=torch.int32)
    base = ext.decode(q, k, v, L, 3000)
    for chunk in (128, 500, 1024):
        assert (ext.decode(q, k, v, L, chunk) - base).abs().max().item() < 2e-5

def test_empty_cache_and_garbage_past_length(ext):
    torch.manual_seed(2)
    q = torch.randn(2, 2, 1, 64, device="cuda")
    k, v = (torch.randn(2, 2, 600, 64, device="cuda") for _ in range(2))
    k[:, :, 300:] = 1e4                 # must be ignored
    lengths = torch.tensor([0, 300], dtype=torch.int32)
    got = ext.decode(q, k, v, lengths, 128)
    assert (got[0] == 0).all()
    assert (got.double() - reference(q, k, v, lengths)).abs().max().item() < 2e-5

def test_extreme_scores(ext):
    torch.manual_seed(3)
    q = torch.randn(1, 2, 1, 64, device="cuda") * 30
    k, v = (torch.randn(1, 2, 700, 64, device="cuda") for _ in range(2))
    L = torch.tensor([700], dtype=torch.int32)
    got = ext.decode(q, k, v, L, 128)
    assert torch.isfinite(got).all()
    assert (got.double() - reference(q, k, v, L)).abs().max().item() < 1e-3

@pytest.mark.parametrize("H,Hkv", [(8, 8), (8, 4), (8, 2), (8, 1), (32, 8)])
@pytest.mark.parametrize("N,chunk", [(37, 16), (1000, 300), (4096, 512)])
def test_grouped_query_matches_expanded(ext, H, Hkv, N, chunk):
    """GQA must equal ordinary attention on K/V repeated up to H heads."""
    torch.manual_seed(4)
    B = 2
    q = torch.randn(B, H, 1, 64, device="cuda")
    k, v = (torch.randn(B, Hkv, N, 64, device="cuda") for _ in range(2))
    lengths = torch.tensor([N, max(1, N // 2)], dtype=torch.int32)
    got = ext.decode(q, k, v, lengths, chunk)
    g = H // Hkv
    want = reference(q, k.repeat_interleave(g, dim=1), v.repeat_interleave(g, dim=1), lengths)
    assert torch.isfinite(got).all()
    assert (got.double() - want).abs().max().item() < 2e-5

def test_bad_head_ratio_is_rejected(ext):
    q = torch.randn(1, 6, 1, 64, device="cuda")
    k, v = (torch.randn(1, 4, 64, 64, device="cuda") for _ in range(2))
    with pytest.raises(RuntimeError):
        ext.decode(q, k, v, torch.tensor([64], dtype=torch.int32), 64)
