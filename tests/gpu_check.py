# GPU correctness check for the extension. Run: python -m tests.gpu_check
import sys
import torch
import torch.nn.functional as F
from bindings.loader import load_ext

ext = load_ext(32)
torch.manual_seed(0)
failed = 0
count = 0
for N in (1, 31, 32, 33, 127, 128, 129, 500):
    for causal in (False, True):
        q, k, v = (torch.randn(3, 4, N, 64, device="cuda") for _ in range(3))
        lens = [N, max(1, N // 2), 0]          # full, partial, empty
        lengths = torch.tensor(lens, dtype=torch.int32)
        got = ext.forward(q, k, v, lengths, causal)
        ref = torch.zeros_like(q, dtype=torch.float64)
        for b, L in enumerate(lens):
            if L:
                ref[b, :, :L] = F.scaled_dot_product_attention(
                    q[b, :, :L].double(), k[b, :, :L].double(), v[b, :, :L].double(),
                    is_causal=causal)
        err = (got.double() - ref).abs().max().item()
        ok = torch.isfinite(got).all().item() and err < 1e-4
        failed += not ok
        count += 1
        print(f"N={N} causal={causal} max_abs_error={err:.2e} {'PASS' if ok else 'FAIL'}")
print(f"{count - failed}/{count} GPU checks passed")
sys.exit(1 if failed else 0)
