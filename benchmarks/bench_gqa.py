# Run: python -m benchmarks.bench_gqa
# Grouped-query attention in the decode step: Hq query heads share Hkv K/V heads.
# The KV cache shrinks by Hq/Hkv; we measure its size, the step time and the error.
import argparse, csv, os, statistics
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from bindings.loader import load_decode

p = argparse.ArgumentParser()
p.add_argument("--batch", type=int, default=1)
p.add_argument("--heads", type=int, default=32)          # query heads
p.add_argument("--kv-heads", type=int, nargs="+", default=[32, 8, 4, 1])
p.add_argument("--max-n", type=int, default=32768)
p.add_argument("--chunk", type=int, default=512)
args = p.parse_args()
ext = load_decode()
B, H = args.batch, args.heads

def timed(fn):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(21):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return statistics.median(ts), fn()

os.makedirs("results", exist_ok=True)
rows = [["gpu", "B", "Hq", "Hkv", "N", "kv_cache_MiB", "ours_ms", "pytorch_expanded_ms", "max_abs_error"]]
N = 1024
while N <= args.max_n:
    for Hkv in args.kv_heads:
        if H % Hkv:
            continue
        g = H // Hkv
        torch.manual_seed(0)
        q = torch.randn(B, H, 1, 64, device="cuda")
        k, v = (torch.randn(B, Hkv, N, 64, device="cuda") for _ in range(2))
        lengths = torch.full((B,), N, dtype=torch.int32)
        cache_mib = 2 * k.numel() * 4 / 2**20             # K and V actually stored by ours
        ke, ve = k.repeat_interleave(g, dim=1), v.repeat_interleave(g, dim=1)   # needs g x the memory
        ref = (q.double() @ ke.double().transpose(-1, -2) / 8.0).softmax(-1) @ ve.double()
        ms, out = timed(lambda: ext.decode(q, k, v, lengths, args.chunk))
        err = (out.double() - ref).abs().max().item()
        def eff():
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                return F.scaled_dot_product_attention(q, ke, ve)
        pms, _ = timed(eff)
        row = [torch.cuda.get_device_name(0), B, H, Hkv, N, f"{cache_mib:.1f}",
               f"{ms:.4f}", f"{pms:.4f}", f"{err:.2e}"]
        rows.append(row); print(row[2:])
        del ke, ve, k, v, ref
        torch.cuda.empty_cache()
    N *= 2
path = f"results/gqa_B{B}_H{H}.csv"
with open(path, "w", newline="") as f:
    csv.writer(f).writerows(rows)
print("Saved", path)
