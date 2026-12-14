# Run: python -m benchmarks.bench_decode
# Decode step = ONE new token attending to a cache of N tokens (batch B, H heads).
import argparse, csv, os, statistics
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from bindings.loader import load_decode

p = argparse.ArgumentParser()
p.add_argument("--batch", type=int, default=1)
p.add_argument("--heads", type=int, default=32)
p.add_argument("--max-n", type=int, default=32768)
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
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = fn(); torch.cuda.synchronize()
    return statistics.median(ts), (torch.cuda.max_memory_allocated() - before) / 2**20, out

def sdpa(backend, q, k, v):
    def run():
        with sdpa_kernel(backend):
            return F.scaled_dot_product_attention(q, k, v)
    return run

os.makedirs("results", exist_ok=True)
rows = [["gpu", "B", "H", "N", "method", "chunk", "splits", "median_ms",
         "tokens_per_s", "peak_extra_MiB", "max_abs_error"]]
N = 1024
while N <= args.max_n:
    torch.manual_seed(0)
    q = torch.randn(B, H, 1, 64, device="cuda")
    k, v = (torch.randn(B, H, N, 64, device="cuda") for _ in range(2))
    lengths = torch.full((B,), N, dtype=torch.int32)
    ref = ((q.double() @ k.double().transpose(-1, -2) / 8.0).softmax(-1) @ v.double())
    jobs = [("sdpa_efficient", 0, 0, sdpa(SDPBackend.EFFICIENT_ATTENTION, q, k, v)),
            ("sdpa_math", 0, 0, sdpa(SDPBackend.MATH, q, k, v)),
            ("ours_unsplit", N, 1, lambda: ext.decode(q, k, v, lengths, N))]
    for chunk in (128, 256, 512, 1024, 2048, 4096):
        if chunk < N:
            jobs.append(("ours_split", chunk, -(-N // chunk),
                         (lambda c: lambda: ext.decode(q, k, v, lengths, c))(chunk)))
    for name, chunk, splits, fn in jobs:
        try:
            ms, mem, out = timed(fn)
            err = (out.double() - ref).abs().max().item()
            row = [torch.cuda.get_device_name(0), B, H, N, name, chunk, splits,
                   f"{ms:.4f}", f"{B * 1000 / ms:.1f}", f"{mem:.1f}", f"{err:.2e}"]
        except RuntimeError as e:
            print(name, N, "failed:", str(e).splitlines()[0])
            row = [torch.cuda.get_device_name(0), B, H, N, name, chunk, splits, "FAILED", "-", "-", "-"]
        rows.append(row); print(row[3:])
        torch.cuda.empty_cache()
    N *= 2
tag = f"_B{B}_H{H}"
with open(f"results/decode_bench{tag}.csv", "w", newline="") as f:
    csv.writer(f).writerows(rows)
print("Saved results/decode_bench" + tag + ".csv")
