# Run: python -m benchmarks.bench --tile 32
import argparse
import csv
import os
import statistics
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from bindings.loader import load_ext

p = argparse.ArgumentParser()
p.add_argument("--tile", type=int, default=32)
p.add_argument("--max-n", type=int, default=16384)
p.add_argument("--batch", type=int, default=1)
p.add_argument("--heads", type=int, default=8)
p.add_argument("--tag", default="")
args = p.parse_args()
ext = load_ext(args.tile)

def sdpa(backend):
    def run(q, k, v, causal):
        with sdpa_kernel(backend):
            return F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    return run

def custom(q, k, v, causal):
    lengths = torch.full((q.size(0),), q.size(2), dtype=torch.int32)
    return ext.forward(q, k, v, lengths, causal)

methods = {"custom": custom,
           "sdpa_math": sdpa(SDPBackend.MATH),
           "sdpa_efficient": sdpa(SDPBackend.EFFICIENT_ATTENTION)}

def measure(fn):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(7):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = fn()
    torch.cuda.synchronize()
    extra = (torch.cuda.max_memory_allocated() - before) / 2**20
    return statistics.median(times), extra, out

def errors(out, q, k, v, causal):
    """FP64 reference on 16 sampled query rows."""
    N = q.size(2)
    idx = torch.linspace(0, N - 1, min(N, 16), device=q.device).long().unique()
    qs, kd, vd = q[:, :, idx].double(), k.double(), v.double()
    s = qs @ kd.transpose(-1, -2) / 8.0
    if causal:
        j = torch.arange(N, device=q.device)
        s = s.masked_fill(j[None, :] > idx[:, None], float("-inf"))
    ref = s.softmax(-1) @ vd
    diff = out[:, :, idx].double() - ref
    return diff.abs().max().item(), (diff.norm() / ref.norm()).item()

os.makedirs("results", exist_ok=True)
path = f"results/bench_tile{args.tile}{args.tag}.csv"
with open(path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["gpu", "torch", "cuda", "tile", "N", "causal", "method",
                "median_ms", "peak_extra_MiB", "max_abs_error", "relative_error"])
    N = 1024
    while N <= args.max_n:
        for causal in (False, True):
            torch.manual_seed(0)
            q, k, v = (torch.randn(args.batch, args.heads, N, 64, device="cuda") for _ in range(3))
            for name, fn in methods.items():
                try:
                    ms, mem, out = measure(lambda: fn(q, k, v, causal))
                    abs_err, rel_err = errors(out, q, k, v, causal)
                    row = [f"{ms:.3f}", f"{mem:.1f}", f"{abs_err:.2e}", f"{rel_err:.2e}"]
                    del out
                except RuntimeError as e:
                    print(f"{name} N={N} failed: {str(e).splitlines()[0]}")
                    row = ["FAILED", "-", "-", "-"]
                torch.cuda.empty_cache()
                line = [torch.cuda.get_device_name(0), torch.__version__, torch.version.cuda,
                        args.tile, N, int(causal), name] + row
                w.writerow(line)
                print(line[3:])
        N *= 2
print("Saved", path)
