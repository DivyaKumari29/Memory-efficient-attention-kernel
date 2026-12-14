import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = []
with open("results/benchmark.txt") as f:
    lines = f.read().splitlines()
if "ALL CHECKS PASSED" not in lines:
    sys.exit("Benchmark did not pass. Fix that before plotting.")
for line in lines:
    p = line.split(",")
    if len(p) == 6 and p[2] in ("naive", "tiled") and p[3] != "OUT_OF_MEMORY" and p[0].isdigit():
        rows.append((int(p[0]), int(p[1]), p[2], float(p[3]), float(p[4])))

for causal, name in ((0, "full"), (1, "causal")):
    for col, label, key in ((3, "Median time (ms)", "time"), (4, "Score matrix (MiB)", "memory")):
        plt.figure()
        for method in ("naive", "tiled"):
            pts = [r for r in rows if r[1] == causal and r[2] == method and r[0] >= 1024]
            plt.plot([r[0] for r in pts], [r[col] for r in pts], marker="o", label=method)
        plt.xscale("log", base=2)
        if key == "time" and any(r[1] == causal and r[0] >= 1024 for r in rows):
            plt.yscale("log")
        plt.xlabel("Sequence length (tokens)")
        plt.ylabel(label)
        plt.title(f"{label}, {name} attention")
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"results/{key}_{name}.png", dpi=150)
        plt.close()
print("Graphs saved in results/")
