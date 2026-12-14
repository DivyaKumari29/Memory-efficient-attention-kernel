# Interface for the attention project.  Run from the project folder:
#     python webui.py
# then open http://127.0.0.1:7860 (it usually opens by itself).
import glob
import math
import os
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import gradio as gr

try:
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    HAS_CUDA = torch.cuda.is_available()
except Exception:            # lets the CPU-only tabs open without PyTorch
    torch, HAS_CUDA = None, False

HERE = os.path.dirname(os.path.abspath(__file__))
NO_GPU = "No CUDA GPU found in this Python environment. Activate the project venv and run again."
GPU_NAME = torch.cuda.get_device_name(0) if HAS_CUDA else "no GPU"
TOTAL_GIB = torch.cuda.get_device_properties(0).total_memory / 2**30 if HAS_CUDA else 16.0

_ext, _dec = {}, {}


def get_ext(tile):
    if tile not in _ext:
        from bindings.loader import load_ext
        _ext[tile] = load_ext(tile)      # first call compiles (a minute or two)
    return _ext[tile]


def get_dec():
    if "d" not in _dec:
        from bindings.loader import load_decode
        _dec["d"] = load_decode()
    return _dec["d"]


def measure(fn, warm=2, reps=7):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize()
        times.append(a.elapsed_time(b))
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = fn()
    torch.cuda.synchronize()
    extra = (torch.cuda.max_memory_allocated() - before) / 2**20
    return statistics.median(times), extra, out


def sdpa(backend, q, k, v, causal):
    def run():
        with sdpa_kernel(backend):
            return F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    return run


def prefill_error(out, q, k, v, causal):
    """Largest error against an FP64 reference on 16 sampled query rows."""
    N = q.size(2)
    idx = torch.linspace(0, N - 1, min(N, 16), device=q.device).long().unique()
    s = q[:, :, idx].double() @ k.double().transpose(-1, -2) / 8.0
    if causal:
        j = torch.arange(N, device=q.device)
        s = s.masked_fill(j[None, :] > idx[:, None], float("-inf"))
    ref = s.softmax(-1) @ v.double()
    return (out[:, :, idx].double() - ref).abs().max().item()


def bar_pair(df, title):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ok = df[df["ms"].notna()]
    colors = ["#0F766E", "#F2A33A", "#B4442F"][: len(ok)]
    ax[0].bar(ok["Method"], ok["ms"], color=colors)
    ax[0].set_title("Time (ms, lower is better)")
    ax[1].bar(ok["Method"], ok["MiB"], color=colors)
    ax[1].set_title("Extra GPU memory (MiB)")
    for a in ax:
        a.tick_params(axis="x", labelrotation=15)
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


# 1. Live benchmark -------------------------------------------------------------
def run_bench(N, tile, causal, batch, heads):
    if not HAS_CUDA:
        return NO_GPU, None, None
    N, tile, batch, heads = int(N), int(tile), int(batch), int(heads)
    try:
        ext = get_ext(tile)
        torch.manual_seed(0)
        q, k, v = (torch.randn(batch, heads, N, 64, device="cuda") for _ in range(3))
        lengths = torch.full((batch,), N, dtype=torch.int32)
        jobs = [("Ours (tiled)", lambda: ext.forward(q, k, v, lengths, causal)),
                ("PyTorch efficient", sdpa(SDPBackend.EFFICIENT_ATTENTION, q, k, v, causal)),
                ("PyTorch math", sdpa(SDPBackend.MATH, q, k, v, causal))]
        free = torch.cuda.mem_get_info()[0]
        rows, notes = [], []
        for name, fn in jobs:
            if name == "PyTorch math" and 2 * batch * heads * N * N * 4 > 0.8 * free:
                need = 2 * batch * heads * N * N * 4 / 2**20
                rows.append([name, None, None, "skipped"])
                notes.append(f"PyTorch math skipped: it would need about {need:,.0f} MiB for the score matrix.")
                continue
            try:
                ms, mem, out = measure(fn)
                err = prefill_error(out, q, k, v, causal)
                rows.append([name, round(ms, 3), round(mem, 1), f"{err:.1e}"])
                del out
            except RuntimeError as e:
                rows.append([name, None, None, "out of memory"])
                notes.append(f"{name} failed: {str(e).splitlines()[0]}")
            torch.cuda.empty_cache()
        df = pd.DataFrame(rows, columns=["Method", "ms", "MiB", "Max error"])
        eff = df[df["Method"] == "PyTorch efficient"]["ms"].iloc[0]
        mine = df[df["Method"] == "Ours (tiled)"]["ms"].iloc[0]
        shown = df.rename(columns={"ms": "Median time (ms)", "MiB": "Extra memory (MiB)"})
        msg = (f"GPU: {GPU_NAME}.  N = {N:,}, batch {batch}, heads {heads}, tile {tile}, "
               f"{'causal' if causal else 'full'}.  Ours vs PyTorch efficient: {eff / mine:.2f}x "
               f"(above 1 means ours is faster).")
        if notes:
            msg += "\n" + "\n".join(notes)
        return msg, shown, bar_pair(df, f"N = {N:,}")
    except Exception as e:
        return f"Error: {e}", None, None
    finally:
        if HAS_CUDA:
            torch.cuda.empty_cache()


# 2. Memory calculator ----------------------------------------------------------
def human(nbytes):
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if nbytes < 1024 or unit == "TiB":
            return f"{nbytes:,.1f} {unit}" if unit != "B" else f"{nbytes:,.0f} B"
        nbytes /= 1024


def memory_calc(log2n, batch, heads, bytes_per, vram):
    N, batch, heads, bytes_per = 2 ** int(log2n), int(batch), int(heads), int(bytes_per)
    score = batch * heads * N * N * bytes_per
    fits = score <= vram * 2**30 * 0.9
    max_n = int(math.sqrt(vram * 2**30 * 0.9 / (batch * heads * bytes_per)))
    text = (f"### N = {N:,} tokens\n"
            f"- **Naive attention** score matrix: **{human(score)}**\n"
            f"- **Our tiled kernel**: **0 B** (scores stay in on-chip tiles)\n"
            f"- Naive attention {'fits' if fits else '**does not fit**'} in {vram:g} GiB of GPU memory "
            f"(batch {batch}, {heads} heads, {bytes_per * 8}-bit).\n"
            f"- The naive method runs out of memory beyond about **{max_n:,} tokens** at these settings.\n\n"
            f"Only the score matrix is counted here, so real naive attention needs even more "
            f"(the softmax output is another matrix of the same size).")
    xs = [2 ** i for i in range(10, 18)]
    ys = [batch * heads * n * n * bytes_per / 2**30 for n in xs]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.plot(xs, ys, marker="o", color="#B4442F", label="Naive score matrix")
    ax.plot(xs, [0] * len(xs), marker="o", color="#0F766E", label="Ours")
    ax.axhline(vram, ls="--", color="#555", label=f"GPU memory ({vram:g} GiB)")
    ax.axvline(N, color="#F2A33A", lw=2, label="Chosen N")
    ax.set_xscale("log", base=2); ax.set_yscale("symlog", linthresh=0.01); ax.set_ylim(bottom=0)
    ax.set_xlabel("Tokens (N)"); ax.set_ylabel("GiB")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8); fig.tight_layout()
    return text, fig


# 3. Decode demo ----------------------------------------------------------------
def run_decode(N, batch, heads, chunk):
    if not HAS_CUDA:
        return NO_GPU, None, None
    N, batch, heads, chunk = int(N), int(batch), int(heads), int(chunk)
    try:
        ext = get_dec()
        torch.manual_seed(0)
        q = torch.randn(batch, heads, 1, 64, device="cuda")
        k, v = (torch.randn(batch, heads, N, 64, device="cuda") for _ in range(2))
        lengths = torch.full((batch,), N, dtype=torch.int32)
        ref = (q.double() @ k.double().transpose(-1, -2) / 8.0).softmax(-1) @ v.double()
        def plain(backend):
            def run():
                with sdpa_kernel(backend):
                    return F.scaled_dot_product_attention(q, k, v)
            return run
        splits = max(1, -(-N // chunk))
        jobs = [(f"Ours split ({splits} chunks)", lambda: ext.decode(q, k, v, lengths, chunk)),
                ("Ours unsplit", lambda: ext.decode(q, k, v, lengths, N)),
                ("PyTorch efficient", plain(SDPBackend.EFFICIENT_ATTENTION)),
                ("PyTorch math", plain(SDPBackend.MATH))]
        rows = []
        for name, fn in jobs:
            ms, mem, out = measure(fn, warm=5, reps=21)
            err = (out.double() - ref).abs().max().item()
            rows.append([name, round(ms, 4), round(mem, 1), f"{err:.1e}"])
        df = pd.DataFrame(rows, columns=["Method", "ms", "MiB", "Max error"])
        eff = df[df["Method"] == "PyTorch efficient"]["ms"].iloc[0]
        best = df.iloc[0]["ms"]
        msg = (f"GPU: {GPU_NAME}.  One decode step: 1 new token, cache of {N:,} tokens, "
               f"batch {batch}, {heads} heads.  Split kernel vs PyTorch efficient: {eff / best:.2f}x faster.  "
               f"This is one attention layer only, not whole-model speed.")
        return msg, df.rename(columns={"ms": "Median time (ms)", "MiB": "Extra memory (MiB)"}), bar_pair(df, f"Decode, cache = {N:,}")
    except Exception as e:
        return f"Error: {e}", None, None
    finally:
        if HAS_CUDA:
            torch.cuda.empty_cache()


# 4. GPT-2 text demo ------------------------------------------------------------
_gpt = {}


def load_gpt2():
    if _gpt:
        return _gpt
    from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer
    ext = get_ext(32)

    def tiled_attention(module, query, key, value, attention_mask, scaling=None, **kwargs):
        assert attention_mask is None and query.shape == key.shape == value.shape
        B, H, N, _ = query.shape
        out = ext.forward(query, key, value, torch.full((B,), N, dtype=torch.int32), True)
        return out.transpose(1, 2).contiguous(), None

    AttentionInterface.register("tiled_cuda", tiled_attention)
    _gpt["tok"] = AutoTokenizer.from_pretrained("gpt2")
    _gpt["ref"] = AutoModelForCausalLM.from_pretrained("gpt2", attn_implementation="sdpa").float().cuda().eval()
    _gpt["mine"] = AutoModelForCausalLM.from_pretrained("gpt2", attn_implementation="tiled_cuda").float().cuda().eval()
    return _gpt


def run_gpt2(prompt, n_new):
    if not HAS_CUDA:
        return NO_GPU, "", "", ""
    try:
        g = load_gpt2()
        ids = g["tok"](prompt or "Parallel computing on GPUs is", return_tensors="pt").input_ids[:, -400:].cuda()
        texts, times = {}, {}
        with torch.no_grad():
            first = {name: g[name](ids, use_cache=False).logits for name in ("ref", "mine")}
            for name in ("ref", "mine"):
                out = ids
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                for _ in range(int(n_new)):
                    nxt = g[name](out, use_cache=False).logits[:, -1].argmax(-1, keepdim=True)
                    out = torch.cat([out, nxt], dim=1)
                b.record(); torch.cuda.synchronize()
                texts[name], times[name] = g["tok"].decode(out[0]), a.elapsed_time(b) / 1000
        diff = (first["ref"] - first["mine"]).abs().max().item()
        same_top = torch.equal(first["ref"].argmax(-1), first["mine"].argmax(-1))
        same_text = texts["ref"] == texts["mine"]
        stats = (f"Max logit difference on the prompt: {diff:.2e}\n"
                 f"Same top token at every prompt position: {same_top}\n"
                 f"Generated text identical: {same_text}\n"
                 f"Time (recomputing everything each step, so slow): standard {times['ref']:.1f} s, ours {times['mine']:.1f} s")
        return stats, texts["ref"], texts["mine"], ""
    except Exception as e:
        return f"Error: {e}", "", "", ""


# 5. Results gallery ------------------------------------------------------------
def find_images():
    pats = ["graphs/*.png", "results/*.png", "results/**/*.png", "profiles/*.png", "docs/*.png"]
    seen, items = set(), []
    for pat in pats:
        for p in sorted(glob.glob(os.path.join(HERE, pat), recursive=True)):
            if p not in seen:
                seen.add(p)
                items.append((p, os.path.splitext(os.path.basename(p))[0].replace("_", " ")))
    return items


def find_tables():
    return sorted(glob.glob(os.path.join(HERE, "results", "*.csv")))


def show_csv(path):
    return pd.read_csv(path) if path else None


# Layout ------------------------------------------------------------------------
N_CHOICES = [1024, 2048, 4096, 8192, 16384, 32768]
with gr.Blocks(title="Memory-Efficient Attention Kernel") as demo:
    gr.Markdown(f"# Memory-Efficient Attention Kernel for Long-Context LLMs\n"
                f"Tiled, fused CUDA attention with online softmax, plus split-sequence KV-cache decoding.  "
                f"**GPU:** {GPU_NAME}")

    with gr.Tab("1. Live benchmark"):
        gr.Markdown("Runs our kernel and PyTorch's two backends on random data. The first run compiles the kernel and can take a minute or two.")
        with gr.Row():
            n1 = gr.Dropdown(N_CHOICES, value=8192, label="Sequence length N")
            t1 = gr.Dropdown([16, 32, 64], value=16, label="K/V tile size")
            c1 = gr.Checkbox(False, label="Causal")
            b1 = gr.Dropdown([1, 2, 4], value=1, label="Batch")
            h1 = gr.Dropdown([8, 16, 32], value=8, label="Heads")
        go1 = gr.Button("Run benchmark", variant="primary")
        o1 = gr.Textbox(label="Summary", lines=3)
        d1 = gr.Dataframe(label="Results")
        p1 = gr.Plot()
        go1.click(run_bench, [n1, t1, c1, b1, h1], [o1, d1, p1])

    with gr.Tab("2. Memory calculator"):
        gr.Markdown("How big is the N x N score matrix that naive attention has to store?")
        with gr.Row():
            s2 = gr.Slider(10, 17, value=13, step=1, label="log2(N)  (13 = 8K tokens, 17 = 128K)")
            b2 = gr.Slider(1, 8, value=1, step=1, label="Batch")
            h2 = gr.Slider(1, 64, value=8, step=1, label="Heads")
        with gr.Row():
            by2 = gr.Dropdown([2, 4], value=4, label="Bytes per number (2 = FP16, 4 = FP32)")
            v2 = gr.Number(round(TOTAL_GIB, 1), label="GPU memory (GiB)")
        t2 = gr.Markdown()
        p2 = gr.Plot()
        ins2 = [s2, b2, h2, by2, v2]
        for c in ins2:
            c.change(memory_calc, ins2, [t2, p2])
        demo.load(memory_calc, ins2, [t2, p2])

    with gr.Tab("3. Decode demo"):
        gr.Markdown("One generation step: a single new token attends to a long KV cache. Compares our split kernel with PyTorch.")
        with gr.Row():
            n3 = gr.Dropdown(N_CHOICES, value=8192, label="Cache length")
            b3 = gr.Dropdown([1, 2, 4], value=1, label="Batch")
            h3 = gr.Dropdown([8, 16, 32], value=32, label="Heads")
            c3 = gr.Dropdown([128, 256, 512, 1024, 2048, 4096], value=512, label="Chunk size (smaller = more splits)")
        go3 = gr.Button("Run decode step", variant="primary")
        o3 = gr.Textbox(label="Summary", lines=3)
        d3 = gr.Dataframe(label="Results")
        p3 = gr.Plot()
        go3.click(run_decode, [n3, b3, h3, c3], [o3, d3, p3])

    with gr.Tab("4. GPT-2 text demo"):
        gr.Markdown("Generates text with GPT-2's normal attention and with our kernel, and compares the outputs. The first run downloads GPT-2 (about 500 MB).")
        pr = gr.Textbox("Parallel computing on GPUs is", label="Prompt")
        nn = gr.Slider(5, 60, value=30, step=5, label="New tokens")
        go4 = gr.Button("Generate with both", variant="primary")
        st = gr.Textbox(label="Comparison", lines=4)
        with gr.Row():
            ta = gr.Textbox(label="Standard attention (PyTorch)", lines=6)
            tb = gr.Textbox(label="Our kernel", lines=6)
        hid = gr.Textbox(visible=False)
        go4.click(run_gpt2, [pr, nn], [st, ta, tb, hid])

    with gr.Tab("5. Results gallery"):
        imgs = find_images()
        if imgs:
            gr.Gallery(imgs, label="Graphs from our runs", columns=2, object_fit="contain", height=640)
        else:
            gr.Markdown("No graph images found. Put PNGs in a `graphs/` folder next to `webui.py`.")
        csvs = find_tables()
        if csvs:
            pick = gr.Dropdown(csvs, label="Open a results table", value=None)
            tbl = gr.Dataframe()
            pick.change(show_csv, pick, tbl)

if __name__ == "__main__":
    demo.launch(inbrowser=True)
