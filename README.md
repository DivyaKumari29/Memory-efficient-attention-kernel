# Memory-Efficient Attention Kernel for Long-Context LLMs

A CUDA kernel that computes exact attention without storing the N x N score matrix
(tiling + online softmax, in the style of FlashAttention), plus a split-sequence kernel
for KV-cache decoding with grouped-query attention. Built for a Parallel and GPU Computing
course project and measured on an RTX 5060 Ti (CUDA 13.0, PyTorch 2.14).

## Results
- Exact: errors about 1e-7; all GPU tests pass; GPT-2 gives the same top tokens.
- Memory: no score matrix (naive kernel: 2,048 MiB at 8K tokens); runs to 32K tokens.
- Speed: 15x to 24x faster than the naive GPU kernel; about equal to PyTorch's efficient attention.
- Decode: 1.9x to 3.1x faster than PyTorch efficient (batch 1); 8 of 32 K/V heads gives a 4x smaller cache.

Limits: FP32 only, no tensor cores, no backward pass, head size 64, one GPU.

## Documents
- Report: [docs/report.pdf](docs/report.pdf)
- Slides: [docs/presentation.pptx](docs/presentation.pptx)

## Run (Windows, x64 Native Tools prompt, venv active)
```
python -m pytest tests -q          # tests (GPU tests need CUDA)
python -m benchmarks.bench --tile 16
python -m benchmarks.bench_decode
python webui.py                    # web interface
```
Needs CUDA Toolkit 13.0, MSVC Build Tools, PyTorch (CUDA build), gradio, transformers.
The build target is `sm_120` in `scripts\build.bat`; change it for other GPUs.

Ideas from FlashAttention (Dao et al., 2022) and Flash-Decoding.
