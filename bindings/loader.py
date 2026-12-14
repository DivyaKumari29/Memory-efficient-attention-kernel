import os
from torch.utils.cpp_extension import load

HERE = os.path.dirname(os.path.abspath(__file__))

def load_ext(tile=32):
    """Compile (first time) and load the extension for one K/V tile size."""
    if tile not in (16, 32, 64):
        raise ValueError("tile must be 16, 32 or 64")
    return load(
        name=f"attn_ext_bc{tile}",
        sources=[os.path.join(HERE, "attn_ext.cpp"), os.path.join(HERE, "attn_kernel.cu")],
        extra_cuda_cflags=["-O3", f"-DATTN_BC={tile}"],
        verbose=True,
    )

def load_decode():
    """Compile (first time) and load the KV-cache decoding extension."""
    return load(
        name="attn_decode_ext",
        sources=[os.path.join(HERE, "decode_ext.cpp"), os.path.join(HERE, "decode_kernel.cu")],
        extra_cuda_cflags=["-O3"],
        verbose=True,
    )
