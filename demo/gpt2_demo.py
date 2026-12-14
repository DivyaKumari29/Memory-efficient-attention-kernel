# GPT-2 (12 heads of size 64) using the custom kernel. Run: python -m demo.gpt2_demo
import torch
from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer
from bindings.loader import load_ext

ext = load_ext(32)
calls = 0

def tiled_attention(module, query, key, value, attention_mask, scaling=None, **kwargs):
    global calls
    calls += 1
    # Demo limits: one prompt or equal lengths, no padding, no KV cache.
    assert attention_mask is None, "this demo does not accept an attention mask"
    assert query.shape == key.shape == value.shape, "KV cache is not supported"
    assert scaling is None or abs(scaling - 0.125) < 1e-6, "unexpected scaling"
    B, H, N, _ = query.shape
    lengths = torch.full((B,), N, dtype=torch.int32)
    out = ext.forward(query, key, value, lengths, True)
    return out.transpose(1, 2).contiguous(), None

AttentionInterface.register("tiled_cuda", tiled_attention)

tok = AutoTokenizer.from_pretrained("gpt2")
ref_model = AutoModelForCausalLM.from_pretrained("gpt2", attn_implementation="sdpa").float().cuda().eval()
my_model = AutoModelForCausalLM.from_pretrained("gpt2", attn_implementation="tiled_cuda").float().cuda().eval()

ids = tok("Parallel computing on GPUs is", return_tensors="pt").input_ids.cuda()
with torch.no_grad():
    a = ref_model(ids, use_cache=False).logits
    b = my_model(ids, use_cache=False).logits
assert calls == 12, f"custom kernel ran {calls} times, expected 12"
diff = (a - b).abs().max().item()
same = torch.equal(a.argmax(-1), b.argmax(-1))
print(f"max logit difference: {diff:.2e}, same top tokens: {same}")
assert same and diff < 1e-2, "outputs do not match closely"

with torch.no_grad():                        # greedy generation, full recompute
    out = ids
    for _ in range(30):
        nxt = my_model(out, use_cache=False).logits[:, -1].argmax(-1, keepdim=True)
        out = torch.cat([out, nxt], dim=1)
print(tok.decode(out[0]))
print("DEMO PASSED")
