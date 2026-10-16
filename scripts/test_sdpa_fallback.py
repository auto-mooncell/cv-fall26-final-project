"""CPU smoke test: patched Wan flash_attention must fall back to SDPA and match a direct SDPA call."""
import importlib.util
import sys

import torch

path = sys.argv[1]
spec = importlib.util.spec_from_file_location("wan_attention", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
print("FA2", mod.FLASH_ATTN_2_AVAILABLE, "FA3", mod.FLASH_ATTN_3_AVAILABLE)
b, l, n, c = 1, 16, 2, 8
q, k, v = (torch.randn(b, l, n, c, dtype=torch.float32) for _ in range(3))
out = mod.flash_attention(q=q, k=k, v=v, k_lens=torch.tensor([l]), window_size=(-1, -1), dtype=torch.float32)
ref = torch.nn.functional.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
print("shape", tuple(out.shape), "max abs diff vs SDPA", float((out.float() - ref).abs().max()))
