"""Load Qwen3 with MLX, quantize it in memory, and run batched greedy generation.

Quantization is MLX's group-wise affine round-to-nearest (``nn.quantize``), group size 64,
applied to every Linear and Embedding layer. This is what ``mlx_lm.convert -q`` does, but
done at load time so no extra copies of the weights are written to disk. Only the bit-width
changes between runs; everything else (weights, prompts, decoding) is identical.
"""
from __future__ import annotations

import gc
import os
import time

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import batch_generate, load

# Hugging Face repo and pinned snapshot for each size. 8B (16.4 GB of bf16 weights) needs a Mac
# with at least MIN_RAM_GB of memory; scripts/run_8b.sh runs it with a larger memory budget.
MODELS = {
    "0.6B": ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"),
    "1.7B": ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"),
    "4B": ("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c"),
    "8B": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
}
MIN_RAM_GB = {"8B": 32}
PRECISIONS = (16, 8, 5, 4, 3)
GROUP_SIZE = 64

# Memory model for a 16 GB M1 Pro that is also running other apps. Measured: peak memory of
# mlx-lm batch generation is about 2-3x the theoretical bf16 KV cache of all prompts passed in
# (e.g. 0.6B, 32 box-swap chains at N=16: 10.3 GB). So prompts are fed in chunks sized to fit
# MEM_BUDGET_GB next to the weights, and run_sweep halves the chunk on an out-of-memory error.
# A bigger Mac can pass a larger budget with run_sweep.py --mem-gb.
MEM_BUDGET_GB = 10.0
MEM_FACTOR = 3.0
MAX_BATCH = 64


def _quantizable(group_size: int):
    def pred(_path, module):
        if not hasattr(module, "to_quantized"):
            return False
        w = getattr(module, "weight", None)
        return w is not None and w.shape[-1] % group_size == 0
    return pred


def ram_gb() -> float:
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30


def load_model(name: str, bits: int):
    need = MIN_RAM_GB.get(name, 0)
    if ram_gb() < need:  # checked before anything is downloaded
        raise SystemExit(f"Qwen3-{name} needs a Mac with {need} GB of memory or more; this one has {ram_gb():.0f} GB")
    repo, rev = MODELS[name]
    model, tok = load(repo, revision=rev)
    if bits < 16:
        nn.quantize(model, group_size=GROUP_SIZE, bits=bits, class_predicate=_quantizable(GROUP_SIZE))
    mx.eval(model.parameters())
    return model, tok


def weight_gb(model) -> float:
    from mlx.utils import tree_flatten
    return sum(v.nbytes for _, v in tree_flatten(model.parameters())) / 1e9


def encode_chat(tok, messages) -> list[int]:
    text = tok.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False, tokenize=False)
    return tok.encode(text, add_special_tokens=False)


def kv_bytes_per_token(model) -> int:
    a = model.args
    head_dim = getattr(a, "head_dim", None) or a.hidden_size // a.num_attention_heads
    return 2 * a.num_hidden_layers * a.num_key_value_heads * head_dim * 2  # K and V, bf16


def chunk_size(model, seq_len: int) -> int:
    """How many prompts to pass to one batch_generate call (they all decode concurrently)."""
    free = (MEM_BUDGET_GB - weight_gb(model)) * 1e9
    per_seq = MEM_FACTOR * kv_bytes_per_token(model) * max(seq_len, 1)
    return max(1, min(MAX_BATCH, int(free // per_seq)))


def is_oom(err: Exception) -> bool:
    msg = str(err)
    return "Insufficient Memory" in msg or "OutOfMemory" in msg or "out of memory" in msg.lower()


def generate(model, tok, prompts, max_tokens, completion_batch_size: int):
    """Greedy (argmax) decoding for a list of tokenized prompts."""
    t0 = time.perf_counter()
    resp = batch_generate(
        model, tok, prompts,
        max_tokens=max_tokens,
        return_token_ids=True,
        completion_batch_size=completion_batch_size,
        prefill_batch_size=min(8, completion_batch_size),
    )
    return resp.texts, resp.token_ids, time.perf_counter() - t0


def unload(*objs):
    for o in objs:
        del o
    gc.collect()
    mx.clear_cache()
