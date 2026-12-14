"""GSM-Symbolic check: does the quantization penalty grow from main to P1 to P2?

Same model loading, quantization and batched greedy generation as run_sweep.py; only the task
changes (qdepth/gsm.py). Writes one JSON line per answer to <out>/<model>_<bits>bit.jsonl and
one line per (model, bits, variant) to <out>/perf.jsonl. Resumable like run_sweep.py.

    python scripts/run_gsm.py                     # 1.7B, bf16 and 4-bit, 50 templates x 8 instances x 3 variants
    python scripts/run_gsm.py --n-instances 1     # quick check
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mlx.core as mx  # noqa: E402

from qdepth import gsm  # noqa: E402
from qdepth import models as M  # noqa: E402


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["1.7B"])
    ap.add_argument("--bits", nargs="+", type=int, default=[16, 4])
    ap.add_argument("--variants", nargs="+", default=list(gsm.VARIANTS))
    ap.add_argument("--n-templates", type=int, default=50)
    ap.add_argument("--n-instances", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "results" / "gsm_symbolic"))
    ap.add_argument("--mem-gb", type=float, default=M.MEM_BUDGET_GB)
    args = ap.parse_args()
    M.MEM_BUDGET_GB = args.mem_gb

    items = [it for it in gsm.load_items(args.n_templates, args.n_instances) if it["variant"] in args.variants]
    log(f"{len(items)} items; memory budget {M.MEM_BUDGET_GB:g} GB")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    perf_path = out / "perf.jsonl"

    for name in args.models:
        for bits in args.bits:
            path = out / f"{name}_{bits}bit.jsonl"
            done = {json.loads(line)["item_id"] for line in open(path)} if path.exists() else set()
            cells = [(v, [it for it in items if it["variant"] == v and it["id"] not in done]) for v in args.variants]
            cells = [(v, its) for v, its in cells if its]
            if not cells:
                log(f"{name} {bits}-bit: nothing to do")
                continue
            t0 = time.perf_counter()
            model, tok = M.load_model(name, bits)
            log(f"loaded {name} {bits}-bit in {time.perf_counter() - t0:.1f}s, weights {M.weight_gb(model):.2f} GB")
            with open(path, "a") as f_out, open(perf_path, "a") as f_perf:
                for variant, its in cells:
                    prompts = [M.encode_chat(tok, gsm.build_messages(it["question"])) for it in its]
                    chunk = M.chunk_size(model, max(map(len, prompts)) + gsm.MAX_TOKENS)
                    mx.reset_peak_memory()
                    secs = gen = 0.0
                    sizes = []
                    i = 0
                    while i < len(its):
                        n = min(chunk, len(its) - i)
                        try:
                            texts, token_ids, s = M.generate(model, tok, prompts[i:i + n], [gsm.MAX_TOKENS] * n, n)
                        except RuntimeError as e:
                            if not M.is_oom(e) or n == 1:
                                raise
                            mx.clear_cache()
                            chunk = max(1, n // 2)
                            log(f"out of memory with {n} prompts; retrying with {chunk}")
                            continue
                        for it, p, text, ids in zip(its[i:i + n], prompts[i:i + n], texts, token_ids):
                            f_out.write(json.dumps({
                                "model": name, "bits": bits, "variant": variant, "template": it["template"],
                                "instance": it["instance"], "item_id": it["id"], "gold": it["gold"],
                                "prompt_tokens": len(p), "gen_tokens": len(ids), "max_tokens": gsm.MAX_TOKENS,
                                "truncated": len(ids) >= gsm.MAX_TOKENS, "text": text,
                            }) + "\n")
                        f_out.flush()
                        secs += s
                        gen += sum(map(len, token_ids))
                        sizes.append(n)
                        i += n
                    peak = mx.get_peak_memory() / 1e9
                    f_perf.write(json.dumps({
                        "model": name, "bits": bits, "variant": variant, "n": len(its), "seconds": round(secs, 2),
                        "gen_tokens": int(gen), "prompt_tokens": sum(map(len, prompts)),
                        "gen_tok_per_s": round(gen / secs, 1), "batch_size": max(sizes),
                        "weights_gb": round(M.weight_gb(model), 3), "peak_mem_gb": round(peak, 2),
                    }) + "\n")
                    f_perf.flush()
                    log(f"{name} {bits}-bit {variant}: {len(its)} items, {secs:6.1f}s, {gen / secs:5.0f} tok/s, "
                        f"chunk={max(sizes)}, peak {peak:.1f} GB")
            M.unload(model, tok)
            del model, tok


if __name__ == "__main__":
    main()
