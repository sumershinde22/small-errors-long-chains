"""Run the synthetic sweep: model x precision x family x format x depth x item.

Writes one JSON line per generation to results/raw/<model>_<bits>bit.jsonl and one line per
(model, bits, cell) to results/raw/perf.jsonl. Resumable: items already in the output file
are skipped, so the script can be stopped and restarted.

Example (pilot): python scripts/run_sweep.py --models 0.6B --bits 16 3 --n-items 20 --out results/pilot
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

from qdepth import models as M  # noqa: E402
from qdepth.prompts import build_messages, max_new_tokens  # noqa: E402
from qdepth.tasks import DEPTHS, FAMILIES, N_ITEMS, make_item  # noqa: E402


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(M.MODELS))
    ap.add_argument("--bits", nargs="+", type=int, default=list(M.PRECISIONS))
    ap.add_argument("--families", nargs="+", default=list(FAMILIES))
    ap.add_argument("--formats", nargs="+", default=["cot", "direct"])
    ap.add_argument("--depths", nargs="+", type=int, default=list(DEPTHS))
    ap.add_argument("--n-items", type=int, default=N_ITEMS)
    ap.add_argument("--out", default=str(ROOT / "results" / "raw"))
    ap.add_argument("--mem-gb", type=float, default=M.MEM_BUDGET_GB,
                    help="memory for weights plus batches, which sets the batch sizes (default: sized for a 16 GB Mac)")
    args = ap.parse_args()
    M.MEM_BUDGET_GB = args.mem_gb
    log(f"memory budget {M.MEM_BUDGET_GB:g} GB")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    perf_path = out / "perf.jsonl"

    for name in args.models:
        for bits in args.bits:
            path = out / f"{name}_{bits}bit.jsonl"
            done = set()
            if path.exists():
                with open(path) as f:
                    for line in f:
                        r = json.loads(line)
                        done.add((r["format"], r["item_id"]))
            cells = []
            for fam in args.families:
                for fmt in args.formats:
                    for d in args.depths:
                        items = [make_item(fam, d, i) for i in range(args.n_items)]
                        items = [it for it in items if (fmt, it["id"]) not in done]
                        if items:
                            cells.append((fam, fmt, d, items))
            if not cells:
                log(f"{name} {bits}-bit: nothing to do")
                continue

            mx.reset_peak_memory()
            t0 = time.perf_counter()
            model, tok = M.load_model(name, bits)
            log(f"loaded {name} {bits}-bit in {time.perf_counter() - t0:.1f}s, weights {M.weight_gb(model):.2f} GB")

            with open(path, "a") as f_out, open(perf_path, "a") as f_perf:
                for fam, fmt, d, items in cells:
                    prompts = [M.encode_chat(tok, build_messages(it, fmt)) for it in items]
                    max_toks = [max_new_tokens(it, fmt) for it in items]
                    chunk = M.chunk_size(model, max(map(len, prompts)) + max(max_toks))
                    mx.reset_peak_memory()
                    secs = gen = 0.0
                    sizes = []
                    i = 0
                    while i < len(items):
                        n = min(chunk, len(items) - i)
                        try:
                            texts, token_ids, s = M.generate(model, tok, prompts[i:i + n], max_toks[i:i + n], n)
                        except RuntimeError as e:
                            if not M.is_oom(e) or n == 1:
                                raise
                            mx.clear_cache()
                            chunk = max(1, n // 2)
                            log(f"out of memory with {n} prompts; retrying with {chunk}")
                            continue
                        for it, p, mt, text, ids in zip(items[i:i + n], prompts[i:i + n], max_toks[i:i + n],
                                                        texts, token_ids):
                            f_out.write(json.dumps({
                                "model": name, "bits": bits, "family": fam, "format": fmt, "depth": d,
                                "item_id": it["id"], "prompt_tokens": len(p), "gen_tokens": len(ids),
                                "max_tokens": mt, "truncated": len(ids) >= mt, "text": text,
                            }) + "\n")
                        f_out.flush()
                        secs += s
                        gen += sum(map(len, token_ids))
                        sizes.append(n)
                        i += n
                    peak = mx.get_peak_memory() / 1e9
                    f_perf.write(json.dumps({
                        "model": name, "bits": bits, "family": fam, "format": fmt, "depth": d,
                        "n": len(items), "seconds": round(secs, 2), "gen_tokens": int(gen),
                        "prompt_tokens": sum(map(len, prompts)), "gen_tok_per_s": round(gen / secs, 1),
                        "batch_size": max(sizes), "weights_gb": round(M.weight_gb(model), 3),
                        "peak_mem_gb": round(peak, 2),
                    }) + "\n")
                    f_perf.flush()
                    log(f"{name} {bits}-bit {fam}/{fmt} N={d:2d}: {len(items)} items, {secs:6.1f}s, "
                        f"{gen / secs:6.0f} tok/s, chunk={max(sizes)}, peak {peak:.1f} GB")
            M.unload(model, tok)
            del model, tok


if __name__ == "__main__":
    main()
