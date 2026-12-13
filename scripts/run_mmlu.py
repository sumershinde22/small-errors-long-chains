"""MMLU reference point: single-step multiple-choice accuracy at each precision.

1,000 questions sampled with a fixed seed from the cais/mmlu "all" test split, asked zero-shot
in Qwen3's non-thinking chat format. The prediction is the letter (A-D) with the highest
next-token logit after the prompt, so no generation or answer parsing is involved.

Writes results/raw/mmlu_<model>_<bits>bit.jsonl (one line per question). Resumable.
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
import pandas as pd  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402

from qdepth import models as M  # noqa: E402

LETTERS = "ABCD"


def load_mmlu(n: int, seed: int) -> pd.DataFrame:
    path = hf_hub_download("cais/mmlu", "all/test-00000-of-00001.parquet", repo_type="dataset")
    df = pd.read_parquet(path)
    return df.sample(n=n, random_state=seed).reset_index(names="test_index")


def messages(row) -> list[dict]:
    subject = row.subject.replace("_", " ")
    options = "\n".join(f"{letter}. {choice}" for letter, choice in zip(LETTERS, row.choices))
    return [{"role": "user", "content": (
        f"The following is a multiple choice question about {subject}.\n\n{row.question}\n{options}\n\n"
        "Answer with only the letter (A, B, C or D) of the correct option."
    )}]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(M.MODELS))
    ap.add_argument("--bits", nargs="+", type=int, default=list(M.PRECISIONS))
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "results" / "raw"))
    args = ap.parse_args()

    qs = load_mmlu(args.n, args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in args.models:
        for bits in args.bits:
            path = out / f"mmlu_{name}_{bits}bit.jsonl"
            done = set()
            if path.exists():
                done = {json.loads(l)["test_index"] for l in open(path)}
            todo = qs[~qs.test_index.isin(done)]
            if todo.empty:
                print(f"{name} {bits}-bit: done", flush=True)
                continue
            model, tok = M.load_model(name, bits)
            letter_ids = []
            for letter in LETTERS:
                ids = tok.encode(letter, add_special_tokens=False)
                assert len(ids) == 1, (letter, ids)
                letter_ids.append(ids[0])
            letter_ids = mx.array(letter_ids)
            t0 = time.perf_counter()
            with open(path, "a") as f:
                for row in todo.itertuples():
                    tokens = M.encode_chat(tok, messages(row))
                    logits = model(mx.array([tokens]))[0, -1].astype(mx.float32)
                    letter_logits = logits[letter_ids]
                    probs = mx.softmax(letter_logits).tolist()
                    pred = int(mx.argmax(letter_logits).item())
                    f.write(json.dumps({
                        "model": name, "bits": bits, "test_index": int(row.test_index), "subject": row.subject,
                        "answer": int(row.answer), "pred": pred, "correct": pred == int(row.answer),
                        "letter_probs": [round(p, 4) for p in probs], "prompt_tokens": len(tokens),
                    }) + "\n")
            print(f"[{time.strftime('%H:%M:%S')}] MMLU {name} {bits}-bit: {len(todo)} questions in "
                  f"{time.perf_counter() - t0:.0f}s", flush=True)
            M.unload(model, tok)
            del model, tok


if __name__ == "__main__":
    main()
