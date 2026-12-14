"""llama.cpp check: is the depth penalty the same for Q4_K_M, the 4-bit format Ollama uses?

Runs the synthetic tasks on llama.cpp's own server (llama-server) at BF16 and Q4_K_M, made
from the same pinned Qwen3 snapshot as the MLX runs (scripts/make_gguf.sh). Both precisions
run on llama.cpp, so the comparison is paired within one engine: a different engine changes
some greedy answers on its own, so these answers are never paired with the MLX ones.

Same items, same prompts and the same token ids as run_sweep.py (the Hugging Face tokenizer
and chat template are applied here and the ids are sent as-is), same token caps, greedy
decoding (temperature 0, top-k 1), no prompt caching. Output records have run_sweep.py's
fields plus engine and quant, so analyze.py's grader reads them unchanged. Q4_K_M is stored
as bits=4 in the records.

    python scripts/run_llamacpp.py                       # 1.7B, BF16 then Q4_K_M, full design
    python scripts/run_llamacpp.py --depths 1 4 --n-items 10 --out /tmp/x   # quick check
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qdepth.prompts import build_messages, max_new_tokens  # noqa: E402
from qdepth.tasks import DEPTHS, FAMILIES, N_ITEMS, make_item  # noqa: E402

MODELS = {"1.7B": ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")}  # as in qdepth/models.py
GGUF_DIR = Path.home() / ".cache" / "qdepth" / "gguf"
QUANTS = {"BF16": 16, "Q4_K_M": 4}
CTX_PER_SLOT = 1536  # longest prompt + token cap in the design is 1,266


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def encoder(name: str):
    from transformers import AutoTokenizer

    repo, rev = MODELS[name]
    tok = AutoTokenizer.from_pretrained(repo, revision=rev)

    def encode(messages):  # identical to qdepth.models.encode_chat
        text = tok.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False, tokenize=False)
        return tok.encode(text, add_special_tokens=False)
    return encode


def post(url: str, body: dict, timeout: float = 600) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


class Server:
    def __init__(self, gguf: Path, slots: int, port: int, log_path: Path):
        self.url = f"http://127.0.0.1:{port}"
        self.log = open(log_path, "a")
        self.proc = subprocess.Popen(
            ["llama-server", "-m", str(gguf), "--port", str(port), "--host", "127.0.0.1",
             "-np", str(slots), "-c", str(slots * CTX_PER_SLOT), "--no-kv-unified", "-ngl", "999",
             "--no-webui", "--no-cache-prompt", "--seed", "0"],
            stdout=self.log, stderr=subprocess.STDOUT)
        for _ in range(600):
            if self.proc.poll() is not None:
                raise SystemExit(f"llama-server exited (code {self.proc.returncode}); see {log_path}")
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=2) as r:
                    if json.loads(r.read()).get("status") == "ok":
                        break
            except OSError:
                pass
            time.sleep(1)
        else:
            raise SystemExit("llama-server did not become ready")
        self.props = json.loads(urllib.request.urlopen(self.url + "/props", timeout=10).read())

    def complete(self, ids: list[int], max_tokens: int) -> dict:
        return post(self.url + "/completion", {
            "prompt": ids, "n_predict": max_tokens, "temperature": 0.0, "top_k": 1,
            "cache_prompt": False, "stream": False, "return_tokens": True,
        })

    def close(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.log.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="1.7B", choices=list(MODELS))
    ap.add_argument("--quants", nargs="+", default=list(QUANTS), choices=list(QUANTS))
    ap.add_argument("--families", nargs="+", default=list(FAMILIES))
    ap.add_argument("--formats", nargs="+", default=["cot", "direct"])
    ap.add_argument("--depths", nargs="+", type=int, default=list(DEPTHS))
    ap.add_argument("--n-items", type=int, default=N_ITEMS)
    ap.add_argument("--slots", type=int, default=16, help="parallel requests (llama-server -np)")
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--out", default=str(ROOT / "results" / "llamacpp"))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    encode = encoder(args.model)
    version = subprocess.run(["llama-server", "--version"], capture_output=True, text=True)
    version = (version.stdout + version.stderr).split("\n")[0].removeprefix("version: ")  # "1.1.1 (build 12977, commit ...)"
    log(f"llama-server {version}")

    for quant in args.quants:
        bits = QUANTS[quant]
        path = out / f"{args.model}_{bits}bit.jsonl"
        done = set()
        if path.exists():
            done = {(r["format"], r["item_id"]) for r in map(json.loads, open(path))}
        cells = []
        for fam in args.families:
            for fmt in args.formats:
                for d in args.depths:
                    items = [it for it in (make_item(fam, d, i) for i in range(args.n_items)) if (fmt, it["id"]) not in done]
                    if items:
                        cells.append((fam, fmt, d, items))
        if not cells:
            log(f"{args.model} {quant}: nothing to do")
            continue
        gguf = GGUF_DIR / f"Qwen3-{args.model}-{quant}.gguf"
        if not gguf.exists():
            raise SystemExit(f"{gguf} not found; run scripts/make_gguf.sh first")
        (ROOT / "results" / "logs").mkdir(parents=True, exist_ok=True)
        server = Server(gguf, args.slots, args.port, ROOT / "results" / "logs" / "llamacpp_server.log")
        log(f"serving {gguf.name} with {args.slots} slots")
        try:
            with open(path, "a") as f_out, open(out / "perf.jsonl", "a") as f_perf, \
                    ThreadPoolExecutor(args.slots) as pool:
                for fam, fmt, d, items in cells:
                    prompts = [encode(build_messages(it, fmt)) for it in items]
                    caps = [max_new_tokens(it, fmt) for it in items]
                    t0 = time.perf_counter()
                    resps = list(pool.map(server.complete, prompts, caps))
                    secs = time.perf_counter() - t0
                    gen = 0
                    for it, p, cap, r in zip(items, prompts, caps, resps):
                        n = int(r.get("tokens_predicted", len(r.get("tokens", []))))
                        gen += n
                        f_out.write(json.dumps({
                            "model": args.model, "bits": bits, "family": fam, "format": fmt, "depth": d,
                            "item_id": it["id"], "prompt_tokens": len(p), "gen_tokens": n, "max_tokens": cap,
                            "truncated": r.get("stop_type") == "limit", "text": r["content"],
                            "engine": f"llama.cpp {version}", "quant": quant, "stop_type": r.get("stop_type"),
                        }) + "\n")
                    f_out.flush()
                    f_perf.write(json.dumps({
                        "model": args.model, "bits": bits, "quant": quant, "family": fam, "format": fmt, "depth": d,
                        "n": len(items), "seconds": round(secs, 2), "gen_tokens": gen,
                        "prompt_tokens": sum(map(len, prompts)), "gen_tok_per_s": round(gen / secs, 1),
                        "slots": args.slots, "engine": f"llama.cpp {version}",
                    }) + "\n")
                    f_perf.flush()
                    log(f"{args.model} {quant} {fam}/{fmt} N={d:2d}: {len(items)} items, {secs:6.1f}s, "
                        f"{gen / secs:6.0f} tok/s")
        finally:
            server.close()


if __name__ == "__main__":
    main()
