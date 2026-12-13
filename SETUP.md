# Running on another machine

Clone the repository; the Python environment and the models are rebuilt on the new machine.

```bash
git clone https://github.com/sumershinde22/small-errors-long-chains.git
cd small-errors-long-chains
```

**What the clone has:** the code, the M2 run's raw outputs (`results/raw/`), its tables, figures
and summary, and the M1/M2 deliverables. That is enough to rerun the analysis, rebuild the
figures and write the report on any machine with Python 3.12. New model runs need an Apple
Silicon Mac (MLX).

**What it doesn't have:**

- `.venv/`: make a new one (below).
- The models: they download from Hugging Face on first use, at the revisions pinned in
  `qdepth/models.py` (Qwen3 0.6B, 1.7B and 4B: 13 GB; Qwen3-8B: 16 GB more). The MMLU file
  downloads the same way. If the new machine's internet is slow, you can copy
  `~/.cache/huggingface/hub/models--Qwen--Qwen3-*` across instead, as an archive or with
  `rsync -a` so the symlinks inside survive.

**New runs go in their own folder.** `run_sweep.py` and `run_mmlu.py` write to `results/raw/` by
default and skip items already there, so in this clone they would skip everything the M1 Pro ran
and append anything new to its files. Pass `--out results/<machine>/` (for example
`--out results/M5_Pro_48GB`) for anything new. `scripts/run_8b.sh` already does this.

## Apple Silicon Mac

The main pipeline runs unchanged. Install Python 3.12 (python.org or Homebrew), then:

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m unittest -v tests.test_core
.venv/bin/python scripts/analyze.py --out results/check   # rebuilds the M2 tables and figures
```

**Qwen3-8B** needs 32 GB of memory or more (16.4 GB of bf16 weights):

```bash
sh scripts/run_8b.sh 2>&1 | tee -a run_8b.log   # resumable; writes to results/<chip>_<memory>/
```

It first reruns a small 0.6B slice exactly as the M1 Pro ran it (up to ~20 min), to measure how
much the machine alone changes greedy outputs, then runs 8B at bf16 and 4 bits, then 8 and 3,
MMLU, then 5 bits. Stopping after the bf16 and 4-bit sweep still gives a complete paired
comparison on both task families (without 8B's MMLU numbers). Leave the script alone while it runs (sh reads it as it goes).

For the small models, `qdepth/models.py` sizes batches for a 16 GB Mac (`MEM_BUDGET_GB = 10.0`).
That is safe on a bigger Mac but leaves memory unused; `run_sweep.py --mem-gb <n>` sets a larger
budget (about half the machine's RAM). Keep it the same across restarts of one run.

## Windows, Linux or an Intel Mac: analysis only

MLX needs an Apple Silicon GPU, so `requirements.txt` will not install here and no new model runs
are possible. The tests, the analysis and the figures need only the scientific packages:

```bash
python3.12 -m venv .venv                # Windows: py -3.12 -m venv .venv
source .venv/bin/activate               # Windows: .venv\Scripts\activate
pip install numpy==2.5.4 pandas==3.1.1 pyarrow==26.0.1 scipy==1.18.1 statsmodels==0.15.0 \
    matplotlib==3.11.2 pillow==13.0.0
python -m unittest -v tests.test_core
python scripts/analyze.py --out results/check
```

## Bringing results back

Commit the new machine's output folder under its own name (`results/<machine>/`), never into
`results/raw/`. Paired comparisons must stay on
one machine: in a pilot, 1 of 240 greedy answers changed when only the batch size differed.
`scripts/analyze.py` reads `results/raw/` unless you pass `--raw`; when you point it at another
machine's results, give it its own `--out` too, or it overwrites `results/tables/`,
`results/figures/` and `results/summary.md`.
