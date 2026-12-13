# Small Errors, Long Chains: does quantization error compound with reasoning depth?

CS6180 Generative AI (Fall 2026) final project, Sumer Shinde. The proposal is in [`M1/`](M1/).

**Question.** When the number of reasoning steps is the only thing that changes, does the
accuracy cost of low-bit weight quantization grow with depth? If so, is that a constant extra
error at every step, or errors that get more likely deeper into the chain?

**Setup.** Qwen3 0.6B / 1.7B / 4B (non-thinking mode) at bf16, 8, 5, 4 and 3 bits (MLX group-wise
round-to-nearest, group size 64, quantized in memory at load time), on two synthetic task
families where every step is equally hard, at depths N = 1, 2, 4, 8, 12, 16 (200 items each),
answered step by step or directly. Plus a 1,000-question MMLU subset as the single-step
reference. Greedy decoding; the same items for every precision, so all comparisons are paired.
Results and what they mean: [`RESULTS.md`](RESULTS.md).

**Status.** The full sweep for 0.6B, 1.7B and 4B has run (72,000 graded answers plus 15,000 MMLU
answers, about 23 hours on an Apple M1 Pro with 16 GB); its raw outputs, tables and figures are in
[`results/`](results/). Qwen3-8B is too large for that Mac: `scripts/run_8b.sh` runs it on a Mac
with 32 GB or more, but it has not been run yet.

## Code structure

```
qdepth/       the experiment as a library: tasks, prompts, grader, model loading
scripts/      runners (sweep, MMLU, 8B), analysis, and the M2 figure/poster builders
tests/        unit tests
results/      raw outputs (JSONL), tables (CSV), figures, summary
M1/, M2/      proposal (LaTeX + PDF); poster, slides and video script
```

| Path | What it is |
|---|---|
| `qdepth/tasks.py` | Seeded generators: arithmetic chains (values stay in 1-99) and box swaps (5 boxes, N swaps) |
| `qdepth/prompts.py` | Chat prompts: one fixed 3-step worked example, then the problem; step-by-step or direct |
| `qdepth/grading.py` | Answer parsing and step-level first-error localization with an error taxonomy (no LLM judge) |
| `qdepth/models.py` | Load Qwen3 with MLX (pinned snapshots), quantize in memory, batched greedy generation |
| `scripts/run_sweep.py` | Runs model x precision x task x format x depth; resumable; logs throughput and memory |
| `scripts/run_mmlu.py` | MMLU reference (letter logits, zero-shot) |
| `scripts/run_all.sh` | The whole M2 run in order (core precisions first) |
| `scripts/run_8b.sh` | Qwen3-8B on a Mac with 32 GB or more: a cross-machine check, then the full design, into `results/<chip>_<memory>/` |
| `scripts/analyze.py` | All tables (`results/tables/*.csv`), figures (`results/figures/`), statistics, `results/summary.md` |
| `scripts/extra_checks.py` | Extra checks quoted in `RESULTS.md` (hazard within fixed depths, error subtypes, stops at the worked example's length, MMLU letter bias) |
| `scripts/make_m2_figures.py` | Large-type poster/slide figures (`M2/figures/`) from `results/tables/` |
| `scripts/render_m2.py` | Renders `M2/poster/poster.html` to the 40 x 27 in poster (PNG at 250 PPI, JPG, PDF) with headless Chrome |
| `tests/test_core.py` | Unit tests for generators, prompts and the grader |
| `results/raw/` | Raw generations (JSONL, one line per answer), MMLU answers and per-cell performance logs |
| `results/tables/`, `results/figures/`, `results/summary.md` | Output of `analyze.py` on `results/raw/` |
| `results/pass1/` | Snapshot of the pass-1 tables, figures and summary (100 items per cell, no depth 12) |
| `results/pilot*/` | Pilot runs that shaped the design (prompt format, worked example, batch-size check) |
| `RESULTS.md` | Findings, design changes from the proposal, limitations and next steps |
| `SETUP.md` | Running on another machine |
| `M2/` | M2 deliverables: poster, slide backup PDF and deck source, video script, submission kit |

## Libraries and versions

Python 3.12.3, on an Apple Silicon Mac ([`requirements.txt`](requirements.txt)):

| Package | Version | Used for |
|---|---|---|
| mlx, mlx-metal | 0.32.4 | Array framework on the Apple GPU; group-wise quantization (`nn.quantize`) |
| mlx-lm | 0.32.2 | Loading Qwen3 and batched greedy generation |
| transformers | 5.23.0 | Tokenizer and chat template (used through mlx-lm) |
| tokenizers | 0.23.3 | Fast tokenizer backend |
| safetensors | 0.8.0 | Model weight files |
| sentencepiece | 0.2.3 | Tokenizer dependency |
| huggingface_hub | 2.4.0 | Downloading pinned model snapshots and the MMLU data |
| numpy | 2.5.4 | Numerics; paired bootstrap over items |
| pandas | 3.1.1 | Tables |
| pyarrow | 26.0.1 | Reading the MMLU parquet files |
| scipy | 1.18.1 | Exact McNemar (binomial) tests |
| statsmodels | 0.15.0 | Conditional logit, logistic hazard trend, Holm correction |
| matplotlib | 3.11.2 | Figures |
| pillow | 13.0.0 | Poster image export (`render_m2.py`) |

`render_m2.py` also needs Google Chrome (headless) to render the poster; nothing else does.

## Reproduce

Needs an Apple Silicon Mac (MLX) with about 14 GB free for the three models.

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m unittest -v tests.test_core
sh scripts/run_all.sh          # about 23 hours on an M1 Pro; resumable
.venv/bin/python scripts/analyze.py
```

`results/raw/` already holds the M2 run, and the scripts skip items already in their output
files, so `run_all.sh` in this checkout finds nothing left to generate and only reruns
`analyze.py`. To regenerate everything from scratch,
point the runners and `analyze.py` at a new folder with `--out` (see [`SETUP.md`](SETUP.md)).
`analyze.py` alone rebuilds the tables, figures and summary from the committed raw outputs in
under a minute (the tables come out byte for byte identical); `extra_checks.py` then adds the
`extra_*.csv` tables.

Model snapshots are pinned in `qdepth/models.py`; task items are generated from fixed string
seeds (`qdepth/tasks.py`), so every run sees identical items.

Qwen3-8B, on a Mac with 32 GB or more: `sh scripts/run_8b.sh 2>&1 | tee -a run_8b.log`
