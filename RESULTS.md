# Results (M2): does quantization error compound with reasoning depth?

**Status, Nov 15, 2026.** The full design has run; pass 2 finished at 2:09 AM. It covers:

- **Models and precisions:** Qwen3-0.6B, 1.7B and 4B, each at bf16, 8, 5, 4 and 3 bits.
- **Tasks:** arithmetic chains and box swaps, answered step by step or directly.
- **Depths:** 1, 2, 4, 8, 12 and 16 steps, with 200 items per cell.

That is 72,000 graded generations, plus 1,000 MMLU questions per model and precision. Every number
below comes from the final tables in [`results/tables/`](results/tables/). The pass-1 snapshot
(100 items per cell, no depth 12) is kept in [`results/pass1/`](results/pass1/), and
[What pass 2 changed](#what-pass-2-changed) lists the differences.

## TL;DR

1. **The cost of quantization grows with depth.**
   - At 4 bits, Qwen3-1.7B and 4B lose at most 3 points on 1- and 2-step chains (step-by-step
     answers; none of these gaps is significant), but 4-27.5 points on 16-step chains, all of them
     significant. On MMLU they lose only 1.7 and 3.2 points.
   - At 3 bits, Qwen3-4B still gets every 1- and 2-step arithmetic chain right, but loses 39
     points at 16 steps (81 on box swaps).
2. **Per-step error rates fall in the predicted order: 3-bit > 4-bit > 5-bit > 8-bit ≈ bf16.**
   At 1.7B and 4B, 8 bits stays within 0.15 errors per 100 steps of bf16. 5 bits adds 0.3-1.2
   errors per 100 box-swap steps (and nothing measurable on arithmetic), 4 bits adds 0.15-4.0, and
   3 bits adds 2.6-60.
3. **The extra errors are not a constant per-step slip, so H2 is rejected.**
   - When quantization adds errors to a model that still follows the format, the chance that a
     chain first goes wrong at step k rises over the first few steps. For 4B at 3 bits this holds
     within chains of a fixed length, not just when lengths are pooled. At bf16 it is flat or
     falling.
   - The rise does not continue to the end. Later in the chain the hazard levels off or falls, and
     in 3-bit Qwen3-4B's arithmetic the middle of a chain is harder than its last steps, in 8- to
     16-step chains alike.
   - The errors that grow are tracking errors: following the wrong instruction, carrying a wrong
     value forward, losing or duplicating a box's contents. Only 10 of the 194 first errors that
     3-bit Qwen3-4B makes in arithmetic are miscalculations.
4. **Writing the steps out protects, but H3's exact test is not possible.**
   - At 2 steps, 3-bit Qwen3-4B answering directly loses 45.5 points on arithmetic and 39 on box
     swaps. Written step by step, it loses 0 and 22.
   - Direct answers fail at depth even in bf16, so there is no room to test whether their gap
     grows faster than the step-by-step gap past 2-4 steps.
5. **Bigger models are more robust, but size does not remove the depth effect.** At 4 bits, 4B
   loses 4 and 9.5 points at 16 steps against 18.5 and 27.5 for 1.7B, and all four losses are
   significant. At 3 bits, 0.6B produces no usable output, and 4B makes about a sixth as many
   arithmetic errors per step as 1.7B.
6. **A depth-aware rule for step-by-step answers** (1.7B and 4B):

   | Precision | Depth penalty |
   |---|---|
   | 8 bits | none detected |
   | 5 bits | none at any single depth; slightly more box-swap errors per step |
   | 4 bits | within 5 points up to 8 steps; 4-27.5 points at 16 (1.7B already loses 21 on 12-step box swaps) |
   | 3 bits | within 5 points only on arithmetic up to 4 steps, and only on 4B |

   On 4B, 5-bit weights cost 0.5 GB more than 4-bit (2.77 vs 2.26 GB).

## What pass 2 changed

Pass 2 doubled every cell to 200 items and added 12-step chains. Most accuracy gaps moved by a few
points: at most 5.5 for step-by-step answers at 1.7B and 4B, and up to 10 in some of 0.6B's cells
and the direct-answer cells. Four findings changed:

1. **4B's 4-bit losses at 16 steps are now significant:** -4 points on arithmetic and -9.5 on box
   swaps. In pass 1 they were -5 and -10, with Holm p = 0.31 and 0.11.
2. **5 bits is not quite free.** On box swaps it adds 1.2 errors per 100 steps for 1.7B and 0.3 for
   4B, both significant, although no single-depth accuracy gap is. The small 8-bit increase that
   pass 1 found for 4B box swaps (+0.17 per 100 steps) is gone (+0.01).
3. **The hazard does not keep rising** (see H2). With depth 12 and twice as many long chains, the
   rise turns out to sit in the first few steps; later the hazard levels off or falls. Pass 1's
   16-step arithmetic chains already showed the drop at steps 13-16 (2.4%), but its table stopped
   at step 12.
4. **The worked example's length matters** (see Surprises). At 4 bits, 0.6B and 1.7B stop after 3
   steps, the example's length, in 9 and 10 of the 200 4-step arithmetic chains. This makes their
   4-step gaps (-6 and -5 points) significant.

## What was built

- **The `qdepth` package:**
  - **Tasks:** seeded generators for arithmetic chains (every value stays in 1-99) and for box
    swaps (5 boxes, N swaps).
  - **Prompts:** chat prompts with one fixed 3-step worked example.
  - **Grading:** a step-level grader that finds the first wrong step and classifies the error, with
    no LLM judge.
  - **Generation:** MLX loading with in-memory quantization, and batched greedy generation that
    sizes each batch to the free memory.
- **Scripts:**
  - `run_sweep.py` is resumable and logs throughput and memory.
  - `run_mmlu.py` scores MMLU by comparing the logits of the answer letters.
  - `analyze.py` recomputes every table, figure and test from the raw outputs.
  - `extra_checks.py` produces the additional checks quoted in this file.
  - `run_all.sh` runs both passes.
- **Tests:** `tests/test_core.py` covers the generators, prompts and grader.
- **Qwen3-8B:** `scripts/run_8b.sh` runs the same design on a Mac with 32 GB or more. It has not
  run yet, because its 16.4 GB of bf16 weights do not fit on the 16 GB M1 Pro.
- **The run in numbers:** 72,000 generations (6.29 million generated tokens) and 15,000 MMLU
  answers, in about 23 hours on an Apple M1 Pro with 16 GB (03:18 on Nov 14 to 02:09 on Nov 15).
  Pass 1 took the first 10 hours.

## Design as run, and changes from the proposal

| | Proposal (M1) | As run | Why |
|---|---|---|---|
| Precisions | bf16, 8, 4, 3 bits | bf16, 8, **5**, 4, 3 bits | To find where between 8 and 4 bits the losses start |
| Depths and items | N = 1, 2, 4, 8, 12, 16; 200 items | As proposed, in two passes: N = 1, 2, 4, 8, 16 with 100 items first, then depth 12 and a top-up to 200 | A complete, balanced design existed after 10 hours; the full one took 23 |
| Prompts | Not fixed | One fixed 3-step worked example (one-shot) for both formats. Each step line restates its instruction | Without an example, the pilot's direct answers from 0.6B just echoed the start value or a box letter. Restating the instruction shows which one the model followed |
| Per-step error ε | Fit Acc(N) ≈ a(1-ε)^N to accuracy | First errors / steps at risk (the maximum-likelihood estimate under a constant per-step rate), with CIs from a paired bootstrap over items | Uses every step, and still works when bf16 makes no errors (ceiling) or accuracy is at the floor |
| Regression | Mixed-effects logistic, item as a random effect | Conditional logit stratified by item, plus exact McNemar tests per depth (Holm-corrected) | Removes item difficulty exactly for paired data, with no assumption about its distribution |
| Error taxonomy | Arithmetic slip, wrong carried value, skipped step, looping or format | instruction (wrong one, or skipped ahead), carry, execution, format, final | The same categories, made machine-checkable |
| Not run yet | GSM-Symbolic; llama.cpp Q4_K_M; Qwen3-8B and Llama-3.2-3B as stretch goals | Planned for M3 | The proposal's timeline puts them in Dec 5-10 |

## H1: does the precision penalty grow with depth? Mostly yes

![Accuracy vs depth](results/figures/fig1_accuracy_vs_depth.png)

*`fig1_accuracy_vs_depth`:* final-answer accuracy against depth. Each panel is one model and one task/format.

**Accuracy change vs bf16, step-by-step answers.** Values are percentage points, with 200 items
per cell. **Bold** marks an exact McNemar test that stays significant after Holm correction. For
MMLU (1,000 questions), bold means a single McNemar test with p < 0.05.

| Model | Bits | Arithmetic, N=1 | Arithmetic, N=16 | Box swaps, N=1 | Box swaps, N=16 | MMLU |
|---|---|---|---|---|---|---|
| 1.7B | 8 | 0 | 0 | 0 | -3 | -0.1 |
| 1.7B | 5 | 0 | +0.5 | +0.5 | +0.5 | +1.1 |
| 1.7B | 4 | 0 | **-18.5** | +1 | **-27.5** | -1.7 |
| 1.7B | 3 | **-32** | **-98.5** | **-96.5** | **-43.5** | **-24.2** |
| 4B | 8 | 0 | 0 | 0 | +0.5 | +0.3 |
| 4B | 5 | 0 | 0 | -0.5 | +1.5 | -0.1 |
| 4B | 4 | 0 | **-4** | -0.5 | **-9.5** | **-3.2** |
| 4B | 3 | 0 | **-39** | **-7** | **-81** | **-13.3** |

**Per-step error rate ε**, step-by-step answers. Values are first errors per 100 steps at risk, with
1,200 chains per cell. **Bold** marks a paired-bootstrap 95% CI for the difference from bf16 that
excludes zero.

| Model | Task | bf16 | 8-bit | 5-bit | 4-bit | 3-bit |
|---|---|---|---|---|---|---|
| 0.6B | arithmetic | 0.42 | 0.38 | 0.48 | 0.60 | **99.9 (collapse)** |
| 0.6B | box swaps | 43.8 | 44.4 | **59.6** | **74.6** | **100 (collapse)** |
| 1.7B | arithmetic | 0.04 | 0.04 | 0.05 | **0.76** | **16.5** |
| 1.7B | box swaps | 5.44 | 5.58 | **6.65** | **9.46** | **65.9** |
| 4B | arithmetic | 0 | 0 | 0 | **0.15** | **2.61** |
| 4B | box swaps | 0.59 | 0.60 | **0.88** | **2.27** | **25.6** |

![Per-step error rate](results/figures/fig2_per_step_error.png)

*`fig2_per_step_error`:* per-step error rate by precision, on a log scale.

- **8 bits matches bf16 in every step-by-step cell.** No accuracy gap at any depth is significant,
  none is larger than 3.5 points, and no per-step rate differs significantly from bf16. The
  exceptions to H1's "8 bits matches bf16" are 0.6B's direct answers and its MMLU score (see
  Surprises).
- **5 bits** shows no significant accuracy gap at any depth for 1.7B and 4B (the largest is -5.5
  points), but it is not entirely free. On box swaps it adds 1.2 errors per 100 steps for 1.7B
  (95% CI 0.6 to 1.75) and 0.3 for 4B (0.1 to 0.5). The bootstrap CIs are not corrected for the 24
  comparisons, but both exclude zero. At 0.6B, box swaps get clearly worse (+15.8 errors per 100
  steps).
- **4 bits** makes significantly more errors per step for 1.7B and 4B on both tasks, and the
  accuracy gap appears mainly deep in the chain.
  - For 1.7B, the per-depth tests are significant at 12 and 16 steps on both tasks: -5 and -18.5
    points on arithmetic, -21 and -27.5 on box swaps. The one other significant gap, -5 points on
    4-step arithmetic, comes from the model stopping at the worked example's length (see
    Surprises).
  - For 4B, only the 16-step gaps are significant: -4 points on arithmetic (8 chains lost, none
    gained; Holm p = 0.047) and -9.5 on box swaps (Holm p = 0.008).
- **3 bits** shows the textbook compounding shape on Qwen3-4B. From N = 1 to 16, the gap grows:
  - arithmetic: 0, 0, -2.5, -11, -27, -39;
  - box swaps: -7, -22, -27, -65, -73, -81.
- **The smallest model suffers most**, as H1 predicted.
  - At 4 bits, the extra errors per 100 box-swap steps are +30.9 for 0.6B, +4.0 for 1.7B and +1.7
    for 4B.
  - At 3 bits, 0.6B collapses entirely. 1.7B makes 16.5 errors per 100 arithmetic steps, 4B makes
    2.6.
  - On arithmetic at 4 bits, 0.6B shows no significant change (+0.18 per 100 steps), but from a
    bf16 rate already ten times 1.7B's (0.42 vs 0.04).

![MMLU vs depth](results/figures/fig5_benchmark_vs_depth.png)

*`fig5_benchmark_vs_depth`:* accuracy change vs bf16 on MMLU, on 1-step arithmetic and on 16-step
arithmetic.

**Single-step benchmarks hide the 4-bit cost.** H1 expected the gap at N=1 and on MMLU to stay
within about 2 points.

- **At 4 bits**, this roughly holds: -0.5 to +1 points at N=1, and -1.7 (1.7B) and -3.2 (4B) on
  MMLU, against 4-27.5 points at N=16.
- **At 3 bits**, it does not: MMLU already drops 13-24 points. Even so, Qwen3-4B at 3 bits scores
  100% on 1-step arithmetic.

**The regression test is uninformative in most cells.** The conditional logit's precision ×
log2 N interaction tells us little there, for two reasons:

- **Ceiling.** Where bf16 is perfect or nearly so (arithmetic at 1.7B and 4B, box swaps at 4B),
  almost every changed answer is a loss, so the log-odds are poorly identified. Even 3-bit 4B box
  swaps, whose gap grows from -7 to -81 points, gives an interaction of -0.18 (95% CI -1.03 to
  0.67).
- **Floor.** Where every precision drops to the floor (direct answers beyond 2-4 steps, and box
  swaps near the 20% chance level), the gap shrinks with depth just because bf16 falls too. That
  makes the coefficients positive, for example +1.11 per doubling for 4B box swaps answered
  directly at 3 bits.

Where the regression can work, it agrees with the rest. 1.7B box swaps answered step by step is the
clearest case away from both the ceiling and the floor (bf16 falls from 98% at N=1 to 62% at
N=16). There, 4 bits gives -0.93 log-odds per doubling of N (95% CI -1.29 to -0.57), while 8 bits
(-0.13, CI -0.46 to 0.21) and 5 bits (+0.20, CI -0.12 to 0.53) show no interaction. So the
per-step error rate is the main H1 statistic, as the proposal planned for results near the floor.
For M3, the regression will be limited to cells away from the ceiling and the floor.

## H2: a constant per-step slip, or errors more likely deeper in the chain? Not constant, and not simply rising

![First-error hazard](results/figures/fig3_hazard_by_step.png)

*`fig3_hazard_by_step`:* first-error hazard by step, the share of chains still correct before step k
that go wrong at step k, pooled over chain lengths.

**Trend in the first-error hazard**, fitted as logit h_k = a + b·log2 k. The table gives b; b > 0
means errors become more likely later in the chain. **Bold** marks p < 0.05, and "n/a" means fewer
than 15 first errors.

| Model | Task | bf16 | 8-bit | 5-bit | 4-bit | 3-bit |
|---|---|---|---|---|---|---|
| 0.6B | arithmetic | **-0.39** | **-0.30** | **-0.43** | -0.12 | n/a (fails at step 1) |
| 0.6B | box swaps | +0.10 | +0.09 | **-0.18** | **-0.66** | n/a (fails at step 1) |
| 1.7B | arithmetic | n/a (3 errors) | n/a (3) | n/a (4) | **-0.45** | **+0.53** |
| 1.7B | box swaps | -0.04 | -0.03 | -0.04 | **+0.18** | **+0.36** |
| 4B | arithmetic | n/a (0) | n/a (0) | n/a (0) | n/a (13) | **+0.50** |
| 4B | box swaps | -0.21 | -0.17 | -0.12 | **+0.25** | **+0.59** |

- **At bf16, 8 and 5 bits the hazard is flat or slightly falling** for 1.7B and 4B box swaps
  (|b| ≤ 0.21, none significant). 0.6B's arithmetic hazard falls instead, so its errors cluster at
  the start.
- **The fitted trend is positive for 1.7B and 4B at 3 bits on both tasks, and at 4 bits on box
  swaps:** wherever quantization adds errors to a model that still handles the first steps. The
  exceptions are 1.7B at 4 bits on arithmetic (the step-1 effect described below) and 0.6B, whose
  errors cluster at step 1.
- **But the rise is not steady.** Pooled over chain lengths, 4B at 3 bits goes:
  - arithmetic: 0.4% at steps 1 and 2, 2.4% at steps 3-4, 4.3% at 5-8 and 3.7% at 9-16;
  - box swaps: 10% at step 1, 28% at step 2, 44% at steps 3-4, then down to 35% at 5-8 and 11% at
    9-16.
  - 1.7B at 3 bits on arithmetic is not a smooth curve either: it has a spike at step 3 (see
    Surprises).

**Is the shape real, or an artifact of pooling?** Four checks, all for 4B at 3 bits:

1. **The early rise holds within a fixed chain length.** Steps after 8 exist only in 12- and
   16-step chains, so a pooled curve mixes chains of different lengths. Within each length, the
   hazard is:

   | Chain length and task | Step 1 | 2 | 3-4 | 5-8 | 9-12 | 13-16 |
   |---|---|---|---|---|---|---|
   | 12 steps, arithmetic | 1.0% | 0% | 1.0% | 6.4% | 2.5% | |
   | 16 steps, arithmetic | 1.5% | 0% | 4.3% | 3.6% | 6.8% | 1.5% |
   | 12 steps, box swaps | 16% | 26% | 48% | 32% | 6% | |
   | 16 steps, box swaps | 10% | 36% | 53% | 34% | 18% | 10% |

   In each of these lengths, and in 8-step chains (`extra_hazard_within_depth.csv`), the hazard
   rises over the first steps, then falls before the chain ends.
2. **Step 1 is not harder in longer problems.** The step-1 error rate is 0-1.5% on arithmetic and
   7.5-16% on box swaps, with no steady trend across depths. So the longer instruction list does
   not by itself cause the later errors.
3. **Survivor bias works against a rising hazard.** Items differ in difficulty, and only chains
   that survived reach the later steps. Those tend to be the easier items, which pulls the observed
   hazard down as k grows. So the early rise is, if anything, understated. Selection can also
   explain the late fall on box swaps, where few chains survive: of the 200 16-step chains, 29 are
   still correct at step 5 and 7 at step 9.
4. **In arithmetic the late fall is harder to blame on selection.** Most chains survive (118 of the
   200 16-step chains are still correct at step 13), and the fall is in one kind of error:
   wrong-instruction errors go from 20 at steps 9-12 of the 16-step chains to none at steps 13-16.
   The peak also moves with chain length: steps 3-4 in 8-step chains, 5-8 in 12-step chains and
   9-12 in 16-step chains.

So in arithmetic the chance of an error depends on where a step sits in the chain, not only on how
many steps came before it. One reading is a serial-position effect: the middle of a long list of
instructions is the hardest part to keep track of, and the start and the end are easier, much like
the U-shaped position effect Liu et al. (2024, "Lost in the Middle") found for information in long
contexts. M3 will test this with a hazard model that has step index and steps remaining as separate
terms.

**The constant-rate model is visibly wrong for these cells.** For 4B at 3 bits on arithmetic,
ε = 2.6 per 100 steps, so (1-ε)^N predicts 97% of 1-step chains fully correct and 65% of 16-step
chains. The observed shares are 100% and 55.5%.

![Error types](results/figures/fig4_error_types.png)

*`fig4_error_types`:* type of the first error, as a share of all step-by-step chains.

**The errors that grow are tracking errors, not computation slips.** This matches the alternative
the proposal gave to H2: a model losing track of which instruction comes next and of the current
state, rather than a fixed chance of a local slip.

- **Arithmetic, 4B at 3 bits.** Of its 194 chains with a wrong step, the first wrong step:
  - follows the wrong instruction (80) or jumps ahead to the next one (55), 135 in all;
  - carries a wrong value into the next line in 48;
  - is a miscalculation in only 10;
  - is missing in 1.
- **Box swaps, 4B at 3 bits.** Of its 835 failed chains:
  - 627 corrupt the state while copying it forward: an item lost or duplicated (412), or a box the
    swap did not touch changing (215);
  - 165 apply the wrong swap: the wrong pair (135) or a later step's (30);
  - 29 get every step right but then give the wrong final answer;
  - 14 fail in other ways.

**A second, different way that depth hurts.** At 4 bits, two-thirds of 1.7B's failed 16-step
arithmetic chains go wrong at step 1:

- 26 of the 200 16-step chains go wrong at step 1: 22 apply the wrong operation, and 4 jump ahead
  to step 2's. In 21 of the 22, the number is right and the operation is not (e.g. "28 + 3" for
  "multiply by 3").
- Shorter chains almost never fail at step 1 (3 of the 200 12-step chains, and none with fewer
  steps), and only 13 of the 174 16-step chains that got step 1 right fail later.

So a longer problem statement can break the very first step. That is an effect of prompt length,
not of errors accumulating, and it is why this cell's fitted slope is negative (-0.45). Box swaps
at the same precision show both effects: the step-1 error rate rises steadily with depth (from 1%
at N=1 to 14% at N=16), and the steps after the second fail more often than the first two (11-13%
vs 5-7% per step, pooled).

## H3: does writing the steps out limit the damage? Partly, and the planned test is not possible

- **Direct answers fail at depth even at full precision.** From 4 steps on, bf16 answering
  directly gets at most 17.5% of arithmetic chains right (2% or less at 8-16 steps). On box swaps
  it stays near the 20% chance level (18.5-25.5%). With no room to fall, the direct-answer gap
  cannot grow faster than the step-by-step one.
- **Where direct answers still work, they lose more.** Accuracy at 1-2 steps for Qwen3-4B, bf16 →
  3-bit:

  | Format | Arithmetic, 1 step | Arithmetic, 2 steps | Box swaps, 1 step | Box swaps, 2 steps |
  |---|---|---|---|---|
  | Direct answer | 100 → 98.5 | 88 → 42.5 | 88.5 → 36 | 68 → 29 |
  | Step by step | 100 → 100 | 100 → 100 | 100 → 93 | 99.5 → 77.5 |

  At 4 bits the same pattern holds, and with 200 items it is significant: answering directly costs
  10 points on 2-step arithmetic, 14 on 1-step box swaps and 8.5 on 2-step box swaps, while step by
  step costs 0-3 points in those cells, none significant.
- **The exception: 1.7B at 3 bits.** On 1-step problems it does worse step by step than directly:
  68% vs 89.5% on arithmetic, 1.5% vs 41% on box swaps. At this precision it no longer follows the
  step format:
  - It writes more steps than asked in every 1-step box-swap chain and in 19% of 1-step arithmetic
    chains, continuing with the worked example's operations.
  - 71% of its box-swap chains go wrong by corrupting the five-box state.

  So writing the steps out protects only while the model can still write them.

## Model size

Bigger models are more robust at every precision, but no size removes the depth effect.

- **0.6B is fragile.** 5 bits already hurts its box swaps, 4 bits breaks its direct answers (see
  Surprises), and 3 bits destroys its output entirely: 99-100% of its chains are format failures.
- **1.7B** is safe at 8 bits and nearly so at 5 (slightly more box-swap errors per step), loses
  18.5-27.5 points at 16 steps at 4 bits, and breaks at 3 bits.
- **4B** is safe at 8 bits and nearly so at 5, and loses 4-9.5 points at 16 steps at 4 bits. At 3
  bits it is usable for short arithmetic but not for long chains.

The 8B run would test whether the 4-bit penalty keeps shrinking at the model size people most
often run locally.

## Efficiency on the M1 Pro (16 GB)

| Model | Weights at bf16 / 8 / 5 / 4 / 3 bits (GB) | Throughput at bf16 → 4 bits (generated tokens/s) |
|---|---|---|
| 0.6B | 1.19 / 0.63 / 0.41 / 0.34 / 0.26 | 284 → 277 |
| 1.7B | 3.44 / 1.83 / 1.18 / 0.97 / 0.75 | 131 → 124 |
| 4B | 8.04 / 4.27 / 2.77 / 2.26 / 1.76 | 23 → 49 |

- **Memory.** 4 bits cuts the weights by about 3.6×. Each group of 64 weights also stores a scale
  and a bias, which adds about half a bit per weight.
- **Speed.** Only 4B gets faster: about 2× at every quantized precision. At 0.6B and 1.7B the
  quantized models are no faster, and 1.7B at 8, 5 and 4 bits is 5-6% slower. 0.6B at 3 bits only
  looks faster (337 tokens/s) because it fills its token limit with junk.
- **What throughput means here:** generated tokens per second of wall-clock time over the whole
  sweep. It includes reading the prompts, and batch sizes adapt to free memory, so the bf16 4B
  model, with the least memory left over, also ran the smallest batches.
- **Peak memory** was 7.9-10.4 GB in every run. It is set by that batching, so it does not measure
  the model's footprint.

## Surprises

1. **0.6B at 4 bits answers with the template.** Answering arithmetic directly, 1,198 of its 1,200
   answers are literally "Answer: <number>", copied from the instruction. Its step-by-step
   arithmetic at the same precision is barely affected (88-99% correct, against 93.5-99.5% at
   bf16). 1.7B at 3 bits does the same in 97 of its 1,200 direct box-swap answers.
2. **At 4 bits, 0.6B and 1.7B sometimes stop at the worked example's length.** On 4-step
   arithmetic they write 3 steps, as the example does, and then answer: 9 and 10 of the 200 chains.
   No bf16, 8-bit or 5-bit run does this, and at 4 bits neither model does it on longer problems.
   These stops are 9 of the 12 chains 0.6B loses at 4 steps and all 10 that 1.7B loses, which is
   what makes those two gaps significant.
3. **1.7B at 3 bits repeats the previous step.** It makes 472 wrong-instruction errors in
   arithmetic:
   - 307 of them fall at step 3;
   - 314 repeat the previous step's operation (252 of these at step 3), for example "subtract 10"
     again instead of "subtract 6".

   Together with the extra steps on 1-step problems (see H3), this gives its odd arithmetic curve:
   68% at 1 step, 97% at 2, then down to 1% at 16.
4. **Long problems break 1.7B's first step at 4 bits** (see H2).
5. **0.6B's MMLU score is mostly letter bias.**
   - At bf16, 87% of its MMLU answers are "A" (91% at 8 bits), while only 23% of the correct
     answers are "A". Its MMLU changes, such as -2.4 points at 8 bits (McNemar p < 0.001), track a
     shifting letter preference, not lost knowledge.
   - 1.7B at 3 bits also collapses to "A" (91% of answers), and 4B at 3 bits shifts toward "B"
     (43%).
6. **Net accuracy hides answer flips.** At 4 bits, MMLU accuracy moves by at most 3.2 points net,
   but 12-19% of individual answers change. For 0.6B the net change is -0.1 points with 14.7% of
   answers flipped. Dutta et al. (2024) warn about exactly this.
7. **8 bits is not lossless for 0.6B when it answers directly.** On 1-step direct arithmetic it
   drops from 76.5% to 64.5% (and to 56% at 5 bits), while its step-by-step answers are unaffected.

## Limitations

- **Sample size.** With 200 items per cell, single-depth McNemar tests still miss gaps of about 5
  points when answers change in both directions. 1.7B box swaps at 5 bits lose 4-5.5 points at 2,
  8 and 12 steps, none significant, although the pooled per-step rate does detect a change.
- **Ceiling.** At bf16, 8 and 5 bits, 1.7B makes at most 4 arithmetic errors in 1,200 chains and
  4B none, so neither the hazard trend nor the regression can be fitted there.
- **Floor.** Direct answers fail at depth at every precision, which limits H3.
- **Few survivors.** On box swaps at 3 bits, few chains are still correct after step 4 (29 of the
  200 16-step chains for 4B), so the hazard at later steps rests on a small, selected group.
- **One worked example.** Every prompt uses the same 3-step example, and at 4 bits two models copy
  its length. Its length and content may shape other errors too.
- **Batch noise.**
  - Greedy decoding in batches sized to the free memory is not perfectly reproducible. Between a
    pilot and the main run, the same bf16 prompts gave a different answer in 1 of 240 direct
    answers, and the batch size was the only difference.
  - Batch sizes also differ between precisions, so gaps of a point or two between neighbouring
    precisions are within this noise.
- **Scope.** The results cover one quantization method (round-to-nearest, group size 64), one
  model family, and synthetic tasks whose step lines restate the instruction. Whether they carry
  over to natural-language problems (GSM-Symbolic) and to llama.cpp's Q4_K_M is not tested yet.
- **MMLU** is a weak reference for 0.6B because of its letter bias.
- **Throughput** includes prompt processing and adaptive batching, so it is not a latency
  measurement.

## Next steps (M3, due Dec 14)

1. **Natural language.** Run GSM-Symbolic (base, P1, P2) to see whether the trend carries over.
2. **Ollama's 4-bit format.** Check llama.cpp's Q4_K_M on one model.
3. **Separate the position effects.** Fit a hazard model with step index, steps remaining and chain
   length as separate terms, to test the mid-chain peak and the step-1 effect of long prompts. Add
   "repeats the previous step" and "stops at the example's length" to the error taxonomy.
4. **Check the example's influence.** Rerun one cheap cell (1.7B at 4 bits, 4-step arithmetic) with
   a 2- or 5-step worked example, to see whether the stops follow the example's length.
5. **Stretch goals.** Run Qwen3-8B on a Mac with 32 GB or more (`scripts/run_8b.sh` is ready), and
   Llama-3.2-3B if time allows.
6. **Report.** Write it in the NeurIPS template (7-12 pages, at least 7 references).

## Where the numbers come from

- **`results/summary.md`**, generated by `analyze.py`. It has every table above in full: per-step
  error rates with CIs, accuracy for each format, hazard trends, error types, MMLU and throughput.
- **`results/tables/*.csv`**: `accuracy`, `per_step_error`, `paired_tests` (McNemar, with Holm
  correction), `clogit`, `hazard`, `hazard_binned`, `hazard_trend`, `step1_error_by_depth`,
  `error_types`, `error_details`, `mmlu`, `perf` and `graded_items.csv.gz` (one row per graded
  answer).
- **`results/tables/extra_*.csv`**, from `scripts/extra_checks.py`:
  - the hazard within fixed chain lengths, with the number of chains still correct at each step;
  - first errors by step and error type;
  - the constant-rate check;
  - the kinds of wrong-instruction errors, by chain length and step;
  - extra steps;
  - stops at the worked example's length;
  - template echoes;
  - MMLU answer-letter shares.
- **`results/figures/`**: `fig1`-`fig5`, as PNG and PDF.
- **`results/pass1/`**: the same tables, figures and summary for pass 1 alone (100 items per cell,
  no depth 12).

To rebuild the tables and figures from the raw outputs, run the commands below. They write to
`results/tables/` and `results/figures/`. The pass-1 snapshot is left as it is, and
`scripts/extra_checks.py --tables results/pass1/tables` reproduces the extra checks for it.

```bash
.venv/bin/python scripts/analyze.py
.venv/bin/python scripts/extra_checks.py
```
