# M2 submission kit (due Sunday Dec 6, 8 pm ET)

Everything for M2 except the recording itself. Files are in this folder (`M2/`).

## What to submit, and where

| Item | File or link | Meets the brief? |
|---|---|---|
| Poster (Canvas upload + gallery preview) | `Poster_Sumer_Shinde.png` | 10000 × 6750 px = 40 × 27 in landscape at 250 PPI; 4.9 MB (< 15 MB); title, "Team 36" and your name at the top |
| Poster, other formats | `Poster_Sumer_Shinde.jpg` (6.9 MB), `Poster_Sumer_Shinde.pdf` (vector) | Use the JPG if a form rejects the PNG |
| Slides for the video | https://claude.ai/artifact/E5o8rTzbb54sVM7UvTGzVm (downloads as PPTX/PDF); backup `Slides_Sumer_Shinde_backup.pdf` | First slide has Team 36, your name and your headshot |
| Video script | `VIDEO_SCRIPT.md` (also in each slide's speaker notes) | About 3:20 at your pace (417 words); covers intro, objectives, progress, challenges and the final-week plan |
| Video | *you record it* | < 4 min, your own voice, link viewable without requesting access |

### Steps

1. [x] Headshot on slide 1 (from `M2/IMG_8512.jpeg`, cropped square, location data removed).
2. [ ] Record the video (`VIDEO_SCRIPT.md` has the script, timings and three ways to record).
3. [ ] Upload it to OneDrive, Google Drive or unlisted YouTube and set sharing so anyone at
       Northeastern (or anyone with the link) can view. Test the link in a private window.
4. [ ] **Canvas** (M2 assignment): upload `Poster_Sumer_Shinde.png`, then add the video URL as a
       submission **comment**, and submit.
5. [ ] **Gallery** (Microsoft Lists form linked from the assignment page; sign in with your
       Northeastern account): one submission per team. Upload the PNG as the poster preview,
       paste the video link, and use the text below for the other fields. Check every link
       before submitting: changes afterwards go through the course staff.
6. [ ] **Q&A week:** ask at least one meaningful question on at least two other teams' cards by
       **Fri Dec 11, 6 pm**, and answer the questions on your card by **Mon Dec 14, 6 pm**
       (`@mention` people when asking).

## Text for the gallery form

**Project title:** Small Errors, Long Chains: Does Quantization Error Compound with Reasoning Depth?

**Team / members:** Team 36. Sumer Shinde.

**Short description (about 100 words):**

> Most local LLMs run with 4-bit weights, and single-step benchmarks say that is nearly free. I
> tested whether quantization error compounds with reasoning depth by changing only the number of
> steps (1 to 16) in synthetic arithmetic and state-tracking tasks, on Qwen3 0.6B, 1.7B and 4B at
> bf16, 8, 5, 4 and 3 bits (72,000 graded generations, paired design). At 4 bits, the 1.7B and 4B
> models lose at most 3.2 points on MMLU but 4 to 27.5 points on 16-step chains. The extra errors are not a constant
> per-step slip: they become more likely over the first steps, and they are tracking errors, not
> arithmetic mistakes.

**One-line version:** 4-bit models look lossless on one-step benchmarks but lose up to 27.5
points on 16-step reasoning chains, mostly by losing their place, not by miscalculating.

**Keywords:** quantization, reasoning depth, error compounding, Qwen3, MLX, evaluation

## Q&A prep: likely questions and short answers

All numbers are from `RESULTS.md` and `results/tables/`.

1. **Why synthetic tasks instead of GSM8K?** To change one thing at a time. In GSM8K, more steps
   also means different topics, longer text and more knowledge. Here every step is equally hard
   (values stay in 1 to 99; five boxes), and every intermediate state is stored, so the grader can
   find the first wrong step without an LLM judge. GSM-Symbolic is next, to check transfer to
   natural language.
2. **How can 4-bit look fine on MMLU but not at depth?** MMLU is one step, scored from the logits
   of the answer letters. Net accuracy also hides churn: at 4 bits MMLU moves at most 3.2 points
   net, but 12 to 19% of individual answers flip. A small per-step error only becomes visible when
   it compounds over many steps.
3. **Is round-to-nearest representative? People use GPTQ, AWQ or Q4_K_M.** It is one method (MLX's
   default, group size 64), chosen so bit-width is the only change. Better methods may shrink the
   per-step error; whether the depth effect survives is the point of the planned llama.cpp Q4_K_M
   check. This is a stated limitation.
4. **What exactly is the per-step error ε?** First errors divided by steps at risk, which is the
   maximum-likelihood estimate if the per-step rate were constant. CIs come from a paired
   bootstrap over items. It uses every step and still works when bf16 makes no errors.
5. **Why does the hazard fall late in the chain? Survivor bias?** On box swaps, largely yes: few
   chains survive (29 of 200 16-step chains are still right at step 5). In arithmetic most chains
   survive (118 of 200 at step 13), the fall is one error type (wrong instruction), and the peak
   moves with chain length, which looks like a serial-position effect. The planned hazard model
   with step index and steps remaining as separate terms tests this.
6. **Why McNemar tests instead of the planned mixed-effects regression?** Every precision answers
   the same items, so the data are paired; exact McNemar per cell (Holm-corrected) and a
   conditional logit stratified by item remove item difficulty exactly. The regression is
   uninformative at the ceiling (bf16 near 100%) and the floor (direct answers near chance), so
   the per-step rate carries H1.
7. **Does a bigger model fix it?** It shrinks it but does not remove it. At 4 bits, 4B loses 4 and
   9.5 points at 16 steps vs 18.5 and 27.5 for 1.7B, all significant. 8B would test the size
   people usually run locally; its GPU notebook is ready.
8. **Why does writing steps out help (H3)?** Each written intermediate value is a fresh, exact
   anchor. At 2 steps, 3-bit 4B loses 45.5 points answering directly and 0 step by step. The
   planned depth test is impossible because direct answers fail beyond 2 to 4 steps even in bf16.
9. **Why did 0.6B collapse at 3 bits?** It stops following the format: 99 to 100% of its chains
   are format failures. Its MMLU score is mostly letter bias (87% of answers are "A" at bf16).
10. **Is greedy decoding in batches reproducible?** Not perfectly: between a pilot and the main
    run, 1 of 240 direct answers changed with batch size as the only difference. Gaps of a point
    or two between neighbouring precisions are within that noise; the headline gaps are far
    larger.
11. **Why non-thinking mode?** Thinking mode generates far longer outputs, which would multiply the
    cost of a 72,000-generation sweep on one laptop; it is out of scope.
12. **What should a practitioner do?** Use 8 bits when memory allows (no depth penalty found), 5
    bits as a near-free middle ground (on 4B it costs 0.5 GB more than 4 bits: 2.77 vs 2.26 GB),
    and test 4 bits at the chain length you actually deploy.

## Rebuilding the poster or figures

```bash
.venv/bin/python scripts/make_m2_figures.py   # M2/figures/*.svg|png from results/tables/
python3 scripts/render_m2.py                  # M2/Poster_Sumer_Shinde.{png,jpg,pdf} from M2/poster/poster.html
```

The poster's text is in `M2/poster/poster.html`; edit it and rerun `render_m2.py` (about 15 s,
needs Google Chrome). The deck's source files are copied in `M2/slides/deck_source/`.
