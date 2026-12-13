# M2 video script (target about 3:20, hard limit 4:00)

417 words. Your first take of the longer script (531 words) ran 4:15, which is about 125 words a
minute, so this version should take about 3:21 at the same pace, leaving room for pauses. The
same text is in each slide's speaker notes in the deck. Read it in your own voice; the brief bans
AI-generated voices. Times are cumulative, at your pace.

Deck: https://claude.ai/artifact/E5o8rTzbb54sVM7UvTGzVm (Present mode, or download as PPTX/PDF from
the deck's menu). Offline backup of the same slides: `Slides_Sumer_Shinde_backup.pdf`.

---

### 1. Title (0:00 to 0:12)

_Slide: title, your name, Team 36, headshot._

> Hi, I’m Sumer Shinde from Team 36. My project, Small Errors, Long Chains, asks whether
> quantization error builds up as a model reasons through more steps.

### 2. Why it matters, and the question (0:12 to 0:45)

_Slide: three points, the error-rate curves, the question banner._

> Local tools run open models at 4 bits by default, and benchmarks make that look almost free. But
> a benchmark question is usually one step, and agents take many steps in a row. Small errors add
> up: at 3 percent per step, only 61 percent of 16-step chains come out right. So does
> quantization hurt more on longer chains, and is the extra error the same at every step?

### 3. Method (0:45 to 1:12)

_Slide: the two task families, the factor table, 72,000 / 23 h / 15,000._

> To isolate depth, I built two tasks where every step is equally hard: arithmetic chains and box
> swaps. I varied depth from 1 to 16 steps and precision from bf16 to 3 bits, on three Qwen3
> sizes, with the same 200 items per cell. A rule-based grader finds the first wrong step. That’s
> 72,000 graded answers.

### 4. Result 1: longer chains lose more (1:12 to 1:35)

_Slide: accuracy change vs depth for Qwen3-4B. Point at the 3-bit line, then the 4-bit end labels._

> First, longer chains lose more. For Qwen3-4B, 8 and 5 bits stay on the bf16 line. 4 bits loses
> at most 3 points on short chains but 4 to 9.5 at 16 steps. 3 bits goes from no loss at one step
> to 39 points at sixteen.

### 5. Result 2: MMLU barely moves (1:35 to 1:54)

_Slide: the full heatmap. Point at the MMLU column, then the 16-step columns._

> Here’s every model and depth, with MMLU on the right. At 4 bits, MMLU drops only 3.2 points for
> 4B, while 16-step chains lose up to 27.5 for 1.7B. A one-step benchmark misses this. Smaller
> models get hit hardest.

### 6. Result 3: the error rate isn’t constant (1:54 to 2:15)

_Slide: first-error hazard curves. Point at the flat line, then the 3-bit peak._

> Second, the extra error isn’t constant. This is the chance a chain first goes wrong at step k. A
> constant rate would be flat, like the thin line. At 3 bits, errors get more likely over the
> first few steps, then level off.

### 7. Result 4: the model loses its place (2:15 to 2:32)

_Slide: the bf16 vs 3-bit transcript and the error-type bars. Point at step 4._

> And they’re mostly not math mistakes. Every line here is computed correctly, but from step 4 the
> 3-bit model is one instruction behind. Only 10 of 194 failed arithmetic chains start with a
> calculation error.

### 8. Changes from the proposal (2:32 to 2:48)

_Slide: four cards._

> A few changes from the proposal: I added 5 bits, added a worked example to every prompt, and
> used per-step error rates instead of a regression. Qwen3-8B is ready but needs a bigger GPU.

### 9. Plan for the final week (2:48 to 3:10)

_Slide: the schedule table and the risks._

> For the last week: separate a step’s position from the steps left, try shorter and longer worked
> examples, run GSM-Symbolic for word problems, and test llama.cpp’s Q4_K_M, the format Ollama
> uses. Then I’ll write the report. Compute is the main risk, so runs go overnight.

### 10. Takeaway (3:10 to 3:21)

_Slide: the takeaway and the bit-width table._

> So 4-bit is close to lossless on short tasks, but not long ones. Test at the chain length you
> need. Thanks for watching.

---

## Recording checklist

- [x] Headshot on slide 1.
- [ ] One take is fine. Your first recording of the longer script ran 4:15; this version should land near 3:20. If it still goes over 3:50, cut the last sentence of slides 2 and 9 first.
- [ ] Camera on is recommended (optional per the brief). A small webcam bubble in a corner is
      enough.
- [ ] Your own voice only (no AI voice).
- [ ] Upload to OneDrive, Google Drive or unlisted YouTube, then open the link in a private
      window to check that classmates can watch it without asking for access.

**Ways to record on this Mac (no PowerPoint or Keynote installed):**

1. **Zoom or Teams (simplest with face cam):** start a meeting with just yourself, share the
   browser window with the deck in Present mode, turn the camera on, record to the computer.
2. **QuickTime:** File > New Movie Recording, then View > Float on Top for a camera window; then
   File > New Screen Recording with your microphone selected.
3. **PowerPoint for the web or Google Slides:** download the deck as PPTX from its menu and
   present from there with the speaker notes visible, recording with option 1 or 2. Fonts may
   change slightly after the import; check slide 1 and the tables.
