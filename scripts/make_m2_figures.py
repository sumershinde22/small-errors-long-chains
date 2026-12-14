"""Figures for the M2 poster and slides (large type, one message per figure).

Reads only the final tables in results/tables/ (made by analyze.py and extra_checks.py) and
writes SVG (text kept as text, for the HTML poster and slides) and 300-dpi PNG to M2/figures/.
Figure sizes are the physical sizes they take on the 40 x 27 in poster, so the type sizes below
are poster point sizes (body text there is ~28 pt).

    .venv/bin/python scripts/make_m2_figures.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, PowerNorm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
OUT = ROOT / "M2" / "figures"

# Colour roles. Precision is ordinal (fewer bits = darker red; validated with the dataviz
# skill's validate_palette.js --ordinal); bf16 is the neutral reference. Model size is an
# ordinal blue ramp. Error types are categorical slots 1-3 plus grey for "other".
INK, INK2, GRID, AXIS = "#191919", "#555555", "#e4e4e4", "#b5b5b5"
BITS_COLOR = {16: "#7a7a7a", 8: "#f2a07b", 5: "#e0442f", 4: "#a31621", 3: "#5c0a10"}
BITS_LABEL = {16: "bf16", 8: "8-bit", 5: "5-bit", 4: "4-bit", 3: "3-bit"}
MODEL_COLOR = {"0.6B": "#84b9f3", "1.7B": "#2370cd", "4B": "#0e3d7e"}
TYPE_COLOR = {"instr": "#257de0", "state": "#f47230", "calc": "#00b894", "other": "#9a9a9a"}
FAMILY_LABEL = {"arith": "Arithmetic chains", "boxes": "Box swaps"}
DEPTHS = [1, 2, 4, 8, 12, 16]

plt.rcParams.update({
    "font.family": "Arial",
    "svg.fonttype": "none",
    "font.size": 24,
    "axes.titlesize": 27,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 14,
    "axes.labelsize": 24,
    "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 1.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 1.2,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.labelsize": 22,
    "ytick.labelsize": 22,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "xtick.major.pad": 8,
    "ytick.major.pad": 8,
    "legend.fontsize": 22,
    "legend.frameon": False,
    "lines.linewidth": 4,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
    "text.color": INK,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.svg")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)
    print("wrote", OUT / f"{name}.svg")


def signed(v: float, step: float = 0.5) -> str:
    """'+3.5' / '−9.5' / '0': rounded to the table's resolution, with a true minus sign."""
    v = round(v / step) * step
    if abs(v) < 1e-9:
        return "0"
    return ("+" if v > 0 else "−") + f"{abs(v):.1f}".removesuffix(".0")


def load():
    acc = pd.read_csv(TABLES / "accuracy.csv")
    tests = pd.read_csv(TABLES / "paired_tests.csv")
    mmlu = pd.read_csv(TABLES / "mmlu.csv")
    eps = pd.read_csv(TABLES / "per_step_error.csv")
    hz = pd.read_csv(TABLES / "hazard_binned.csv")
    det = pd.read_csv(TABLES / "error_details.csv")
    return acc, tests, mmlu, eps, hz, det


# ---------------------------------------------------------------------------------------------
# Hero: accuracy change vs bf16, by model x precision (rows) and depth (columns), plus MMLU.
# ---------------------------------------------------------------------------------------------
def fig_heatmap(tests: pd.DataFrame, mmlu: pd.DataFrame) -> None:
    cot = tests[tests.format == "cot"]
    models, bits = ["0.6B", "1.7B", "4B"], [8, 5, 4, 3]
    rows = [(m, b) for m in models for b in bits]

    def grid(family):
        val = np.zeros((len(rows), len(DEPTHS)))
        sig = np.zeros_like(val, dtype=bool)
        for i, (m, b) in enumerate(rows):
            for j, d in enumerate(DEPTHS):
                r = cot[(cot.model == m) & (cot.bits == b) & (cot.family == family) & (cot.depth == d)].iloc[0]
                val[i, j] = 100 * (r.acc_b - r.acc_bf16)
                sig[i, j] = r.p_holm < 0.05
        return val, sig

    mm_val = np.array([[100 * mmlu[(mmlu.model == m) & (mmlu.bits == b)].d_acc.iloc[0]] for m, b in rows])
    mm_sig = np.array([[mmlu[(mmlu.model == m) & (mmlu.bits == b)].p.iloc[0] < 0.05] for m, b in rows])

    cmap = LinearSegmentedColormap.from_list(
        "loss", ["#f7f4f3", "#fbd9cc", "#f2a07b", "#e0442f", "#a31621", "#5c0a10"])
    norm = PowerNorm(gamma=0.45, vmin=0, vmax=100)

    fig = plt.figure(figsize=(17.6, 8.2))
    # Axes in figure fractions: [left, bottom, width, height]
    bottom, height = 0.13, 0.64
    ax_a = fig.add_axes([0.13, bottom, 0.37, height])
    ax_b = fig.add_axes([0.52, bottom, 0.37, height])
    ax_m = fig.add_axes([0.91, bottom, 0.06, height])

    def fmt(v, step):
        v = round(v / step) * step  # 200 items: steps of 0.5 points; MMLU (1,000): 0.1
        if abs(v) < 1e-9:
            return "0"
        txt = f"{abs(v):.1f}".removesuffix(".0")
        return ("+" if v > 0 else "\u2212") + txt

    def draw(ax, val, sig, xlabels, step=0.5):
        loss = np.clip(-val, 0, 100)
        ax.imshow(loss, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        for i in range(val.shape[0]):
            for j in range(val.shape[1]):
                color = "white" if loss[i, j] > 30 else INK
                ax.text(j, i, fmt(val[i, j], step), ha="center", va="center", fontsize=21, color=color,
                        fontweight="bold" if sig[i, j] else "normal")
        # white gutters between cells and between model blocks
        ax.set_xticks(np.arange(-0.5, val.shape[1], 1), minor=True)
        ax.set_yticks(np.arange(-0.5, val.shape[0], 1), minor=True)
        ax.tick_params(which="minor", length=0)
        ax.grid(which="minor", color="white", linewidth=3)
        for y in (3.5, 7.5):
            ax.axhline(y, color="white", linewidth=12)
        ax.set_xticks(range(len(xlabels)))
        ax.set_xticklabels(xlabels)
        ax.xaxis.tick_top()
        ax.set_yticks([])

    va, sa = grid("arith")
    vb, sb = grid("boxes")
    draw(ax_a, va, sa, [str(d) for d in DEPTHS])
    draw(ax_b, vb, sb, [str(d) for d in DEPTHS])
    draw(ax_m, mm_val, mm_sig, ["1"], step=0.1)
    top = bottom + height
    for x, title, sub in [(0.13, "Arithmetic chains", "reasoning steps N \u2192"),
                          (0.52, "Box swaps", "reasoning steps N \u2192"),
                          (0.91, "MMLU", "1 step")]:
        fig.text(x, top + 0.135, title, fontsize=27, fontweight="bold", color=INK, va="bottom")
        fig.text(x, top + 0.085, sub, fontsize=21, color=INK2, va="bottom")

    ax_a.set_yticks(range(len(rows)))
    ax_a.set_yticklabels([f"{BITS_LABEL[b]}" for _, b in rows], fontsize=21)
    for k, m in enumerate(models):
        fig.text(0.006, bottom + height * (1 - (4 * k + 2) / 12), f"Qwen3\n{m}", ha="left", va="center",
                 fontsize=23, fontweight="bold", color=INK, linespacing=1.1)

    # colour scale (drawn in normalised units, with ticks at norm(loss))
    cax = fig.add_axes([0.13, 0.05, 0.27, 0.026])
    cax.imshow(np.linspace(0, 1, 256)[None, :], cmap=cmap, vmin=0, vmax=1, aspect="auto", extent=(0, 1, 0, 1))
    cax.set_yticks([])
    ticks = [0, 5, 20, 50, 100]
    cax.set_xticks([float(norm(t)) for t in ticks])
    cax.set_xticklabels(["0", "\u22125", "\u221220", "\u221250", "\u2212100"], fontsize=19)
    cax.grid(False)
    for s in cax.spines.values():
        s.set_visible(False)
    fig.text(0.445, 0.063, "Change vs bf16 in points (step by step; 200 items per cell, MMLU 1,000).",
             fontsize=18, color=INK2, va="center")
    fig.text(0.445, 0.025, "Bold = significant: exact McNemar, Holm-corrected (MMLU: p < .05).",
             fontsize=18, color=INK2, va="center")
    save(fig, "m2_heatmap_gap")


# ---------------------------------------------------------------------------------------------
# Slides: gap vs depth for 1.7B and 4B (2 x 2 small multiples).
# ---------------------------------------------------------------------------------------------
def fig_gap_lines(tests: pd.DataFrame) -> None:
    cot = tests[tests.format == "cot"]
    fig, axes = plt.subplots(1, 2, figsize=(17.6, 7.4), sharey=True)
    x = np.log2(DEPTHS)
    for ax, fam in zip(axes, ["arith", "boxes"]):
        ax.axhline(0, color=BITS_COLOR[16], linewidth=3)
        ax.text(np.log2(16), 3, "bf16", ha="right", va="bottom", fontsize=21, color=INK2)
        for b in [8, 5, 4, 3]:
            s = cot[(cot.model == "4B") & (cot.family == fam) & (cot.bits == b)].sort_values("depth")
            y = 100 * (s.acc_b - s.acc_bf16).to_numpy()
            ax.plot(x, y, color=BITS_COLOR[b], marker="o", markersize=12, markeredgecolor="white",
                    markeredgewidth=2.5, zorder=3)
            if b in (4, 3):
                ax.annotate(f"{BITS_LABEL[b]}  {signed(y[-1])}", (x[-1], y[-1]), xytext=(14, 0),
                            textcoords="offset points", va="center", fontsize=22, color=INK, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([str(d) for d in DEPTHS])
        ax.set_xlim(-0.25, 4.0 + 1.25)
        ax.set_title(f"{FAMILY_LABEL[fam]}, Qwen3-4B")
        ax.set_xlabel("reasoning steps N")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("accuracy change vs bf16 (points)")
    axes[0].set_ylim(-90, 8)
    handles = [plt.Line2D([], [], color=BITS_COLOR[b], marker="o", markersize=12, linewidth=4)
               for b in [8, 5, 4, 3]]
    fig.legend(handles, [BITS_LABEL[b] for b in [8, 5, 4, 3]], ncol=4, loc="lower center",
               bbox_to_anchor=(0.5, -0.01), handlelength=1.6, columnspacing=2.2)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.9, bottom=0.25, wspace=0.08)
    save(fig, "m2_gap_lines_4b")


# ---------------------------------------------------------------------------------------------
# Single-step benchmarks hide the 4-bit cost.
# ---------------------------------------------------------------------------------------------
def fig_benchmark_hides(tests: pd.DataFrame, mmlu: pd.DataFrame) -> None:
    cot = tests[(tests.format == "cot") & (tests.bits == 4)]
    cats = ["MMLU\n(1 step)", "Arithmetic\nN = 1", "Arithmetic\nN = 16", "Box swaps\nN = 16"]
    models = ["1.7B", "4B"]
    vals = {}
    for m in models:
        g = lambda fam, d: 100 * float((lambda r: r.acc_b - r.acc_bf16)(
            cot[(cot.model == m) & (cot.family == fam) & (cot.depth == d)].iloc[0]))
        vals[m] = [100 * mmlu[(mmlu.model == m) & (mmlu.bits == 4)].d_acc.iloc[0],
                   g("arith", 1), g("arith", 16), g("boxes", 16)]
    fig, ax = plt.subplots(figsize=(9.0, 6.4))
    xs = np.arange(len(cats))
    w = 0.34
    for k, m in enumerate(models):
        v = np.array(vals[m])
        pos = xs + (k - 0.5) * (w + 0.04)
        ax.bar(pos, v, width=w * 0.85, color=MODEL_COLOR[m], label=f"Qwen3-{m}", zorder=3)
        for p, val in zip(pos, v):
            label = signed(val, 0.1)
            ax.text(p, val - 0.8 if val < 0 else 0.6, label, ha="center", va="top" if val < 0 else "bottom",
                    fontsize=20, color=INK)
    ax.axhline(0, color=AXIS, linewidth=1.5)
    ax.set_xticks(xs)
    ax.set_xticklabels(cats, fontsize=20)
    ax.tick_params(axis="x", pad=10)
    ax.xaxis.tick_top()
    ax.spines["bottom"].set_visible(False)
    ax.set_ylim(-33, 2)
    ax.set_ylabel("4-bit accuracy change (points)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left", ncol=1, handlelength=1.0)
    fig.subplots_adjust(left=0.15, right=0.98, top=0.83, bottom=0.04)
    save(fig, "m2_benchmark_hides")


# ---------------------------------------------------------------------------------------------
# Per-step error rate by precision (log scale).
# ---------------------------------------------------------------------------------------------
def fig_eps(eps: pd.DataFrame) -> None:
    order = [16, 8, 5, 4, 3]
    floor = 0.01
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 6.6), sharey=True)
    for ax, fam in zip(axes, ["arith", "boxes"]):
        for m in ["0.6B", "1.7B", "4B"]:
            s = eps[(eps.model == m) & (eps.family == fam)].set_index("bits").loc[order]
            y = 100 * s.eps.to_numpy()
            if m == "0.6B":
                y_plot = np.where(np.arange(5) == 4, np.nan, y)  # 3-bit 0.6B produces no usable output
            else:
                y_plot = y.copy()
            y_plot = np.where(y_plot <= 0, floor, y_plot)
            ax.plot(range(5), y_plot, color=MODEL_COLOR[m], marker="o", markersize=12,
                    markeredgecolor="white", markeredgewidth=2.5, zorder=3, label=f"Qwen3-{m}")
            if m == "0.6B" and fam == "arith":
                ax.annotate(m, (2, y_plot[2]), xytext=(0, 18), textcoords="offset points", va="bottom",
                            ha="center", fontsize=21, color=INK, fontweight="bold")
            else:
                last = 3 if m == "0.6B" else 4
                ax.annotate(m, (last, y_plot[last]), xytext=(12, 0), textcoords="offset points", va="center",
                            fontsize=21, color=INK, fontweight="bold")
        ax.set_yscale("log")
        ax.set_ylim(floor * 0.7, 140)
        ax.set_xticks(range(5))
        ax.set_xticklabels([BITS_LABEL[b] for b in order])
        ax.set_xlim(-0.3, 4.75)
        ax.set_title(FAMILY_LABEL[fam])
        ax.grid(axis="x", visible=False)
    axes[0].set_yticks([floor, 0.1, 1, 10, 100])
    axes[0].set_yticklabels(["0", "0.1", "1", "10", "100"])
    axes[0].set_ylabel("first errors per 100 steps")
    fig.text(0.99, 0.015, "0.6B at 3 bits: no usable output (not plotted)", ha="right", fontsize=17, color=INK2)
    fig.subplots_adjust(left=0.13, right=0.97, top=0.88, bottom=0.14, wspace=0.1)
    save(fig, "m2_per_step_error")


# ---------------------------------------------------------------------------------------------
# First-error hazard by step (4B): not a constant per-step slip.
# ---------------------------------------------------------------------------------------------
def fig_hazard(hz: pd.DataFrame, eps: pd.DataFrame) -> None:
    bins = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 16)]
    labels = ["1", "2", "3–4", "5–8", "9–16"]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 6.0))
    ylims = {"arith": 6, "boxes": 50}
    for ax, fam in zip(axes, ["arith", "boxes"]):
        for b in [16, 4, 3]:
            s = hz[(hz.model == "4B") & (hz.bits == b) & (hz.family == fam)].set_index(["k_lo", "k_hi"])
            y = np.array([100 * s.loc[bb].hazard for bb in bins])
            ax.plot(range(5), y, color=BITS_COLOR[b], marker="o", markersize=12, markeredgecolor="white",
                    markeredgewidth=2.5, zorder=3, label=BITS_LABEL[b])
        e3 = 100 * eps[(eps.model == "4B") & (eps.family == fam) & (eps.bits == 3)].eps.iloc[0]
        ax.axhline(e3, color=BITS_COLOR[3], linewidth=2, zorder=2)
        ax.set_xlim(-0.3, 4.3)
        ax.set_ylim(0, ylims[fam])
        ax.set_xticks(range(5))
        ax.set_xticklabels(labels)
        ax.set_xlabel("step k where the first error falls")
        ax.set_title(FAMILY_LABEL[fam])
        ax.grid(axis="x", visible=False)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    axes[0].set_ylabel("first-error hazard")
    handles = [plt.Line2D([], [], color=BITS_COLOR[b], marker="o", markersize=12, linewidth=4)
               for b in [16, 4, 3]] + [plt.Line2D([], [], color=BITS_COLOR[3], linewidth=2)]
    fig.legend(handles, ["bf16", "4-bit", "3-bit", "3-bit, constant rate"], ncol=4, loc="upper left",
               bbox_to_anchor=(0.0, 1.0), handlelength=1.3, columnspacing=1.0, fontsize=22)
    fig.subplots_adjust(left=0.1, right=0.99, top=0.8, bottom=0.18, wspace=0.28)
    save(fig, "m2_hazard_4b")


# ---------------------------------------------------------------------------------------------
# What the first error is (4B at 3 bits): tracking, not computation.
# ---------------------------------------------------------------------------------------------
def fig_error_types(det: pd.DataFrame) -> None:
    d = det[(det.model == "4B") & (det.bits == 3)]

    def n(fam, etype=None, detail=None):
        s = d[d.family == fam]
        if etype:
            s = s[s.error_type == etype]
        if detail:
            s = s[s.error_detail.isin(detail if isinstance(detail, list) else [detail])]
        return int(s.n.sum())

    # Grouping as in the report (H2 section). Arithmetic: chains with a wrong step.
    arith = {"instr": n("arith", "instruction"), "state": n("arith", "carry"),
             "calc": n("arith", "execution"), "other": n("arith", "format")}
    boxes = {"instr": n("boxes", "instruction"),
             "state": n("boxes", "carry") + n("boxes", "execution", "item_duplicated_or_lost"),
             "calc": 0,
             "other": n("boxes", "final") + n("boxes", "execution", ["no_change", "wrong_pair_applied"])
             + n("boxes", "format")}
    names = {"instr": "Followed the wrong instruction", "state": "Lost track of the state",
             "calc": "Miscalculated", "other": "Other"}
    fig, ax = plt.subplots(figsize=(11.6, 5.0))
    ax.axis("off")
    rows = [("Arithmetic", arith), ("Box swaps", boxes)]
    bar_h = 0.42
    for i, (label, cnt) in enumerate(rows):
        total = sum(cnt.values())
        y = 1 - i
        left = 0.0
        ax.text(0, y + 0.36, f"{label}  ({total} failed chains)", fontsize=23, fontweight="bold", va="bottom")
        for key in ["instr", "state", "calc", "other"]:
            share = cnt[key] / total
            if share == 0:
                continue
            gap = 0.004
            ax.barh(y, share - gap, left=left, height=bar_h, color=TYPE_COLOR[key], align="center")
            if share > 0.06:
                ax.text(left + 0.012, y, f"{100 * share:.0f}%", va="center", ha="left", fontsize=22,
                        color="white", fontweight="bold")
            left += share
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.75, 1.75)
    handles = [plt.Rectangle((0, 0), 1, 1, color=TYPE_COLOR[k]) for k in ["instr", "state", "calc", "other"]]
    ax.legend(handles, [names[k] for k in ["instr", "state", "calc", "other"]], ncol=2, loc="lower left",
              bbox_to_anchor=(0, -0.08), handlelength=1.0, columnspacing=1.6, fontsize=21)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    save(fig, "m2_error_types_4b3")
    print("  arith", arith, "boxes", boxes)


# ---------------------------------------------------------------------------------------------
# Concept: (1 - eps)^N.
# ---------------------------------------------------------------------------------------------
def fig_concept() -> None:
    n = np.arange(1, 17)
    fig, ax = plt.subplots(figsize=(9.0, 4.4))
    for e, c in [(0.01, "#f2a07b"), (0.03, "#e0442f"), (0.10, "#5c0a10")]:
        y = 100 * (1 - e) ** n
        ax.plot(n, y, color=c, zorder=3)
        ax.annotate(f"ε = {100 * e:.0f}%  →  {y[-1]:.0f}%", (16, y[-1]), xytext=(12, 0),
                    textcoords="offset points", va="center", fontsize=21, color=INK, annotation_clip=False)
    ax.set_xlim(1, 16)
    ax.set_ylim(0, 104)
    ax.set_xticks([1, 4, 8, 12, 16])
    ax.set_xlabel("reasoning steps N")
    ax.set_ylabel("chains fully correct")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.grid(axis="x", visible=False)
    fig.subplots_adjust(left=0.17, right=0.70, top=0.96, bottom=0.2)
    save(fig, "m2_concept_compounding")


def main() -> None:
    acc, tests, mmlu, eps, hz, det = load()
    fig_heatmap(tests, mmlu)
    fig_gap_lines(tests)
    fig_benchmark_hides(tests, mmlu)
    fig_eps(eps)
    fig_hazard(hz, eps)
    fig_error_types(det)
    fig_concept()


if __name__ == "__main__":
    main()
