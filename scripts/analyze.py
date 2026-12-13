"""Analyze sweep results: tables (CSV), figures (PNG + PDF) and a summary (Markdown).

Usage: python scripts/analyze.py [--raw results/raw] [--out results]

Everything is recomputed from the raw generations, so grading changes never need a re-run.

Main quantities
* accuracy: final-answer accuracy per cell, with Wilson 95% CIs.
* per-step error rate eps (step-by-step answers): events / steps-at-risk, the maximum-
  likelihood estimate under a constant per-step hazard, i.e. P(chain correct | N) = (1-eps)^N.
  Each precision is compared with bf16 on the items both have; CIs come from a paired
  bootstrap over items (resampled within depth).
* hazard h_k: P(first error at step k | steps 1..k-1 correct). H2 predicts h_k is flat in k.
* H1 tests: exact McNemar per depth (bf16 vs b-bit, Holm-corrected within each
  model/task/format/precision) and a conditional logistic regression per (model, task,
  format), stratified by item:  logit P(correct) = alpha_item + beta_b + gamma_b * log2(N).
  gamma_b < 0 means the b-bit penalty grows with depth.
* MMLU: single-step reference accuracy per precision, and answer flips vs bf16.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qdepth.grading import grade  # noqa: E402
from qdepth.prompts import DEMOS  # noqa: E402
from qdepth.tasks import make_item  # noqa: E402

MODEL_ORDER = ["0.6B", "1.7B", "4B"]
BITS_ORDER = [16, 8, 6, 5, 4, 3]
FAMILY_NAME = {"arith": "Arithmetic chains", "boxes": "Box swaps"}
FORMAT_NAME = {"cot": "step-by-step", "direct": "direct answer"}
ERROR_ORDER = ["instruction", "carry", "execution", "format", "final"]


def bits_label(b) -> str:
    b = int(b)
    return "bf16" if b == 16 else f"{b}-bit"


# --------------------------------------------------------------------------- loading
def load_results(raw: Path) -> pd.DataFrame:
    cache = {}
    rows = []
    for path in sorted(raw.glob("*bit.jsonl")):
        if path.name.startswith("mmlu"):
            continue
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                key = r["item_id"]
                if key not in cache:
                    fam, d, i = key.split("-")
                    cache[key] = make_item(fam, int(d), int(i))
                item = cache[key]
                g = grade(item, r["text"], r["format"], r["truncated"])
                demo_answer = DEMOS[r["family"]]["answer"]
                rows.append({
                    "model": r["model"], "bits": r["bits"], "family": r["family"], "format": r["format"],
                    "depth": r["depth"], "item_id": key, "gen_tokens": r["gen_tokens"],
                    "truncated": r["truncated"],
                    "copied_demo": g["pred"] == demo_answer and item["answer"] != demo_answer, **g,
                })
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit(f"no results in {raw}")
    return df


def load_mmlu(raw: Path) -> pd.DataFrame:
    frames = [pd.read_json(p, lines=True) for p in sorted(raw.glob("mmlu_*bit.jsonl"))]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def wilson(k, n, z=1.96):
    k, n = np.asarray(k, float), np.asarray(n, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = k / n
        den = 1 + z**2 / n
        centre = (p + z**2 / (2 * n)) / den
        half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return centre - half, centre + half


def _strat_boot_idx(depth: np.ndarray, rng, n_boot: int) -> np.ndarray:
    strata = [np.flatnonzero(depth == d) for d in np.unique(depth)]
    return np.concatenate([rng.choice(s, size=(n_boot, len(s)), replace=True) for s in strata], axis=1)


# --------------------------------------------------------------------------- tables
def accuracy_table(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["model", "bits", "family", "format", "depth"])
    t = g.agg(n=("correct", "size"), correct=("correct", "sum"), answered=("answered", "mean"),
              truncated=("truncated", "mean"), copied_demo=("copied_demo", "mean"),
              mean_tokens=("gen_tokens", "mean")).reset_index()
    t["acc"] = t["correct"] / t["n"]
    t["ci_lo"], t["ci_hi"] = wilson(t["correct"], t["n"])
    if "chain_ok" in df:
        cot = df[df["format"] == "cot"].groupby(["model", "bits", "family", "format", "depth"])["chain_ok"].mean()
        t = t.merge(cot.rename("chain_ok").reset_index(), how="left")
    return t


def _events_exposure(sub: pd.DataFrame):
    fe = sub["first_error"]
    event = fe.notna().astype(int).to_numpy()
    exposure = np.where(fe.notna(), fe.fillna(0), sub["depth"]).astype(float)
    return event, exposure


def per_step_error(df: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Constant-hazard per-step error rate; each precision paired with bf16 on shared items."""
    rng = np.random.default_rng(seed)
    out = []
    cot = df[df["format"] == "cot"]
    for (model, fam), sub in cot.groupby(["model", "family"]):
        by_bits = {b: s.set_index("item_id").sort_index() for b, s in sub.groupby("bits")}
        for b in sorted(by_bits, reverse=True):
            s = by_bits[b]
            if b == 16 or 16 not in by_bits:
                e, x = _events_exposure(s)
                idx = _strat_boot_idx(s["depth"].to_numpy(), rng, n_boot)
                boot = e[idx].sum(1) / x[idx].sum(1)
                row = {"n_items": len(s), "events": int(e.sum()), "steps_at_risk": int(x.sum()), "eps": e.sum() / x.sum()}
                row.update(eps_lo=np.quantile(boot, 0.025), eps_hi=np.quantile(boot, 0.975))
            else:
                ref = by_bits[16]
                common = s.index.intersection(ref.index)
                sb, s0 = s.loc[common], ref.loc[common]
                e, x = _events_exposure(sb)
                e0, x0 = _events_exposure(s0)
                idx = _strat_boot_idx(sb["depth"].to_numpy(), rng, n_boot)
                boot, boot0 = e[idx].sum(1) / x[idx].sum(1), e0[idx].sum(1) / x0[idx].sum(1)
                eps, eps0 = e.sum() / x.sum(), e0.sum() / x0.sum()
                row = {"n_items": len(common), "events": int(e.sum()), "steps_at_risk": int(x.sum()), "eps": eps,
                       "eps_lo": np.quantile(boot, 0.025), "eps_hi": np.quantile(boot, 0.975),
                       "eps_bf16_same_items": eps0, "d_eps": eps - eps0,
                       "d_lo": np.quantile(boot - boot0, 0.025), "d_hi": np.quantile(boot - boot0, 0.975)}
            out.append({"model": model, "family": fam, "bits": b, **row})
    return pd.DataFrame(out)


def hazard_table(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    cot = df[df["format"] == "cot"]
    for (model, bits, fam), sub in cot.groupby(["model", "bits", "family"]):
        fe = sub["first_error"].to_numpy(dtype=float)
        depth = sub["depth"].to_numpy()
        for k in range(1, int(depth.max()) + 1):
            at_risk = int(((depth >= k) & (np.isnan(fe) | (fe >= k))).sum())
            events = int((fe == k).sum())
            if at_risk:
                out.append({"model": model, "bits": bits, "family": fam, "k": k, "at_risk": at_risk, "events": events})
    t = pd.DataFrame(out)
    t["hazard"] = t["events"] / t["at_risk"]
    t["ci_lo"], t["ci_hi"] = wilson(t["events"], t["at_risk"])
    return t


def hazard_trend(df: pd.DataFrame, min_events: int = 15) -> pd.DataFrame:
    """Discrete-time logistic model of the first-error hazard: logit h_k = a + b*log2(k).
    b > 0: errors get more likely deeper into the chain (drift); b ~ 0: constant per-step error."""
    import statsmodels.api as sm

    out = []
    cot = df[df["format"] == "cot"]
    for (model, bits, fam), sub in cot.groupby(["model", "bits", "family"]):
        ks, ys = [], []
        for fe, n in zip(sub["first_error"], sub["depth"]):
            last = int(fe) if pd.notna(fe) else int(n)
            ks.extend(range(1, last + 1))
            ys.extend([0] * (last - 1) + [1 if pd.notna(fe) else 0])
        ks, ys = np.array(ks, float), np.array(ys, float)
        row = {"model": model, "bits": bits, "family": fam, "events": int(ys.sum()), "person_steps": len(ys)}
        if ys.sum() >= min_events and ys.sum() < len(ys) - min_events:
            X = sm.add_constant(np.log2(ks))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = sm.Logit(ys, X).fit(disp=False)
            lo, hi = res.conf_int()[1]
            row.update(slope_log2k=res.params[1], slope_lo=lo, slope_hi=hi, p=res.pvalues[1])
        out.append(row)
    return pd.DataFrame(out)


def first_step_by_depth(df: pd.DataFrame) -> pd.DataFrame:
    """Error rate at step 1 for each depth: checks that a longer instruction list does not make step 1 harder."""
    cot = df[df["format"] == "cot"].copy()
    cot["err1"] = cot["first_error"] == 1
    t = cot.groupby(["model", "bits", "family", "depth"])["err1"].agg(["mean", "size"]).reset_index()
    return t.rename(columns={"mean": "step1_error", "size": "n"})


def error_types(df: pd.DataFrame) -> pd.DataFrame:
    cot = df[df["format"] == "cot"]
    t = cot.groupby(["model", "bits", "family"])["error_type"].value_counts().unstack(fill_value=0)
    for c in ERROR_ORDER:
        if c not in t:
            t[c] = 0
    t = t[ERROR_ORDER]
    t["chains"] = cot.groupby(["model", "bits", "family"]).size()
    return t.reset_index()


def error_details(df: pd.DataFrame) -> pd.DataFrame:
    cot = df[(df["format"] == "cot") & df["error_detail"].notna()]
    return cot.groupby(["model", "bits", "family", "error_type", "error_detail"]).size().rename("n").reset_index()


def paired_tests(df: pd.DataFrame) -> pd.DataFrame:
    from scipy.stats import binomtest
    from statsmodels.stats.multitest import multipletests

    out = []
    for (model, fam, fmt, depth), sub in df.groupby(["model", "family", "format", "depth"]):
        piv = sub.pivot_table(index="item_id", columns="bits", values="correct", aggfunc="first")
        if 16 not in piv:
            continue
        for b in [c for c in piv.columns if c != 16]:
            pair = piv[[16, b]].dropna().astype(bool)
            lost = int((pair[16] & ~pair[b]).sum())
            gained = int((~pair[16] & pair[b]).sum())
            p = binomtest(lost, lost + gained, 0.5).pvalue if lost + gained else 1.0
            out.append({"model": model, "family": fam, "format": fmt, "depth": depth, "bits": b, "n": len(pair),
                        "acc_bf16": pair[16].mean(), "acc_b": pair[b].mean(), "lost": lost, "gained": gained,
                        "flip_rate": (lost + gained) / len(pair), "p": p})
    t = pd.DataFrame(out)
    if not t.empty:
        t["p_holm"] = np.nan
        for _, idx in t.groupby(["model", "family", "format", "bits"]).groups.items():
            t.loc[idx, "p_holm"] = multipletests(t.loc[idx, "p"], method="holm")[1]
    return t


def clogit_table(df: pd.DataFrame, min_discordant: int = 10) -> pd.DataFrame:
    """Conditional logit per (model, task, format). Precisions with fewer than ``min_discordant``
    items that differ from bf16 carry no information about the interaction and are left out
    (listed with term='excluded')."""
    from statsmodels.discrete.conditional_models import ConditionalLogit

    out = []
    for (model, fam, fmt), sub in df.groupby(["model", "family", "format"]):
        if 16 not in sub["bits"].unique():
            continue
        piv = sub.pivot_table(index="item_id", columns="bits", values="correct", aggfunc="first")
        bits = []
        for b in sorted(sub["bits"].unique(), reverse=True):
            if b == 16:
                continue
            pair = piv[[16, b]].dropna()
            disc = int((pair[16].astype(bool) != pair[b].astype(bool)).sum())
            if disc >= min_discordant:
                bits.append(b)
            else:
                out.append({"model": model, "family": fam, "format": fmt, "bits": b, "term": "excluded",
                            "coef": np.nan, "lo": np.nan, "hi": np.nan, "p": np.nan, "discordant": disc})
        if not bits:
            continue
        sub = sub[sub["bits"].isin([16] + bits)]
        X = pd.DataFrame(index=sub.index)
        for b in bits:
            ind = (sub["bits"] == b).astype(float)
            X[f"b{b}"] = ind
            X[f"b{b}:log2N"] = ind * np.log2(sub["depth"])
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = ConditionalLogit(sub["correct"].astype(float), X, groups=sub["item_id"]).fit(disp=False)
            ci = res.conf_int()
            for b in bits:
                for term, name in ((f"b{b}", "main"), (f"b{b}:log2N", "x_log2N")):
                    out.append({"model": model, "family": fam, "format": fmt, "bits": b, "term": name,
                                "coef": res.params[term], "lo": ci.loc[term, 0], "hi": ci.loc[term, 1],
                                "p": res.pvalues[term]})
        except Exception as e:  # e.g. complete separation
            out.append({"model": model, "family": fam, "format": fmt, "bits": np.nan, "term": f"failed: {e}"})
    return pd.DataFrame(out)


def mmlu_table(m: pd.DataFrame) -> pd.DataFrame:
    from scipy.stats import binomtest

    if m.empty:
        return pd.DataFrame()
    out = []
    for (model, bits), s in m.groupby(["model", "bits"]):
        row = {"model": model, "bits": bits, "n": len(s), "acc": s["correct"].mean()}
        row["ci_lo"], row["ci_hi"] = (float(v) for v in wilson(s["correct"].sum(), len(s)))
        ref = m[(m.model == model) & (m.bits == 16)].set_index("test_index")["correct"]
        if bits != 16 and not ref.empty:
            cur = s.set_index("test_index")["correct"]
            common = cur.index.intersection(ref.index)
            lost = int((ref[common] & ~cur[common]).sum())
            gained = int((~ref[common] & cur[common]).sum())
            row.update(d_acc=cur[common].mean() - ref[common].mean(), lost=lost, gained=gained,
                       flip_rate=(lost + gained) / len(common),
                       p=binomtest(lost, lost + gained, 0.5).pvalue if lost + gained else 1.0)
        out.append(row)
    return pd.DataFrame(out)


def perf_table(raw: Path) -> pd.DataFrame:
    path = raw / "perf.jsonl"
    if not path.exists():
        return pd.DataFrame()
    p = pd.read_json(path, lines=True)
    g = p.groupby(["model", "bits"])
    return g.agg(generations=("n", "sum"), gen_tokens=("gen_tokens", "sum"), seconds=("seconds", "sum"),
                 weights_gb=("weights_gb", "first"), peak_mem_gb=("peak_mem_gb", "max")).assign(
        tok_per_s=lambda t: t.gen_tokens / t.seconds).reset_index()


def headline_gaps(acc: pd.DataFrame, mm: pd.DataFrame) -> pd.DataFrame:
    """Accuracy drop vs bf16 (percentage points): MMLU, 1-step and 16-step arithmetic chains."""
    out = []
    a = acc[(acc.family == "arith") & (acc.format == "cot")]
    for model in a.model.unique():
        for b in sorted(a[a.model == model].bits.unique(), reverse=True):
            if b == 16:
                continue
            row = {"model": model, "bits": b}
            for d in (1, 16):
                cur = a[(a.model == model) & (a.bits == b) & (a.depth == d)]["acc"]
                ref = a[(a.model == model) & (a.bits == 16) & (a.depth == d)]["acc"]
                if len(cur) and len(ref):
                    row[f"arith_N{d}"] = 100 * (cur.iloc[0] - ref.iloc[0])
            if not mm.empty:
                cur = mm[(mm.model == model) & (mm.bits == b)]
                if len(cur) and "d_acc" in cur:
                    row["mmlu"] = 100 * cur["d_acc"].iloc[0]
            out.append(row)
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- figures
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
# Ordinal blue ramp (validated with validate_palette.js --ordinal): darkest = bf16.
RAMPS = {
    4: ["#0d366b", "#1c5cab", "#3987e5", "#86b6ef"],
    5: ["#0d366b", "#1c5cab", "#2a78d6", "#5598e7", "#86b6ef"],
}
MARKERS = ["o", "s", "D", "^", "v", "P"]  # secondary encoding for precision
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]  # default palette slots 1-5


def setup_style():
    import logging

    import matplotlib

    matplotlib.use("Agg")
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2, "text.color": INK,
        "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8.5, "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlecolor": INK,
        "legend.frameon": False, "legend.fontsize": 8.5, "lines.linewidth": 1.6,
        "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round", "pdf.fonttype": 42,
    })
    return plt


def bits_style(bits_present):
    bits = [b for b in BITS_ORDER if b in set(int(x) for x in bits_present)]
    ramp = RAMPS[5] if len(bits) == 5 else RAMPS[4] if len(bits) == 4 else RAMPS[5][: len(bits)]
    return {b: (ramp[i], MARKERS[i]) for i, b in enumerate(bits)}


def _save(fig, out: Path, name: str):
    fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")


def fig_accuracy(acc: pd.DataFrame, out: Path, plt):
    rows = [(f, m) for f in ("arith", "boxes") for m in ("cot", "direct") if ((acc.family == f) & (acc.format == m)).any()]
    models = [m for m in MODEL_ORDER if m in acc.model.unique()]
    style = bits_style(acc.bits.unique())
    fig, axes = plt.subplots(len(rows), len(models), figsize=(2.35 * len(models) + 0.6, 1.9 * len(rows) + 0.6),
                             sharex=True, sharey=True, squeeze=False)
    for i, (fam, fmt) in enumerate(rows):
        for j, model in enumerate(models):
            ax = axes[i][j]
            sub = acc[(acc.family == fam) & (acc.format == fmt) & (acc.model == model)]
            # No CI bands: 4-5 overlapping washes turn into one blur. CIs are in accuracy.csv and Fig. 2.
            for b, (color, marker) in style.items():
                s = sub[sub.bits == b].sort_values("depth")
                if s.empty:
                    continue
                ax.plot(s.depth, 100 * s.acc, color=color, marker=marker, ms=4.5, mec=SURFACE, mew=1.0,
                        label=bits_label(b))
            if fam == "boxes":
                ax.axhline(20, color=MUTED, lw=0.8, zorder=1)
                ax.text(0.6, 21.5, "chance", color=MUTED, fontsize=7, ha="left", va="bottom")
            ax.set_ylim(-3, 103)
            ax.set_xticks([1, 4, 8, 12, 16])
            if i == 0:
                ax.set_title(f"Qwen3-{model}")
            if j == 0:
                ax.set_ylabel(f"{FAMILY_NAME[fam]}\n{FORMAT_NAME[fmt]}\naccuracy (%)")
            if i == len(rows) - 1:
                ax.set_xlabel("reasoning depth N (steps)")
    handles, labels = legend_for(style)
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _save(fig, out, "fig1_accuracy_vs_depth")
    plt.close(fig)


def fig_eps(eps: pd.DataFrame, out: Path, plt):
    models = [m for m in MODEL_ORDER if m in eps.model.unique()]
    bits = [b for b in BITS_ORDER if b in set(eps.bits.astype(int))]
    fig, axes = plt.subplots(1, len(models), figsize=(2.5 * len(models) + 0.4, 2.6), sharey=True, squeeze=False)
    floor = 1e-4
    for j, model in enumerate(models):
        ax = axes[0][j]
        for c, fam in enumerate(("arith", "boxes")):
            s = eps[(eps.model == model) & (eps.family == fam)].set_index("bits").reindex(bits).dropna(subset=["eps"])
            if s.empty:
                continue
            x = [bits.index(b) + (c - 0.5) * 0.14 for b in s.index]
            y = s.eps.clip(lower=floor)
            yerr = [y - s.eps_lo.clip(lower=floor), s.eps_hi.clip(lower=floor) - y]
            ax.errorbar(x, y, yerr=yerr, color=CATEGORICAL[c], marker="o", ms=4.5, mec=SURFACE, mew=1.0,
                        capsize=0, elinewidth=1.0, label=FAMILY_NAME[fam])
        ax.set_yscale("log")
        ax.set_ylim(floor * 0.7, 1.2)
        ax.set_xticks(range(len(bits)), [bits_label(b) for b in bits])
        ax.set_title(f"Qwen3-{model}")
        ax.set_xlabel("weight precision")
        if j == 0:
            ax.set_ylabel("per-step error rate ε\n(step-by-step, log scale)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.04))
    fig.text(0.99, -0.02, f"Points at the bottom edge: no step errors observed (plotted at {floor:g}). Bars: 95% paired-bootstrap CIs.",
             ha="right", va="top", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, out, "fig2_per_step_error")
    plt.close(fig)


HAZARD_BINS = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 16)]


def binned_hazard(haz: pd.DataFrame) -> pd.DataFrame:
    """Pool steps into log2-spaced bins: hazard = events / steps-at-risk within the bin."""
    rows = []
    for (model, bits, fam), s in haz.groupby(["model", "bits", "family"]):
        for lo, hi in HAZARD_BINS:
            b = s[(s.k >= lo) & (s.k <= hi)]
            if b.empty:
                continue
            rows.append({"model": model, "bits": bits, "family": fam, "k_lo": lo, "k_hi": hi,
                         "k_mid": float(np.sqrt(lo * hi)), "events": int(b.events.sum()),
                         "at_risk": int(b.at_risk.sum())})
    t = pd.DataFrame(rows)
    t["hazard"] = t.events / t.at_risk
    t["ci_lo"], t["ci_hi"] = wilson(t.events, t.at_risk)
    return t


def legend_for(style) -> tuple:
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], color=c, marker=m, ms=4.5, mec=SURFACE, mew=1.0, lw=1.6) for c, m in style.values()]
    return handles, [bits_label(b) for b in style]


def fig_hazard(haz: pd.DataFrame, out: Path, plt, min_at_risk: int = 30):
    models = [m for m in MODEL_ORDER if m in haz.model.unique()]
    style = bits_style(haz.bits.unique())
    fams = [f for f in ("arith", "boxes") if f in haz.family.unique()]
    hb = binned_hazard(haz)
    fig, axes = plt.subplots(len(fams), len(models), figsize=(2.35 * len(models) + 0.6, 2.0 * len(fams) + 0.6),
                             sharex=True, squeeze=False)
    for i, fam in enumerate(fams):
        for j, model in enumerate(models):
            ax = axes[i][j]
            sub = hb[(hb.family == fam) & (hb.model == model) & (hb.at_risk >= min_at_risk)]
            for b, (color, marker) in style.items():
                s = sub[sub.bits == b].sort_values("k_mid")
                if s.empty:
                    continue
                ax.plot(s.k_mid, 100 * s.hazard, color=color, marker=marker, ms=4, mec=SURFACE, mew=0.9)
            ax.set_xscale("log", base=2)
            ax.set_xticks([1, 2, 4, 8, 16], ["1", "2", "3-4", "5-8", "9-16"])
            ax.minorticks_off()
            ax.set_ylim(bottom=0)
            if i == 0:
                ax.set_title(f"Qwen3-{model}")
            if j == 0:
                ax.set_ylabel(f"{FAMILY_NAME[fam]}\nfirst-error hazard (%)")
            if i == len(fams) - 1:
                ax.set_xlabel("step k (binned)")
    handles, labels = legend_for(style)
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.03))
    fig.text(0.99, -0.01, f"Hazard = first errors / steps at risk within each bin; bins with fewer than "
             f"{min_at_risk} steps at risk are not drawn.", ha="right", va="top", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, out, "fig3_hazard_by_step")
    plt.close(fig)


def fig_errors(err: pd.DataFrame, out: Path, plt):
    import matplotlib.patches as mpatches

    models = [m for m in MODEL_ORDER if m in err.model.unique()]
    fams = [f for f in ("arith", "boxes") if f in err.family.unique()]
    bits = [b for b in BITS_ORDER if b in set(err.bits.astype(int))]
    fig, axes = plt.subplots(len(fams), len(models), figsize=(2.6 * len(models) + 0.6, 0.42 * len(bits) * len(fams) + 1.2),
                             sharex=True, squeeze=False)
    for i, fam in enumerate(fams):
        for j, model in enumerate(models):
            ax = axes[i][j]
            ax.grid(axis="y", visible=False)
            sub = err[(err.family == fam) & (err.model == model)].set_index("bits").reindex(bits)
            for r, b in enumerate(bits):
                if pd.isna(sub.loc[b, "chains"]):
                    continue
                left = 0.0
                for c, et in enumerate(ERROR_ORDER):
                    w = 100 * sub.loc[b, et] / sub.loc[b, "chains"]
                    if w > 0:
                        ax.barh(r, w, left=left, height=0.62, color=CATEGORICAL[c], edgecolor=SURFACE, linewidth=1.0)
                    left += w
            ax.set_yticks(range(len(bits)), [bits_label(b) for b in bits])
            ax.invert_yaxis()
            ax.set_xlim(0, 100)
            if i == 0:
                ax.set_title(f"Qwen3-{model}")
            if j == 0:
                ax.set_ylabel(FAMILY_NAME[fam])
            if i == len(fams) - 1:
                ax.set_xlabel("chains with a first error, by type\n(% of all step-by-step chains)")
    handles = [mpatches.Patch(color=CATEGORICAL[c], label=et) for c, et in enumerate(ERROR_ORDER)]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, out, "fig4_error_types")
    plt.close(fig)


def fig_headline(gaps: pd.DataFrame, out: Path, plt):
    """Accuracy change vs bf16 on MMLU, 1-step and 16-step arithmetic chains, per model and precision."""
    if gaps.empty:
        return
    series = [(c, lbl) for c, lbl in (("mmlu", "MMLU (single step)"), ("arith_N1", "arithmetic, N = 1"),
                                      ("arith_N16", "arithmetic, N = 16")) if c in gaps]
    models = [m for m in MODEL_ORDER if m in gaps.model.unique()]
    bits = [b for b in BITS_ORDER if b in set(gaps.bits.astype(int))]
    fig, axes = plt.subplots(1, len(models), figsize=(2.5 * len(models) + 0.4, 2.6), sharey=True, squeeze=False)
    for j, model in enumerate(models):
        ax = axes[0][j]
        s = gaps[gaps.model == model].set_index("bits").reindex(bits)
        for c, (col, lbl) in enumerate(series):
            x = [i + (c - (len(series) - 1) / 2) * 0.18 for i in range(len(bits))]
            ax.plot(x, s[col], linestyle="none", color=CATEGORICAL[c], marker="o", ms=5, mec=SURFACE, mew=1.0, label=lbl)
        ax.axhline(0, color=AXIS, lw=0.8, zorder=1)
        ax.set_xticks(range(len(bits)), [bits_label(b) for b in bits])
        ax.set_title(f"Qwen3-{model}")
        ax.set_xlabel("weight precision")
        if j == 0:
            ax.set_ylabel("accuracy change vs bf16\n(percentage points)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, out, "fig5_benchmark_vs_depth")
    plt.close(fig)


# --------------------------------------------------------------------------- summary
def md_table(df: pd.DataFrame, floatfmt: str = "{:.3g}") -> str:
    if df is None or df.empty:
        return "_(no data yet)_\n"
    cols = list(df.columns)

    def fmt(v):
        if isinstance(v, float):
            return "" if np.isnan(v) else floatfmt.format(v)
        return str(v)

    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def _ordered(t: pd.DataFrame) -> pd.DataFrame:
    """Rows in reading order: model size, then task, then precision from bf16 down."""
    keys = [c for c in ("model", "family", "format") if c in t]
    t = t.copy()
    if "model" in t:
        t["_m"] = t["model"].map({m: i for i, m in enumerate(MODEL_ORDER)})
    t["_b"] = -t["bits"].astype(float)
    t = t.sort_values((["_m"] if "model" in t else []) + [k for k in keys if k != "model"] + ["_b"])
    t["bits"] = t["bits"].map(bits_label)
    return t.drop(columns=[c for c in ("_m", "_b") if c in t])


def write_summary(path: Path, df, acc, eps, trend, err, cl, mm, perf, gaps):
    def pct(x):
        return 100 * x

    parts = [f"# Results summary (auto-generated {time.strftime('%Y-%m-%d %H:%M')})\n",
             f"{len(df):,} graded generations: models {sorted(df.model.unique(), key=MODEL_ORDER.index)}, "
             f"precisions {[bits_label(b) for b in sorted(df.bits.unique(), reverse=True)]}, "
             f"items per cell {int(acc.n.min())}-{int(acc.n.max())}.\n"]

    e = _ordered(eps)
    e["eps (95% CI)"] = [f"{x:.4f} [{lo:.4f}, {hi:.4f}]" for x, lo, hi in zip(e.eps, e.eps_lo, e.eps_hi)]
    if "d_eps" in e:
        e["Δε vs bf16 (95% CI)"] = ["" if np.isnan(d) else f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}]"
                                    for d, lo, hi in zip(e.d_eps, e.d_lo, e.d_hi)]
    keep = ["model", "family", "bits", "n_items", "events", "steps_at_risk", "eps (95% CI)"] + (
        ["Δε vs bf16 (95% CI)"] if "Δε vs bf16 (95% CI)" in e else [])
    parts += ["## Per-step error rate (step-by-step answers)\n", md_table(e[keep])]

    a = acc[acc.format == "cot"].pivot_table(index=["model", "family", "bits"], columns="depth", values="acc")
    a = _ordered((100 * a).round(1).reset_index())
    parts += ["## Final-answer accuracy, step-by-step (%)\n", md_table(a, "{:.1f}")]
    d = acc[acc.format == "direct"].pivot_table(index=["model", "family", "bits"], columns="depth", values="acc")
    d = _ordered((100 * d).round(1).reset_index())
    parts += ["## Final-answer accuracy, direct answer (%)\n", md_table(d, "{:.1f}")]

    if not cl.empty:
        c = _ordered(cl[cl.term == "x_log2N"][["model", "family", "format", "bits", "coef", "lo", "hi", "p"]])
        parts += ["## H1: does the precision penalty grow with depth? (conditional logit, b-bit × log2 N)\n",
                  "Negative = the b-bit model falls further behind bf16 as N doubles (log-odds per doubling).\n\n",
                  md_table(c)]
    if not trend.empty and "slope_log2k" in trend:
        t = _ordered(trend.dropna(subset=["slope_log2k"]))
        parts += ["## H2: does the first-error hazard change with step index? (logit h_k = a + b·log2 k)\n",
                  "b ≈ 0: constant per-step error; b > 0: errors more likely deeper into the chain.\n\n",
                  md_table(t[["model", "family", "bits", "events", "slope_log2k", "slope_lo", "slope_hi", "p"]])]
    er = err.copy()
    for c in ERROR_ORDER:
        er[c] = (100 * er[c] / er["chains"]).round(1)
    er = _ordered(er)
    parts += ["## First-error type (% of step-by-step chains)\n", md_table(er, "{:.1f}")]
    if not mm.empty:
        m = _ordered(mm)
        for c in ("acc", "ci_lo", "ci_hi"):
            m[c] = pct(m[c]).round(1)
        if "d_acc" in m:
            m["d_acc"] = pct(m["d_acc"]).round(1)
            m["flip_rate"] = pct(m["flip_rate"]).round(1)
        parts += ["## MMLU reference (1,000 questions, %)\n", md_table(m, "{:.3g}")]
    if not gaps.empty:
        g = _ordered(gaps)
        parts += ["## Accuracy change vs bf16 (percentage points)\n", md_table(g.round(1), "{:.1f}")]
    if not perf.empty:
        p = _ordered(perf)
        parts += ["## Throughput and memory (M1 Pro, batched greedy decoding)\n", md_table(p.round(2), "{:.4g}")]
    path.write_text("\n".join(parts))


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(ROOT / "results" / "raw"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    raw, out = Path(args.raw), Path(args.out)
    tables, figs = out / "tables", out / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)

    df = load_results(raw)
    df.drop(columns=["pred"]).to_csv(tables / "graded_items.csv.gz", index=False)
    acc = accuracy_table(df)
    eps = per_step_error(df, n_boot=args.boot)
    haz = hazard_table(df)
    hazb = binned_hazard(haz)
    trend = hazard_trend(df)
    step1 = first_step_by_depth(df)
    err = error_types(df)
    details = error_details(df)
    tests = paired_tests(df)
    cl = clogit_table(df)
    mm = mmlu_table(load_mmlu(raw))
    perf = perf_table(raw)
    gaps = headline_gaps(acc, mm)
    for name, t in [("accuracy", acc), ("per_step_error", eps), ("hazard", haz), ("hazard_binned", hazb), ("hazard_trend", trend),
                    ("step1_error_by_depth", step1), ("error_types", err), ("error_details", details),
                    ("paired_tests", tests), ("clogit", cl), ("mmlu", mm), ("perf", perf), ("headline_gaps", gaps)]:
        t.to_csv(tables / f"{name}.csv", index=False, float_format="%.5g")

    plt = setup_style()
    fig_accuracy(acc, figs, plt)
    fig_eps(eps, figs, plt)
    fig_hazard(haz, figs, plt)
    fig_errors(err, figs, plt)
    fig_headline(gaps, figs, plt)
    write_summary(out / "summary.md", df, acc, eps, trend, err, cl, mm, perf, gaps)
    print(f"graded {len(df)} generations; tables -> {tables}, figures -> {figs}, summary -> {out / 'summary.md'}")


if __name__ == "__main__":
    main()
