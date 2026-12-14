"""Analyze the two M3 checks: GSM-Symbolic (MLX) and llama.cpp Q4_K_M.

    python scripts/analyze_checks.py [--out results/checks]

GSM-Symbolic (results/gsm_symbolic/): accuracy per precision and variant (main < P1 < P2 in
added clauses), the paired 4-bit change per variant, and whether that change grows with the
added clauses. Items from one template are correlated, so CIs come from a bootstrap over
templates; the interaction is also tested with a conditional logit stratified by (template,
instance), which pairs the same problem slot across variants and precisions.

llama.cpp (results/llamacpp/): analyze.py's tables for BF16 vs Q4_K_M within llama.cpp, next
to MLX bf16 vs 4-bit on exactly the same cells and items (results/raw/). The engines are never
paired with each other; the cross-engine agreement table shows why.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze as A  # noqa: E402
from qdepth import gsm  # noqa: E402

VARIANT_NAME = {"main": "GSM-Symbolic", "p1": "P1 (+1 clause)", "p2": "P2 (+2 clauses)"}


# --------------------------------------------------------------------------- GSM-Symbolic
def load_gsm(raw: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(raw.glob("*bit.jsonl")):
        for r in map(json.loads, open(path)):
            pred, followed = gsm.parse_answer(r["text"])
            row = {k: r[k] for k in ("model", "bits", "variant", "template", "instance", "item_id", "gold",
                                     "gen_tokens", "truncated")}
            row.update(pred=pred, followed_format=followed, correct=gsm.is_correct(pred, r["gold"]))
            rows.append(row)
    df = pd.DataFrame(rows)
    if not df.empty:  # reference-solution step counts (dataset downloaded at a pinned revision)
        items = gsm.load_items(df["template"].nunique(), int(df["instance"].max()) + 1)
        steps = {it["id"]: it["ref_steps"] for it in items}
        df["ref_steps"] = df["item_id"].map(steps)
    return df


def gsm_accuracy(df: pd.DataFrame) -> pd.DataFrame:
    t = df.groupby(["model", "bits", "variant"]).agg(
        n=("correct", "size"), correct=("correct", "sum"), followed_format=("followed_format", "mean"),
        truncated=("truncated", "mean"), mean_tokens=("gen_tokens", "mean")).reset_index()
    t["acc"] = t["correct"] / t["n"]
    t["ci_lo"], t["ci_hi"] = A.wilson(t["correct"], t["n"])
    t["_v"] = t["variant"].map(gsm.VARIANTS.index)
    return t.sort_values(["model", "bits", "_v"], ascending=[True, False, True]).drop(columns="_v").reset_index(drop=True)


def gsm_paired(df: pd.DataFrame, n_boot: int = 2000, seed: int = 0):
    """Per variant: the paired b-bit change in accuracy (template-bootstrap CI, exact McNemar).
    Plus how much that change differs between P1/P2 and main (template bootstrap)."""
    from scipy.stats import binomtest

    rng = np.random.default_rng(seed)
    rows, growth = [], []
    for model, sub in df.groupby("model"):
        for b in sorted((x for x in sub["bits"].unique() if x != 16), reverse=True):
            piv = (sub[sub["bits"].isin([16, b])]
                   .pivot_table(index=["template", "variant", "instance"], columns="bits", values="correct",
                                aggfunc="first")
                   .dropna().astype(float).reset_index())
            templates = sorted(piv["template"].unique(), key=int)
            variants = [v for v in gsm.VARIANTS if v in set(piv["variant"])]
            ti = {t: i for i, t in enumerate(templates)}
            vi = {v: j for j, v in enumerate(variants)}
            S = np.zeros((len(templates), len(variants), 2))   # correct counts: bf16, b-bit
            N = np.zeros((len(templates), len(variants)))
            for t, v, c16, cb in zip(piv["template"], piv["variant"], piv[16], piv[b]):
                S[ti[t], vi[v]] += (c16, cb)
                N[ti[t], vi[v]] += 1
            idx = rng.integers(0, len(templates), size=(n_boot, len(templates)))
            bs, bn = S[idx].sum(1), N[idx].sum(1)
            change_boot = (bs[..., 1] - bs[..., 0]) / bn
            ret_boot = bs[..., 1] / bs[..., 0]                      # b-bit accuracy as a share of bf16's
            tot, ntot = S.sum(0), N.sum(0)
            change = (tot[:, 1] - tot[:, 0]) / ntot
            ret = tot[:, 1] / tot[:, 0]
            for v, j in vi.items():
                pv = piv[piv["variant"] == v]
                lost = int(((pv[16] == 1) & (pv[b] == 0)).sum())
                gained = int(((pv[16] == 0) & (pv[b] == 1)).sum())
                rows.append({"model": model, "bits": b, "variant": v, "n": int(ntot[j]),
                             "acc_bf16": tot[j, 0] / ntot[j], "acc_b": tot[j, 1] / ntot[j], "change": change[j],
                             "change_lo": np.quantile(change_boot[:, j], 0.025),
                             "change_hi": np.quantile(change_boot[:, j], 0.975),
                             "retention": ret[j], "retention_lo": np.quantile(ret_boot[:, j], 0.025),
                             "retention_hi": np.quantile(ret_boot[:, j], 0.975), "lost": lost, "gained": gained,
                             "p_mcnemar": binomtest(lost, lost + gained, 0.5).pvalue if lost + gained else 1.0})
            if "main" in vi:
                for v in variants:
                    if v == "main":
                        continue
                    for scale, est, boot in (("change (points)", change, change_boot), ("retention (ratio)", ret, ret_boot)):
                        d = boot[:, vi[v]] - boot[:, vi["main"]]
                        growth.append({"model": model, "bits": b, "scale": scale, "contrast": f"{v} minus main",
                                       "diff": est[vi[v]] - est[vi["main"]],
                                       "lo": np.quantile(d, 0.025), "hi": np.quantile(d, 0.975),
                                       "p_bootstrap": min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))})
    return pd.DataFrame(rows), pd.DataFrame(growth)


def gsm_clogit(df: pd.DataFrame) -> pd.DataFrame:
    """logit P(correct) = alpha_(template, instance) + p1 + p2 + b-bit + b-bit:p1 + b-bit:p2."""
    from statsmodels.discrete.conditional_models import ConditionalLogit

    out = []
    for model, sub in df.groupby("model"):
        for b in sorted((x for x in sub["bits"].unique() if x != 16), reverse=True):
            s = sub[sub["bits"].isin([16, b])]
            q = (s["bits"] == b).astype(float)
            X = pd.DataFrame({f"b{b}": q}, index=s.index)
            for v in ("p1", "p2"):
                X[v] = (s["variant"] == v).astype(float)
                X[f"b{b}:{v}"] = q * X[v]
            groups = s["template"].astype(str) + "-" + s["instance"].astype(str)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res = ConditionalLogit(s["correct"].astype(float), X, groups=groups).fit(disp=False)
            except Exception as e:  # e.g. too few answers yet
                out.append({"model": model, "bits": b, "term": f"failed: {e}"})
                continue
            ci = res.conf_int()
            for term in X.columns:
                out.append({"model": model, "bits": b, "term": term, "coef": res.params[term],
                            "lo": ci.loc[term, 0], "hi": ci.loc[term, 1], "p": res.pvalues[term]})
    return pd.DataFrame(out)


STEP_BINS = [(1, 2, "1-2"), (3, 3, "3"), (4, 4, "4"), (5, 5, "5"), (6, 7, "6-7"), (8, 99, "8+")]


def gsm_by_steps(df: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Exploratory: the paired b-bit change by the number of calculations in the reference
    solution, pooled over variants (CIs: paired bootstrap over items)."""
    rng = np.random.default_rng(seed)
    out = []
    for model, sub in df.groupby("model"):
        for b in sorted((x for x in sub["bits"].unique() if x != 16), reverse=True):
            piv = sub[sub["bits"].isin([16, b])].pivot_table(index=["item_id", "ref_steps"], columns="bits",
                                                             values="correct", aggfunc="first").dropna()
            piv = piv.astype(float).reset_index()
            for lo_s, hi_s, label in STEP_BINS:
                pb = piv[(piv["ref_steps"] >= lo_s) & (piv["ref_steps"] <= hi_s)]
                if pb.empty:
                    continue
                c16, cb = pb[16].to_numpy(), pb[b].to_numpy()
                idx = rng.integers(0, len(pb), size=(n_boot, len(pb)))
                boot = (cb[idx] - c16[idx]).mean(1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    ret_boot = cb[idx].sum(1) / c16[idx].sum(1)
                out.append({"model": model, "bits": b, "ref_steps": label, "n": len(pb),
                            "acc_bf16": c16.mean(), "acc_b": cb.mean(), "change": (cb - c16).mean(),
                            "change_lo": np.quantile(boot, 0.025), "change_hi": np.quantile(boot, 0.975),
                            "retention": cb.sum() / c16.sum() if c16.sum() else np.nan,
                            "retention_lo": np.nanquantile(ret_boot, 0.025), "retention_hi": np.nanquantile(ret_boot, 0.975)})
    return pd.DataFrame(out)


def gsm_steps_clogit(df: pd.DataFrame) -> pd.DataFrame:
    """Exploratory, same form as the main design's test: strata = item, so each problem is paired
    with itself across precisions; b-bit:log2(steps) < 0 means the penalty grows with steps."""
    from statsmodels.discrete.conditional_models import ConditionalLogit

    out = []
    for model, sub in df.groupby("model"):
        for b in sorted((x for x in sub["bits"].unique() if x != 16), reverse=True):
            s = sub[sub["bits"].isin([16, b])]
            q = (s["bits"] == b).astype(float)
            X = pd.DataFrame({f"b{b}": q, f"b{b}:log2_steps": q * np.log2(s["ref_steps"])}, index=s.index)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res = ConditionalLogit(s["correct"].astype(float), X, groups=s["item_id"]).fit(disp=False)
            except Exception as e:
                out.append({"model": model, "bits": b, "term": f"failed: {e}"})
                continue
            ci = res.conf_int()
            for term in X.columns:
                out.append({"model": model, "bits": b, "term": term, "coef": res.params[term],
                            "lo": ci.loc[term, 0], "hi": ci.loc[term, 1], "p": res.pvalues[term]})
    return pd.DataFrame(out)


def mmlu_reference(mlx_tables: Path, models) -> pd.DataFrame:
    path = mlx_tables / "mmlu.csv"
    if not path.exists():
        return pd.DataFrame()
    m = pd.read_csv(path)
    return m[m["model"].isin(models) & m["bits"].isin([16, 4])][["model", "bits", "n", "acc", "ci_lo", "ci_hi", "d_acc", "p"]]


# --------------------------------------------------------------------------- llama.cpp
def load_llamacpp(raw_llama: Path, raw_mlx: Path) -> pd.DataFrame:
    dl = A.load_results(raw_llama)
    dl["engine"] = "llama.cpp"
    cells = set(zip(dl["model"], dl["family"], dl["format"], dl["item_id"]))
    dm = A.load_results(raw_mlx)
    dm = dm[dm["bits"].isin([16, 4]) & dm["model"].isin(set(dl["model"]))]
    dm = dm[[c in cells for c in zip(dm["model"], dm["family"], dm["format"], dm["item_id"])]].copy()
    dm["engine"] = "MLX"
    return pd.concat([dm, dl], ignore_index=True)


def quant_label(engine: str, bits: int) -> str:
    if bits == 16:
        return "bf16"
    return "Q4_K_M" if engine == "llama.cpp" else "4-bit RTN g64"


def per_engine(df: pd.DataFrame, fn) -> pd.DataFrame:
    frames = []
    for eng, sub in df.groupby("engine"):
        t = fn(sub.drop(columns=["engine"]))
        if t is not None and not t.empty:
            t.insert(0, "engine", eng)
            frames.append(t)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def cross_engine_agreement(df: pd.DataFrame) -> pd.DataFrame:
    """How often MLX and llama.cpp give the same verdict and the same answer on the same item."""
    out = []
    keys = ["model", "family", "format", "item_id"]
    for b in (16, 4):
        m = df[(df.engine == "MLX") & (df.bits == b)].set_index(keys)
        l = df[(df.engine == "llama.cpp") & (df.bits == b)].set_index(keys)
        common = m.index.intersection(l.index)
        if common.empty:
            continue
        mm, ll = m.loc[common], l.loc[common]
        for (fam, fmt), _ in mm.groupby(level=["family", "format"]):
            sel_m = mm.xs((fam, fmt), level=("family", "format"))
            sel_l = ll.xs((fam, fmt), level=("family", "format"))
            out.append({"comparison": f"{quant_label('MLX', b)} (MLX) vs {quant_label('llama.cpp', b)} (llama.cpp)",
                        "family": fam, "format": fmt, "n": len(sel_m),
                        "same_verdict": (sel_m["correct"].to_numpy() == sel_l["correct"].to_numpy()).mean(),
                        "same_answer": (sel_m["pred"].astype(str).to_numpy() == sel_l["pred"].astype(str).to_numpy()).mean()})
    return pd.DataFrame(out)


def gap_table(paired: pd.DataFrame) -> pd.DataFrame:
    """Side by side: each engine's 4-bit accuracy change per cell."""
    p = paired.copy()
    p["change"] = p["acc_b"] - p["acc_bf16"]
    w = p.pivot_table(index=["model", "family", "format", "depth"], columns="engine",
                      values=["acc_bf16", "acc_b", "change", "p_holm"], aggfunc="first")
    w.columns = [f"{a} [{b}]" for a, b in w.columns]
    order = [c for e in ("MLX", "llama.cpp") for c in (f"acc_bf16 [{e}]", f"acc_b [{e}]", f"change [{e}]", f"p_holm [{e}]")
             if c in w.columns]
    return w[order].reset_index()


# --------------------------------------------------------------------------- figures
def fig_gsm(acc: pd.DataFrame, steps: pd.DataFrame, out: Path, plt):
    """Accuracy per variant; the 4-bit change by reference steps in points (planned scale) and as
    a share of bf16's accuracy (exploratory)."""
    # The colours each precision has in the M2 figures (five-precision ramp).
    style = {b: s for b, s in A.bits_style([16, 8, 5, 4, 3]).items() if b in set(acc.bits)}
    model = sorted(acc.model.unique(), key=A.MODEL_ORDER.index)[0]
    fig, (ax, ax2, ax3) = plt.subplots(1, 3, figsize=(10.2, 2.8), gridspec_kw={"width_ratios": [1, 1.1, 1.1]})
    for k, (b, (color, marker)) in enumerate(style.items()):
        s = acc[(acc.model == model) & (acc.bits == b)].set_index("variant").reindex(list(gsm.VARIANTS))
        x = np.arange(len(s)) + (k - 0.5) * 0.08
        ax.errorbar(x, 100 * s.acc, yerr=[100 * (s.acc - s.ci_lo), 100 * (s.ci_hi - s.acc)], color=color,
                    marker=marker, ms=5, mec=A.SURFACE, mew=1.0, capsize=2, label=A.bits_label(b))
    ax.set_xticks(range(len(gsm.VARIANTS)))
    ax.set_xticklabels([VARIANT_NAME[v].replace(" (", "\n(") for v in gsm.VARIANTS])
    ax.set_ylim(0, 100)
    ax.set_ylabel("accuracy (%)")
    ax.set_title(f"Qwen3-{model}: accuracy by version")
    ax.legend(loc="upper right", ncol=len(style))
    st = steps[steps.model == model]
    for b, (color, marker) in style.items():
        sb = st[st.bits == b]
        if sb.empty:
            continue
        x = np.arange(len(sb))
        ax2.errorbar(x, 100 * sb.change, yerr=[100 * (sb.change - sb.change_lo), 100 * (sb.change_hi - sb.change)],
                     color=color, marker=marker, ms=5, mec=A.SURFACE, mew=1.0, capsize=2)
        for xi, n in zip(x, sb.n):
            ax2.text(xi, 2.5, f"n={n}", ha="center", va="bottom", fontsize=6.5, color=A.MUTED)
        ax2.set_xticks(x)
        ax2.set_xticklabels(sb.ref_steps)
        ax3.errorbar(x, 100 * sb.retention, yerr=[100 * (sb.retention - sb.retention_lo),
                                                  100 * (sb.retention_hi - sb.retention)],
                     color=color, marker=marker, ms=5, mec=A.SURFACE, mew=1.0, capsize=2)
        ax3.set_xticks(x)
        ax3.set_xticklabels(sb.ref_steps)
    ax2.axhline(0, color=A.MUTED, lw=0.8, zorder=1)
    ax2.set_ylim(-45, 12)
    ax2.set_xlabel("calculations in the reference solution")
    ax2.set_ylabel("4-bit change (points)")
    ax2.set_title("4-bit change by solution length")
    ax3.axhline(100, color=A.MUTED, lw=0.8, zorder=1)
    ax3.set_ylim(0, 110)
    ax3.set_xlabel("calculations in the reference solution")
    ax3.set_ylabel("4-bit accuracy as % of bf16's")
    ax3.set_title("Same, relative (exploratory)")
    fig.tight_layout()
    A._save(fig, out, "fig_gsm_symbolic")
    plt.close(fig)


def fig_llamacpp(df: pd.DataFrame, out: Path, plt, n_boot: int = 2000, seed: int = 0):
    """4-bit accuracy change vs depth, step-by-step answers, one line per engine (paired bootstrap CIs)."""
    rng = np.random.default_rng(seed)
    cot = df[df.format == "cot"]
    fams = [f for f in ("arith", "boxes") if f in set(cot.family)]
    colors = {"MLX": A.CATEGORICAL[0], "llama.cpp": A.CATEGORICAL[1]}
    fig, axes = plt.subplots(1, len(fams), figsize=(3.4 * len(fams), 2.7), sharey=True, squeeze=False)
    for ax, fam in zip(axes[0], fams):
        for k, eng in enumerate(("MLX", "llama.cpp")):
            pts = []
            for d, sub in cot[(cot.family == fam) & (cot.engine == eng)].groupby("depth"):
                piv = sub.pivot_table(index="item_id", columns="bits", values="correct", aggfunc="first")
                if 16 not in piv or 4 not in piv:
                    continue
                piv = piv[[16, 4]].dropna().astype(float)
                diff = (piv[4] - piv[16]).to_numpy()
                boot = diff[rng.integers(0, len(diff), size=(n_boot, len(diff)))].mean(1)
                pts.append((d, diff.mean(), np.quantile(boot, 0.025), np.quantile(boot, 0.975)))
            if not pts:
                continue
            d, m, lo, hi = map(np.array, zip(*pts))
            ax.errorbar(d * (1 + (k - 0.5) * 0.06), 100 * m, yerr=[100 * (m - lo), 100 * (hi - m)],
                        color=colors[eng], marker="os"[k], ms=4.5, mec=A.SURFACE, mew=1.0, capsize=2,
                        label=f"{eng}: {quant_label(eng, 4)} vs bf16")
        ax.axhline(0, color=A.MUTED, lw=0.8, zorder=1)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 12, 16])
        ax.set_xticklabels(["1", "2", "4", "8", "12", "16"])
        ax.set_xlabel("reasoning depth N (steps)")
        ax.set_title(f"Qwen3-1.7B, {A.FAMILY_NAME[fam].lower()}, step-by-step")
    axes[0][0].set_ylabel("4-bit accuracy change (points)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    A._save(fig, out, "fig_llamacpp_q4km")
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gsm", default=str(ROOT / "results" / "gsm_symbolic"))
    ap.add_argument("--llamacpp", default=str(ROOT / "results" / "llamacpp"))
    ap.add_argument("--mlx", default=str(ROOT / "results" / "raw"))
    ap.add_argument("--out", default=str(ROOT / "results" / "checks"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plt = A.setup_style()
    md = [f"# M3 checks: GSM-Symbolic and llama.cpp Q4_K_M (auto-generated {pd.Timestamp.now():%Y-%m-%d %H:%M})", "",
          "Made by `scripts/analyze_checks.py`. Accuracy changes are b-bit minus bf16 as proportions "
          "(-0.05 = 5 points lower).", ""]

    gsm_raw = Path(args.gsm)
    if any(gsm_raw.glob("*bit.jsonl")):
        g = load_gsm(gsm_raw)
        acc = gsm_accuracy(g)
        paired, growth = gsm_paired(g)
        two = g["bits"].nunique() > 1
        cl = gsm_clogit(g) if two else pd.DataFrame()
        steps = gsm_by_steps(g) if two else pd.DataFrame()
        steps_cl = gsm_steps_clogit(g) if two else pd.DataFrame()
        mmlu = mmlu_reference(Path(args.mlx).parent / "tables", set(g["model"]))
        for name, t in (("gsm_accuracy", acc), ("gsm_paired", paired), ("gsm_change_growth", growth),
                        ("gsm_clogit", cl), ("gsm_by_steps", steps), ("gsm_steps_clogit", steps_cl)):
            t.to_csv(out / f"{name}.csv", index=False)
        fig_gsm(acc, steps, out, plt)
        md += ["## GSM-Symbolic (MLX; 50 templates x 8 instances per variant)", "", "### Accuracy", "",
               A.md_table(acc[["model", "bits", "variant", "n", "acc", "ci_lo", "ci_hi", "followed_format",
                               "truncated", "mean_tokens"]]),
               "Single-step reference, MMLU (1,000 questions, from the M2 run):", "", A.md_table(mmlu),
               "### Paired 4-bit change per variant (95% CI: bootstrap over templates; exact McNemar)", "",
               "retention = b-bit accuracy / bf16 accuracy.", "", A.md_table(paired),
               "### Does the change grow with added clauses? (bootstrap over templates)", "",
               "The points scale was planned; the retention scale was added after seeing the results "
               "(exploratory).", "", A.md_table(growth),
               "### Conditional logit, strata = (template, instance)", "", A.md_table(cl),
               "### Exploratory: by calculations in the reference solution (all versions pooled)", "",
               "Steps = number of \"=\" in the dataset's reference solution. Added after seeing the "
               "per-version results. CIs: paired bootstrap over items.", "", A.md_table(steps),
               "Conditional logit, strata = item (same form as the main design's depth test):", "",
               A.md_table(steps_cl), ""]

    llama_raw = Path(args.llamacpp)
    if any(llama_raw.glob("*bit.jsonl")):
        df = load_llamacpp(llama_raw, Path(args.mlx))
        acc = per_engine(df, A.accuracy_table)
        paired = per_engine(df, A.paired_tests)
        eps = per_engine(df, A.per_step_error)
        cl = per_engine(df, A.clogit_table)
        err = per_engine(df, A.error_types)
        agree = cross_engine_agreement(df)
        gaps = gap_table(paired) if not paired.empty else pd.DataFrame()
        for name, t in (("llamacpp_accuracy", acc), ("llamacpp_paired_tests", paired),
                        ("llamacpp_per_step_error", eps), ("llamacpp_clogit", cl), ("llamacpp_error_types", err),
                        ("llamacpp_engine_agreement", agree), ("llamacpp_vs_mlx_changes", gaps)):
            t.to_csv(out / f"{name}.csv", index=False)
        fig_llamacpp(df, out, plt)
        md += ["## llama.cpp: BF16 vs Q4_K_M, next to MLX bf16 vs 4-bit on the same items", "",
               "In llama.cpp rows, bits=4 means Q4_K_M. The engines are compared side by side, never paired.", "",
               "### 4-bit accuracy change per cell, both engines (p_holm: exact McNemar, Holm-corrected)", "",
               A.md_table(gaps),
               "### Depth interaction per engine (conditional logit; x_log2N < 0: the penalty grows with depth)", "",
               A.md_table(cl), "### Per-step error rate (step-by-step answers)", "", A.md_table(eps),
               "### Error types (step-by-step chains)", "", A.md_table(err),
               "### Same item, same nominal precision: how often the two engines agree", "", A.md_table(agree), ""]

    (out / "summary.md").write_text("\n".join(md))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
