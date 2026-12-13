"""Extra checks behind RESULTS.md that scripts/analyze.py does not produce.

Reads the graded items that analyze.py writes (graded_items.csv.gz) plus the raw generations,
prints a short report and writes extra_*.csv next to the graded items:

* extra_hazard_within_depth.csv: first-error hazard by step, computed separately for each chain
  length, so a rise along the chain cannot come from pooling short and long chains; with the
  number of chains still correct when each step bin starts;
* extra_first_errors_by_bin.csv: first errors by step bin and error type, per chain length;
* extra_constant_hazard_check.csv: share of fully correct chains vs (1 - eps)^N;
* extra_wrong_instruction_kinds.csv: what a wrong instruction in an arithmetic chain was
  (the previous step's operation repeated, the right number with the wrong operation, ...),
  per chain length and step;
* extra_extra_steps.csv: step-by-step answers that write more steps than the problem has;
* extra_example_length_stops.csv: step-by-step answers to problems longer than the worked
  example that stop after exactly as many steps as the example has (3);
* extra_template_echo.csv: direct answers that copy the template ("Answer: <number>");
* extra_mmlu_letters.csv: MMLU accuracy and share of predictions per answer letter.

Only items in the graded table are used, so the pass-1 numbers can be reproduced after pass 2
has added items to results/raw:

    python scripts/extra_checks.py --tables results/pass1/tables
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qdepth.grading import ARITH_STEP_RE, OP_NAME, STEP_LINE_RE  # noqa: E402
from qdepth.prompts import DEMOS  # noqa: E402
from qdepth.tasks import make_item  # noqa: E402

BINS = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 12), (13, 16)]
LETTERS = "ABCD"
DEMO_STEPS = {family: len(demo["steps"]) for family, demo in DEMOS.items()}


def load_texts(raw: Path, graded: pd.DataFrame) -> dict:
    """(model, bits, item_id, format) -> generated text, for the graded items only."""
    wanted = set(zip(graded.model, graded.bits, graded.item_id, graded.format))
    texts = {}
    for model, bits in graded[["model", "bits"]].drop_duplicates().itertuples(index=False):
        with open(raw / f"{model}_{bits}bit.jsonl") as f:
            for line in f:
                r = json.loads(line)
                key = (model, bits, r["item_id"], r["format"])
                if key in wanted:
                    texts[key] = r["text"]
    return texts


def n_step_lines(r, texts: dict) -> int:
    """Number of step lines in a step-by-step answer."""
    text = texts[(r.model, r.bits, r.item_id, "cot")]
    return len(ARITH_STEP_RE.findall(text) if r.family == "arith" else STEP_LINE_RE.findall(text))


def hazard_within_depth(cot: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (model, bits, fam, depth), s in cot.groupby(["model", "bits", "family", "depth"]):
        fe = s["first_error"].to_numpy(float)
        for lo, hi in BINS:
            if lo > depth:
                break
            ks = range(lo, min(hi, depth) + 1)
            at_risk = sum(int((np.isnan(fe) | (fe >= k)).sum()) for k in ks)
            events = sum(int((fe == k).sum()) for k in ks)
            out.append({"model": model, "bits": bits, "family": fam, "depth": depth, "steps": f"{lo}-{min(hi, depth)}",
                        "chains_at_start": int((np.isnan(fe) | (fe >= lo)).sum()),
                        "events": events, "at_risk": at_risk, "hazard": events / at_risk if at_risk else np.nan})
    return pd.DataFrame(out)


def first_errors_by_bin(cot: pd.DataFrame) -> pd.DataFrame:
    s = cot[cot["first_error"].notna()]
    steps = pd.cut(s["first_error"], [0] + [hi for _, hi in BINS], labels=[f"{lo}-{hi}" for lo, hi in BINS])
    return (s.assign(steps=steps)
            .groupby(["model", "bits", "family", "depth", "steps", "error_type", "error_detail"], observed=True)
            .size().rename("n").reset_index())


def constant_hazard_check(cot: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (model, bits, fam), s in cot.groupby(["model", "bits", "family"]):
        event = s["first_error"].notna()
        exposure = np.where(event, s["first_error"].fillna(0), s["depth"])
        eps = event.sum() / exposure.sum()
        for depth, d in s.groupby("depth"):
            out.append({"model": model, "bits": bits, "family": fam, "eps": eps, "depth": depth,
                        "chain_ok": d["chain_ok"].mean(), "predicted": (1 - eps) ** depth})
    return pd.DataFrame(out)


def wrong_instruction_kinds(cot: pd.DataFrame, texts: dict) -> pd.DataFrame:
    out = []
    sel = cot[(cot["family"] == "arith") & (cot["error_detail"] == "wrong_instruction")]
    for r in sel.itertuples(index=False):
        fam, d, i = r.item_id.split("-")
        steps = make_item(fam, int(d), int(i))["steps"]
        k = int(r.first_error)
        _, _, op, arg, _ = ARITH_STEP_RE.findall(texts[(r.model, r.bits, r.item_id, "cot")])[k - 1]
        said, truth = (OP_NAME[op], int(arg)), (steps[k - 1]["op"], steps[k - 1]["arg"])
        if k > 1 and said == (steps[k - 2]["op"], steps[k - 2]["arg"]):
            kind = "repeats_previous_step"
        elif said[1] == truth[1]:
            kind = "right_number_wrong_operation"
        elif said[0] == truth[0]:
            kind = "right_operation_wrong_number"
        elif any(said == (s["op"], s["arg"]) for s in steps):
            kind = "another_steps_instruction"
        else:
            kind = "other"
        out.append({"model": r.model, "bits": r.bits, "depth": r.depth, "step": k, "kind": kind})
    t = pd.DataFrame(out, columns=["model", "bits", "depth", "step", "kind"])
    return t.groupby(["model", "bits", "depth", "step", "kind"]).size().rename("n").reset_index()


def extra_steps(cot: pd.DataFrame, texts: dict) -> pd.DataFrame:
    t = cot.assign(wrote_extra=[n_step_lines(r, texts) > r.depth for r in cot.itertuples(index=False)])
    return t.groupby(["model", "bits", "family", "depth"])["wrote_extra"].agg(["mean", "size"]).reset_index().rename(
        columns={"mean": "share", "size": "n"})


def example_length_stops(cot: pd.DataFrame, texts: dict) -> pd.DataFrame:
    t = cot[cot["depth"] > cot["family"].map(DEMO_STEPS)]
    t = t.assign(stopped=[n_step_lines(r, texts) == DEMO_STEPS[r.family] for r in t.itertuples(index=False)])
    return t.groupby(["model", "bits", "family", "depth"])["stopped"].agg(["sum", "size"]).reset_index().rename(
        columns={"sum": "stopped", "size": "n"})


def template_echo(direct: pd.DataFrame, texts: dict) -> pd.DataFrame:
    t = direct.assign(echo=[("<number>" in texts[(r.model, r.bits, r.item_id, "direct")]
                             or "<item>" in texts[(r.model, r.bits, r.item_id, "direct")])
                            for r in direct.itertuples(index=False)])
    return t.groupby(["model", "bits", "family"])["echo"].agg(["sum", "size"]).reset_index().rename(
        columns={"sum": "echoed", "size": "n"})


def mmlu_letters(raw: Path) -> pd.DataFrame:
    out = []
    for path in sorted(raw.glob("mmlu_*bit.jsonl")):
        m = pd.read_json(path, lines=True)
        row = {"model": m["model"].iloc[0], "bits": int(m["bits"].iloc[0]), "n": len(m), "acc": m["correct"].mean()}
        shares = m["pred"].value_counts(normalize=True)
        row.update({f"pred_{c}": shares.get(i, 0.0) for i, c in enumerate(LETTERS)})
        out.append(row)
    return pd.DataFrame(out)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tables", default=str(ROOT / "results" / "tables"),
                    help="folder with graded_items.csv.gz; the extra_*.csv files are written there too")
    ap.add_argument("--raw", default=str(ROOT / "results" / "raw"))
    args = ap.parse_args(argv)
    tables, raw = Path(args.tables), Path(args.raw)

    graded = pd.read_csv(tables / "graded_items.csv.gz")
    texts = load_texts(raw, graded)
    cot, direct = graded[graded["format"] == "cot"], graded[graded["format"] == "direct"]
    results = {
        "hazard_within_depth": hazard_within_depth(cot),
        "first_errors_by_bin": first_errors_by_bin(cot),
        "constant_hazard_check": constant_hazard_check(cot),
        "wrong_instruction_kinds": wrong_instruction_kinds(cot, texts),
        "extra_steps": extra_steps(cot, texts),
        "example_length_stops": example_length_stops(cot, texts),
        "template_echo": template_echo(direct, texts),
        "mmlu_letters": mmlu_letters(raw),
    }
    for name, t in results.items():
        t.to_csv(tables / f"extra_{name}.csv", index=False)

    pd.set_option("display.width", 160)
    h = results["hazard_within_depth"]
    h4 = h[(h.model == "4B") & (h.bits == 3)]
    print("First-error hazard within fixed chain lengths, 4B at 3 bits:")
    print(h4.pivot_table(index=["family", "depth"], columns="steps", values="hazard", sort=False).round(3).to_string())
    print("\nChains still correct when each step bin starts, 4B at 3 bits:")
    print(h4.pivot_table(index=["family", "depth"], columns="steps", values="chains_at_start", sort=False).to_string())
    b = results["first_errors_by_bin"]
    print("\nFirst errors by step bin and kind, 4B at 3 bits, arithmetic, 12 and 16 steps:")
    print(b[(b.model == "4B") & (b.bits == 3) & (b.family == "arith") & (b.depth >= 12)].pivot_table(
        index=["depth", "steps"], columns="error_detail", values="n", fill_value=0, sort=False).to_string())
    c = results["constant_hazard_check"]
    print("\nFully correct chains vs (1 - eps)^N, 4B at 3 bits:")
    print(c[(c.model == "4B") & (c.bits == 3)].round(3).to_string(index=False))
    w = results["wrong_instruction_kinds"]
    w = w.assign(at_step_1=w.n.where(w.step == 1, 0), at_step_3=w.n.where(w.step == 3, 0))
    print("\nWrong-instruction errors in arithmetic chains:")
    print(w.groupby(["model", "bits", "kind"])[["n", "at_step_1", "at_step_3"]].sum().to_string())
    e = results["extra_steps"]
    print("\nStep-by-step answers with more steps than asked (cells above 5%):")
    print(e[e.share > 0.05].round(2).to_string(index=False))
    s = results["example_length_stops"]
    print(f"\nStep-by-step answers that stop at the worked example's length ({DEMO_STEPS}), cells with any:")
    print(s[s.stopped > 0].to_string(index=False))
    t = results["template_echo"]
    print("\nDirect answers that copy the answer template (cells with any):")
    print(t[t.echoed > 0].to_string(index=False))
    print("\nMMLU accuracy and answer-letter shares:")
    print(results["mmlu_letters"].round(2).to_string(index=False))
    print(f"\nwrote {len(results)} extra_*.csv files to {tables}")


if __name__ == "__main__":
    main()
