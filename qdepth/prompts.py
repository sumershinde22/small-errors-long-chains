"""Prompt templates.

Every prompt is a short chat: one fixed 3-step worked example (user turn + assistant turn) in
the requested format, then the real problem. In ``cot`` answers each step line restates the
instruction it applies and then gives the result, so step k can be checked against
instruction k.

Pilot notes: without the worked example, 0.6B answered direct questions by echoing the start
value (arith) or the box letter (boxes), so direct accuracy at N=1 fell from 75% to 25%. With
it, models that cannot compute an answer sometimes copy the example's answer; that is wrong
either way and is tracked as a diagnostic (``copied_demo``).

The templates are identical for every depth and every precision.

Formats:
* ``cot``: one line per step, then ``Answer: ...``.
* ``direct``: only ``Answer: ...`` (generation is also capped at a few tokens).
"""
from __future__ import annotations

from .tasks import BOXES

OP_TEXT = {"add": "add {a}", "sub": "subtract {a}", "mul": "multiply by {a}"}
OP_SYM = {"add": "+", "sub": "-", "mul": "*"}


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def instruction(family: str, fmt: str, n: int) -> str:
    if fmt == "direct":
        if family == "arith":
            return "Do not show any work. Reply with a single line \"Answer: <number>\" and nothing else."
        return "Do not show any work. Reply with a single line \"Answer: <item>\" naming the item, and nothing else."
    if family == "arith":
        return (
            f"Work through the {_plural(n, 'operation')} one at a time. Write exactly one line per operation "
            f"({_plural(n, 'line')} in total), in the form \"Step k: <previous value> <op> <number> = <result>\" "
            "using +, - or *. After the last step, write a final line \"Answer: <number>\". Write nothing else."
        )
    return (
        f"Work through the {_plural(n, 'swap')} one at a time. Write exactly one line per swap "
        f"({_plural(n, 'line')} in total), in the form \"Step k: swap <X> and <Y> -> A=<item>, B=<item>, "
        "C=<item>, D=<item>, E=<item>\", showing the contents of all five boxes after that swap. After the "
        "last step, write a final line \"Answer: <item>\". Write nothing else."
    )

# Fixed worked examples (3 steps), used as the demonstration turn.
DEMO_ARITH = {
    "family": "arith", "depth": 3, "start": 20, "answer": 66,
    "steps": [
        {"op": "add", "arg": 5, "prev": 20, "value": 25},
        {"op": "mul", "arg": 3, "prev": 25, "value": 75},
        {"op": "sub", "arg": 9, "prev": 75, "value": 66},
    ],
}
DEMO_BOXES = {
    "family": "boxes", "depth": 3, "query": "B", "answer": "sock",
    "start": {"A": "mug", "B": "toy", "C": "ring", "D": "vase", "E": "sock"},
    "steps": [
        {"swap": ["A", "C"], "state": {"A": "ring", "B": "toy", "C": "mug", "D": "vase", "E": "sock"}},
        {"swap": ["B", "E"], "state": {"A": "ring", "B": "sock", "C": "mug", "D": "vase", "E": "toy"}},
        {"swap": ["C", "D"], "state": {"A": "ring", "B": "sock", "C": "vase", "D": "mug", "E": "toy"}},
    ],
}
DEMOS = {"arith": DEMO_ARITH, "boxes": DEMO_BOXES}


def state_str(state: dict) -> str:
    return ", ".join(f"{b}={state[b]}" for b in BOXES)


def problem_text(item: dict) -> str:
    if item["family"] == "arith":
        lines = [f"Start with the number {item['start']} and apply these operations in order:"]
        lines += [f"{k}. " + OP_TEXT[s["op"]].format(a=s["arg"]) for k, s in enumerate(item["steps"], 1)]
        return "\n".join(lines)
    lines = [f"There are five boxes. At the start: {state_str(item['start'])}.", "Apply these swaps in order:"]
    lines += [f"{k}. Swap the contents of boxes {s['swap'][0]} and {s['swap'][1]}." for k, s in enumerate(item["steps"], 1)]
    lines.append(f"Question: which item is in box {item['query']} at the end?")
    return "\n".join(lines)


def reference_answer(item: dict, fmt: str) -> str:
    """The ideal response in a given format (used for the demo turn and for tests)."""
    if fmt == "direct":
        return f"Answer: {item['answer']}"
    if item["family"] == "arith":
        lines = [f"Step {k}: {s['prev']} {OP_SYM[s['op']]} {s['arg']} = {s['value']}" for k, s in enumerate(item["steps"], 1)]
    else:
        lines = [f"Step {k}: swap {s['swap'][0]} and {s['swap'][1]} -> {state_str(s['state'])}"
                 for k, s in enumerate(item["steps"], 1)]
    return "\n".join(lines + [f"Answer: {item['answer']}"])


def build_messages(item: dict, fmt: str) -> list[dict]:
    fam = item["family"]
    demo = DEMOS[fam]
    return [
        {"role": "user", "content": problem_text(demo) + "\n\n" + instruction(fam, fmt, demo["depth"])},
        {"role": "assistant", "content": reference_answer(demo, fmt)},
        {"role": "user", "content": problem_text(item) + "\n\n" + instruction(fam, fmt, item["depth"])},
    ]


def max_new_tokens(item: dict, fmt: str) -> int:
    """Generous caps: about 1.5x the length of a perfect answer (measured in the pilot)."""
    if fmt == "direct":
        return 16
    per_step = 24 if item["family"] == "arith" else 40
    return per_step * item["depth"] + 24
