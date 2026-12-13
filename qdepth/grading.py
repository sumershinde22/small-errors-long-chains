"""Automatic grading: final answers, plus step-level first-error localization for ``cot``.

No LLM judge is used. For step-by-step answers we walk the model's step lines in order and
stop at the first one that disagrees with the ground-truth chain. That step index is the
"first error"; its type says *what* went wrong:

Each step line restates its instruction and then gives the result, so the checks run in the
same order for both families:

* ``instruction`` - the restated instruction is not instruction k (wrong operation/number or
                    wrong pair; ``skipped_ahead`` when it is instruction k+1).
* ``carry``       - the step did not start from the previous correct state (arith: wrong left
                    operand; boxes: boxes outside the swapped pair changed).
* ``execution``   - right instruction, right starting state, wrong result (arithmetic slip; or a
                    swap applied wrongly: nothing changed, the wrong pair moved, or an item was
                    duplicated or lost).
* ``format``      - the step line is missing or malformed, or the output was truncated.
* ``final``       - every step was right but the final answer is missing or wrong.
"""
from __future__ import annotations

import re

from .tasks import BOXES, ITEM_POOL, apply_arith, apply_swap

ARITH_STEP_RE = re.compile(
    r"^\s*\**\s*Step\s*(\d+)\s*\**\s*[:.]\s*\**\s*(-?\d+)\s*([+\-*x×−])\s*(-?\d+)\s*=\s*(-?\d+)",
    re.MULTILINE | re.IGNORECASE,
)
STEP_LINE_RE = re.compile(r"^\s*\**\s*Step\s*(\d+)\s*\**\s*[:.](.*)$", re.MULTILINE | re.IGNORECASE)
ANSWER_LINE_RE = re.compile(r"Answer\s*\**\s*:\s*(.*)", re.IGNORECASE)
INT_RE = re.compile(r"-?\d+")
PAIR_RE = re.compile(r"\b([A-E])\s*[=:]\s*([A-Za-z]+)")
SWAP_RE = re.compile(r"swap\s*(?:boxes\s*)?([A-E])\s*(?:and|&|,|<->)\s*([A-E])", re.IGNORECASE)
OP_NAME = {"+": "add", "-": "sub", "−": "sub", "*": "mul", "x": "mul", "X": "mul", "×": "mul"}


def _answer_text(text: str) -> str | None:
    matches = ANSWER_LINE_RE.findall(text)
    return matches[-1].strip() if matches else None


def parse_arith_answer(text: str) -> int | None:
    ans = _answer_text(text)
    if ans is None:
        return None
    m = INT_RE.search(ans)
    return int(m.group()) if m else None


def parse_boxes_answer(text: str) -> str | None:
    ans = _answer_text(text)
    if ans is None:
        return None
    words = re.findall(r"[a-z]+", ans.lower())
    found = [w for w in words if w in ITEM_POOL]
    return found[0] if len(set(found)) == 1 else None


def parse_state(line: str) -> dict:
    state = {}
    for box, item in PAIR_RE.findall(line):
        state.setdefault(box, item.lower())
    return state


def _first_error_arith(item: dict, text: str, truncated: bool):
    steps = ARITH_STEP_RE.findall(text)
    n = item["depth"]
    for k in range(1, n + 1):
        truth = item["steps"][k - 1]
        if k > len(steps):
            return k, "format", "truncated" if truncated else "missing"
        _, left, op, arg, res = steps[k - 1]
        left, arg, res = int(left), int(arg), int(res)
        if left != truth["prev"]:
            return k, "carry", "wrong_left_operand"
        op = OP_NAME[op]
        if (op, arg) != (truth["op"], truth["arg"]):
            if k < n and (op, arg) == (item["steps"][k]["op"], item["steps"][k]["arg"]):
                return k, "instruction", "skipped_ahead"
            return k, "instruction", "wrong_instruction"
        if res != apply_arith(op, left, arg):
            return k, "execution", "arithmetic_slip"
    return None, None, None


def _first_error_boxes(item: dict, text: str, truncated: bool):
    lines = [body for _, body in STEP_LINE_RE.findall(text)]
    n = item["depth"]
    prev = item["start"]
    pairs = [(a, b) for i, a in enumerate(BOXES) for b in BOXES[i + 1:]]
    for k in range(1, n + 1):
        step = item["steps"][k - 1]
        truth, pair = step["state"], set(step["swap"])
        nxt = set(item["steps"][k]["swap"]) if k < n else None
        if k > len(lines):
            return k, "format", "truncated" if truncated else "missing"
        line = lines[k - 1]
        m = SWAP_RE.search(line)
        said = {m.group(1).upper(), m.group(2).upper()} if m else None
        if said is not None and said != pair:
            return k, "instruction", "skipped_ahead" if said == nxt else "wrong_pair"
        state = parse_state(line[m.end():] if m else line)
        if state == truth:
            prev = truth
            continue
        if set(state) != set(BOXES):
            return k, "format", "malformed"
        if sorted(state.values()) != sorted(truth.values()):
            return k, "execution", "item_duplicated_or_lost"
        if state == prev:
            return k, "execution", "no_change"
        other = next((p for p in pairs if state == apply_swap(prev, p)), None)
        if other is not None:
            if said is None:  # pair not restated: it most likely followed the wrong instruction
                return k, "instruction", "skipped_ahead" if set(other) == nxt else "wrong_pair"
            return k, "execution", "wrong_pair_applied"
        return k, "carry", "other_boxes_changed"
    return None, None, None


def _last_step_answer(item: dict, text: str):
    """Fallback for step-by-step answers that end without an "Answer:" line: the last step's result."""
    if item["family"] == "arith":
        steps = ARITH_STEP_RE.findall(text)
        return int(steps[-1][4]) if steps else None
    lines = [body for _, body in STEP_LINE_RE.findall(text)]
    for line in reversed(lines):
        m = SWAP_RE.search(line)
        state = parse_state(line[m.end():] if m else line)
        if item["query"] in state:
            return state[item["query"]]
    return None


def grade(item: dict, text: str, fmt: str, truncated: bool = False) -> dict:
    """Grade one response. Returns final-answer correctness and, for ``cot``, the first error.

    ``answered`` records whether an explicit "Answer:" line was given. A step-by-step answer that
    stops without one (and was not truncated) is scored on its last step's result instead, so a
    formatting slip after a correct chain is not counted as a reasoning error.
    """
    if item["family"] == "arith":
        pred = parse_arith_answer(text)
    else:
        pred = parse_boxes_answer(text)
    answered = pred is not None
    if pred is None and fmt == "cot" and not truncated:
        pred = _last_step_answer(item, text)
    out = {
        "pred": pred,
        "correct": pred == item["answer"],
        "answered": answered,
        "showed_work": bool(STEP_LINE_RE.search(text)) or ("=" in text and item["family"] == "arith"),
    }
    if fmt != "cot":
        return out
    finder = _first_error_arith if item["family"] == "arith" else _first_error_boxes
    k, etype, detail = finder(item, text, truncated)
    if k is None and not out["correct"]:
        etype, detail = "final", "no_answer" if pred is None else "wrong_final_answer"
    out.update(
        first_error=k,
        error_type=etype,
        error_detail=detail,
        chain_ok=k is None,
    )
    return out
