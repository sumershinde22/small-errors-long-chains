"""Depth-controlled synthetic tasks.

Both families keep every step equally hard, so the number of steps N is the only thing
that changes between depth levels.

* ``arith``: start from a two-digit number and apply N operations in order (add or subtract
  2-19, or multiply by 2 or 3). Every intermediate value stays in [1, 99].
* ``boxes``: five boxes A-E hold five distinct items. N swaps are applied in order, then the
  question asks what one box holds at the end.

Items are generated from string seeds, so the same (family, depth, index) always gives the
same item on any machine.
"""
from __future__ import annotations

import random

DEPTHS = (1, 2, 4, 8, 12, 16)
N_ITEMS = 200
FAMILIES = ("arith", "boxes")
SEED_TAG = "qdepth-v1"

BOXES = ("A", "B", "C", "D", "E")
# No item starts with a box letter (A-E), so "C=cup" style confusions cannot happen.
ITEM_POOL = ("fork", "hat", "key", "lamp", "mug", "pen", "ring", "sock", "toy", "vase")


def _rng(family: str, depth: int, idx: int) -> random.Random:
    return random.Random(f"{SEED_TAG}:{family}:{depth}:{idx}")


def apply_arith(op: str, prev: int, arg: int) -> int:
    if op == "add":
        return prev + arg
    if op == "sub":
        return prev - arg
    if op == "mul":
        return prev * arg
    raise ValueError(op)


def make_arith(depth: int, idx: int) -> dict:
    rng = _rng("arith", depth, idx)
    x = rng.randint(10, 60)
    start = x
    steps = []
    for _ in range(depth):
        options = {
            "add": [a for a in range(2, 20) if x + a <= 99],
            "sub": [a for a in range(2, 20) if x - a >= 1],
            "mul": [m for m in (2, 3) if x * m <= 99],
        }
        kind = rng.choice([k for k, v in options.items() if v])
        arg = rng.choice(options[kind])
        prev, x = x, apply_arith(kind, x, arg)
        steps.append({"op": kind, "arg": arg, "prev": prev, "value": x})
    return {
        "id": f"arith-{depth:02d}-{idx:03d}",
        "family": "arith",
        "depth": depth,
        "start": start,
        "steps": steps,
        "answer": x,
    }


def apply_swap(state: dict, pair) -> dict:
    a, b = pair
    new = dict(state)
    new[a], new[b] = state[b], state[a]
    return new


def make_boxes(depth: int, idx: int) -> dict:
    rng = _rng("boxes", depth, idx)
    state = dict(zip(BOXES, rng.sample(ITEM_POOL, len(BOXES))))
    start = dict(state)
    pairs = [(a, b) for i, a in enumerate(BOXES) for b in BOXES[i + 1:]]
    steps, last = [], None
    for _ in range(depth):
        pair = rng.choice([p for p in pairs if p != last])  # no immediate undo
        state = apply_swap(state, pair)
        steps.append({"swap": list(pair), "state": dict(state)})
        last = pair
    query = rng.choice(BOXES)
    return {
        "id": f"boxes-{depth:02d}-{idx:03d}",
        "family": "boxes",
        "depth": depth,
        "start": start,
        "steps": steps,
        "query": query,
        "answer": state[query],
    }


MAKERS = {"arith": make_arith, "boxes": make_boxes}


def make_item(family: str, depth: int, idx: int) -> dict:
    return MAKERS[family](depth, idx)


def make_all(families=FAMILIES, depths=DEPTHS, n_items=N_ITEMS) -> list[dict]:
    return [make_item(f, d, i) for f in families for d in depths for i in range(n_items)]
