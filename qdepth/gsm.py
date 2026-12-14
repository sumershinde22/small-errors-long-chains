"""GSM-Symbolic: grade-school word problems at three difficulty levels.

Apple's GSM-Symbolic (Mirzadeh et al., 2024) turns 100 GSM8K test problems into templates
and fills them with new names and numbers. Two harder versions add clauses to the same
templates: P1 adds one, P2 adds two, so each problem needs more reasoning steps. Here that
plays the role of depth in natural language: main < P1 < P2.

Items: the 50 templates that exist in all three versions (P2 only has 50), with the same
instance numbers in each version, so the versions differ only by the added clauses.

Prompting follows the GSM-Symbolic paper: 8-shot chain of thought with the standard GSM8K
exemplars (Wei et al., 2022), greedy decoding. Each exemplar is a user turn (the question)
and an assistant turn (the worked answer ending in "The answer is N."), so the chat format
matches the synthetic tasks. Every user turn also carries a one-line format instruction: in
a pilot without it, Qwen3-1.7B ignored the exemplars' style and wrote Markdown and LaTeX with
no "The answer is" line in 12 of 12 answers. The dataset is CC BY-NC-ND 4.0, so it is downloaded at run time
from a pinned revision and question texts are never written to results.
"""
from __future__ import annotations

import json
import re

REPO = "apple/GSM-Symbolic"
REVISION = "93b5b3758d9d9841ffe81d6cd2ae2b030685b078"
VARIANTS = ("main", "p1", "p2")
MAX_TOKENS = 640  # GSM-Symbolic answers average 53-92 words; a cap well above that

EXEMPLARS = [
    ("There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are "
     "done, there will be 21 trees. How many trees did the grove workers plant today?",
     "There are 15 trees originally. Then there were 21 trees after some more were planted. So there must "
     "have been 21 - 15 = 6. The answer is 6."),
    ("If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?",
     "There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. The answer is 5."),
    ("Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in "
     "total?",
     "Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. After "
     "eating 35, they had 74 - 35 = 39. The answer is 39."),
    ("Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many "
     "lollipops did Jason give to Denny?",
     "Jason started with 20 lollipops. Then he had 12 after giving some to Denny. So he gave Denny "
     "20 - 12 = 8. The answer is 8."),
    ("Shawn has five toys. For Christmas, he got two toys each from his mom and dad. How many toys does "
     "he have now?",
     "Shawn started with 5 toys. If he got 2 toys each from his mom and dad, then that is 4 more toys. "
     "5 + 4 = 9. The answer is 9."),
    ("There were nine computers in the server room. Five more computers were installed each day, from "
     "monday to thursday. How many computers are now in the server room?",
     "There were originally 9 computers. For each of 4 days, 5 more computers were added. So 5 * 4 = 20 "
     "computers were added. 9 + 20 is 29. The answer is 29."),
    ("Michael had 58 golf balls. On tuesday, he lost 23 golf balls. On wednesday, he lost 2 more. How "
     "many golf balls did he have at the end of wednesday?",
     "Michael started with 58 golf balls. After losing 23 on tuesday, he had 58 - 23 = 35. After losing "
     "2 more, he had 35 - 2 = 33 golf balls. The answer is 33."),
    ("Olivia has $23. She bought five bagels for $3 each. How much money does she have left?",
     "Olivia had 23 dollars. 5 bagels for 3 dollars each will be 5 x 3 = 15 dollars. So she has 23 - 15 "
     "dollars left. 23 - 15 is 8. The answer is 8."),
]

INSTRUCTION = 'Solve it step by step in plain text. End with a final line "The answer is <number>."'

_NUM = r"-?\$?\s?\d[\d,]*(?:\.\d+)?"
_ANSWER_RE = re.compile(r"answer is[:\s]*\**\s*(" + _NUM + ")", re.IGNORECASE)
_BOXED_RE = re.compile(r"\\boxed\{\s*(" + _NUM + ")")
_FINAL_RE = re.compile(r"final answer[^0-9-]{0,40}(" + _NUM + ")", re.IGNORECASE)
_ANY_NUM_RE = re.compile(_NUM)


def _to_float(s: str) -> float | None:
    s = s.replace("$", "").replace(",", "").replace(" ", "")
    try:
        return float(s)
    except ValueError:
        return None


def gold_answer(answer_text: str) -> float:
    m = re.search(r"####\s*(.+?)\s*$", answer_text)
    if not m or _to_float(m.group(1)) is None:
        raise ValueError(f"no final answer in {answer_text[-60:]!r}")
    return _to_float(m.group(1))


def parse_answer(text: str) -> tuple[float | None, bool]:
    """(number, followed_format): the number after the last "answer is" (followed_format True);
    failing that, the last \\boxed{...}, then the number after the last "Final Answer", then the
    last number in the text."""
    hits = _ANSWER_RE.findall(text)
    if hits:
        return _to_float(hits[-1]), True
    for rx in (_BOXED_RE, _FINAL_RE, _ANY_NUM_RE):
        hits = rx.findall(text)
        if hits:
            return _to_float(hits[-1]), False
    return None, False


def is_correct(pred: float | None, gold: float) -> bool:
    return pred is not None and abs(pred - gold) < 1e-6 * max(1.0, abs(gold))


def reference_steps(answer_text: str) -> int:
    """Calculations in the reference solution: the number of "=" before the "####" line (at least 1).
    A per-problem depth measure; P1 and P2 add steps on average (3.5, 4.8 and 6.1 for the items used)."""
    return max(1, answer_text.split("####")[0].count("="))


def build_messages(question: str) -> list[dict]:
    msgs = []
    for q, a in EXEMPLARS:
        msgs += [{"role": "user", "content": f"{q}\n\n{INSTRUCTION}"}, {"role": "assistant", "content": a}]
    return msgs + [{"role": "user", "content": f"{question}\n\n{INSTRUCTION}"}]


def load_items(n_templates: int = 50, n_instances: int = 8) -> list[dict]:
    """Same templates and instance numbers in every variant. Item ids: <variant>-<original_id>-<instance>."""
    from huggingface_hub import hf_hub_download

    rows = {}
    for v in VARIANTS:
        path = hf_hub_download(REPO, f"{v}/test.jsonl", repo_type="dataset", revision=REVISION)
        rows[v] = [json.loads(line) for line in open(path)]
    shared = set.intersection(*({r["original_id"] for r in rows[v]} for v in VARIANTS))
    templates = sorted(shared, key=int)[:n_templates]
    keep = set(templates)
    items = []
    for v in VARIANTS:
        for r in rows[v]:
            if r["original_id"] in keep and int(r["instance"]) < n_instances:
                items.append({"id": f"{v}-{r['original_id']}-{int(r['instance'])}", "variant": v,
                              "template": r["original_id"], "instance": int(r["instance"]),
                              "question": r["question"], "gold": gold_answer(r["answer"]),
                              "ref_steps": reference_steps(r["answer"])})
    items.sort(key=lambda it: (VARIANTS.index(it["variant"]), int(it["template"]), it["instance"]))
    return items
