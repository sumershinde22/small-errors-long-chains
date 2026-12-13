"""Unit tests for task generation, prompts and grading. Run: python -m unittest -v"""
import unittest

from qdepth.grading import grade
from qdepth.prompts import DEMOS, build_messages, reference_answer, state_str
from qdepth.tasks import BOXES, DEPTHS, ITEM_POOL, make_all, make_item


class TestTasks(unittest.TestCase):
    def test_deterministic(self):
        for fam in ("arith", "boxes"):
            self.assertEqual(make_item(fam, 8, 17), make_item(fam, 8, 17))
            self.assertNotEqual(make_item(fam, 8, 17), make_item(fam, 8, 18))

    def test_counts_and_ids(self):
        items = make_all(n_items=20)
        self.assertEqual(len(items), 2 * len(DEPTHS) * 20)
        self.assertEqual(len({it["id"] for it in items}), len(items))

    def test_arith_bounds(self):
        for d in DEPTHS:
            for i in range(200):
                it = make_item("arith", d, i)
                self.assertEqual(len(it["steps"]), d)
                x = it["start"]
                for s in it["steps"]:
                    self.assertEqual(s["prev"], x)
                    self.assertTrue(1 <= s["value"] <= 99)
                    if s["op"] in ("add", "sub"):
                        self.assertTrue(2 <= s["arg"] <= 19)
                    else:
                        self.assertIn(s["arg"], (2, 3))
                    x = s["value"]
                self.assertEqual(it["answer"], x)

    def test_boxes_valid(self):
        for d in DEPTHS:
            for i in range(200):
                it = make_item("boxes", d, i)
                prev_pair = None
                for s in it["steps"]:
                    self.assertEqual(sorted(s["state"].values()), sorted(it["start"].values()))
                    self.assertNotEqual(tuple(s["swap"]), prev_pair)
                    prev_pair = tuple(s["swap"])
                self.assertEqual(it["answer"], it["steps"][-1]["state"][it["query"]])
                self.assertTrue(set(it["start"].values()) <= set(ITEM_POOL))


class TestGrading(unittest.TestCase):
    def test_perfect_answers(self):
        for it in make_all(n_items=30):
            for fmt in ("cot", "direct"):
                g = grade(it, reference_answer(it, fmt), fmt)
                self.assertTrue(g["correct"], (it["id"], fmt))
                if fmt == "cot":
                    self.assertTrue(g["chain_ok"])
                    self.assertIsNone(g["error_type"])

    def test_demos_consistent(self):
        for demo in DEMOS.values():
            g = grade(demo, reference_answer(demo, "cot"), "cot")
            self.assertTrue(g["correct"] and g["chain_ok"])

    def _arith_lines(self, it):
        return reference_answer(it, "cot").splitlines()

    def test_arith_execution_error(self):
        it = make_item("arith", 8, 3)
        lines = self._arith_lines(it)
        s = it["steps"][2]
        lines[2] = f"Step 3: {s['prev']} {'+' if s['op']=='add' else '-' if s['op']=='sub' else '*'} {s['arg']} = {s['value'] + 1}"
        g = grade(it, "\n".join(lines), "cot")
        self.assertEqual((g["first_error"], g["error_type"]), (3, "execution"))

    def test_arith_carry_error(self):
        it = make_item("arith", 8, 4)
        lines = self._arith_lines(it)
        s = it["steps"][1]
        sym = {"add": "+", "sub": "-", "mul": "*"}[s["op"]]
        lines[1] = f"Step 2: {s['prev'] + 2} {sym} {s['arg']} = 0"
        g = grade(it, "\n".join(lines), "cot")
        self.assertEqual((g["first_error"], g["error_type"]), (2, "carry"))

    def test_arith_skip_ahead(self):
        it = make_item("arith", 8, 5)
        s2, s3 = it["steps"][1], it["steps"][2]
        lines = self._arith_lines(it)
        if (s2["op"], s2["arg"]) == (s3["op"], s3["arg"]):
            self.skipTest("identical consecutive instructions")
        sym = {"add": "+", "sub": "-", "mul": "*"}[s3["op"]]
        lines[1] = f"Step 2: {s2['prev']} {sym} {s3['arg']} = 0"
        g = grade(it, "\n".join(lines), "cot")
        self.assertEqual((g["first_error"], g["error_type"], g["error_detail"]), (2, "instruction", "skipped_ahead"))

    def test_arith_truncated(self):
        it = make_item("arith", 8, 6)
        text = "\n".join(self._arith_lines(it)[:2])
        g = grade(it, text, "cot", truncated=True)
        self.assertEqual((g["first_error"], g["error_type"], g["error_detail"]), (3, "format", "truncated"))
        self.assertFalse(g["correct"])

    def test_missing_answer_line_uses_last_step(self):
        for fam in ("arith", "boxes"):
            it = make_item(fam, 8, 9)
            lines = reference_answer(it, "cot").splitlines()[:-1]  # drop "Answer: ..."
            g = grade(it, "\n".join(lines), "cot")
            self.assertTrue(g["correct"] and g["chain_ok"], fam)
            self.assertFalse(g["answered"])
            self.assertFalse(grade(it, "\n".join(lines), "cot", truncated=True)["correct"])

    def test_wrong_final_only(self):
        it = make_item("arith", 4, 7)
        lines = self._arith_lines(it)
        lines[-1] = f"Answer: {it['answer'] + 3}"
        g = grade(it, "\n".join(lines), "cot")
        self.assertTrue(g["chain_ok"])
        self.assertEqual(g["error_type"], "final")

    def _boxes_lines(self, it):
        return reference_answer(it, "cot").splitlines()

    def test_boxes_duplicate(self):
        it = make_item("boxes", 8, 3)
        st = dict(it["steps"][1]["state"])
        st["A"] = st["B"]  # duplicate an item
        lines = self._boxes_lines(it)
        lines[1] = f"Step 2: {state_str(st)}"
        g = grade(it, "\n".join(lines), "cot")
        self.assertEqual((g["first_error"], g["error_type"]), (2, "execution"))

    def test_boxes_no_change(self):
        it = make_item("boxes", 8, 4)
        lines = self._boxes_lines(it)
        a, b = it["steps"][1]["swap"]
        lines[1] = f"Step 2: swap {a} and {b} -> {state_str(it['steps'][0]['state'])}"
        g = grade(it, "\n".join(lines), "cot")
        self.assertEqual((g["first_error"], g["error_type"], g["error_detail"]), (2, "execution", "no_change"))

    def test_boxes_restated_wrong_pair(self):
        it = make_item("boxes", 8, 6)
        lines = self._boxes_lines(it)
        a, b = it["steps"][2]["swap"]  # restates instruction 3 at step 2
        if set(it["steps"][1]["swap"]) == {a, b}:
            self.skipTest("identical consecutive swaps")
        lines[1] = f"Step 2: swap {a} and {b} -> {state_str(it['steps'][1]['state'])}"
        g = grade(it, "\n".join(lines), "cot")
        self.assertEqual((g["first_error"], g["error_type"], g["error_detail"]), (2, "instruction", "skipped_ahead"))

    def test_boxes_right_pair_wrong_boxes(self):
        it = make_item("boxes", 8, 7)
        prev = it["steps"][0]["state"]
        a, b = it["steps"][1]["swap"]
        other = next((x, y) for i, x in enumerate(BOXES) for y in BOXES[i + 1:] if {x, y} != {a, b})
        st = dict(prev)
        st[other[0]], st[other[1]] = prev[other[1]], prev[other[0]]
        lines = self._boxes_lines(it)
        lines[1] = f"Step 2: swap {a} and {b} -> {state_str(st)}"
        g = grade(it, "\n".join(lines), "cot")
        self.assertEqual((g["first_error"], g["error_type"], g["error_detail"]), (2, "execution", "wrong_pair_applied"))

    def test_boxes_state_without_arrow(self):
        it = make_item("boxes", 2, 3)
        a, b = it["steps"][0]["swap"]
        text = "\n".join([f"Step 1: swap {a} and {b}: {state_str(it['steps'][0]['state'])}",
                          f"Step 2: {state_str(it['steps'][1]['state'])}", f"Answer: {it['answer']}"])
        g = grade(it, text, "cot")
        self.assertTrue(g["chain_ok"] and g["correct"])

    def test_boxes_wrong_pair(self):
        it = make_item("boxes", 8, 5)
        prev = it["steps"][0]["state"]
        used = {tuple(it["steps"][1]["swap"]), tuple(it["steps"][2]["swap"])}
        pair = next((a, b) for i, a in enumerate(BOXES) for b in BOXES[i + 1:] if (a, b) not in used)
        st = dict(prev)
        st[pair[0]], st[pair[1]] = prev[pair[1]], prev[pair[0]]
        lines = self._boxes_lines(it)
        lines[1] = f"Step 2: {state_str(st)}"
        g = grade(it, "\n".join(lines), "cot")
        self.assertEqual((g["first_error"], g["error_type"], g["error_detail"]), (2, "instruction", "wrong_pair"))

    def test_boxes_answer_parsing(self):
        it = make_item("boxes", 2, 0)
        self.assertTrue(grade(it, f"Answer: the {it['answer']}.", "direct")["correct"])
        self.assertTrue(grade(it, f"**Answer:** {it['answer'].upper()}", "direct")["correct"])
        self.assertFalse(grade(it, "I think box C.", "direct")["answered"])

    def test_messages_shape(self):
        it = make_item("boxes", 4, 0)
        msgs = build_messages(it, "cot")
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant", "user"])
        self.assertIn("Question: which item is in box", msgs[-1]["content"])
        self.assertIn("4 lines in total", msgs[-1]["content"])
        self.assertIn("3 lines in total", msgs[0]["content"])
        direct = build_messages(it, "direct")
        self.assertEqual([m["role"] for m in direct], ["user", "assistant", "user"])
        self.assertEqual(direct[1]["content"], "Answer: sock")
        self.assertIn("Do not show any work", direct[-1]["content"])


if __name__ == "__main__":
    unittest.main()
