"""Tests for the M3 checks: GSM-Symbolic parsing and prompts, and the llama.cpp runner's token ids.
Run: python -m unittest -v tests.test_checks (no network needed if the Qwen3-1.7B tokenizer is cached)."""
import sys
import unittest
from pathlib import Path

from qdepth import gsm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


class TestGSMParsing(unittest.TestCase):
    def test_answer_line(self):
        self.assertEqual(gsm.parse_answer("5 + 4 = 9. The answer is 9."), (9.0, True))
        self.assertEqual(gsm.parse_answer("The answer is $1,250.50."), (1250.5, True))
        self.assertEqual(gsm.parse_answer("The answer is: **42**"), (42.0, True))
        self.assertEqual(gsm.parse_answer("The answer is -3."), (-3.0, True))

    def test_last_answer_line_wins(self):
        self.assertEqual(gsm.parse_answer("The answer is 4. Wait, recheck. The answer is 5."), (5.0, True))

    def test_fallbacks(self):
        self.assertEqual(gsm.parse_answer(r"so $$ \boxed{605} $$ ounces"), (605.0, False))
        self.assertEqual(gsm.parse_answer("### Final Answer: **$1333.20**"), (1333.2, False))
        self.assertEqual(gsm.parse_answer("2 boxes, so she keeps 52 plants"), (52.0, False))
        self.assertEqual(gsm.parse_answer("no numbers here"), (None, False))

    def test_gold_and_correct(self):
        self.assertEqual(gsm.gold_answer("First... = 504 inches.\n#### 1,250"), 1250.0)
        self.assertTrue(gsm.is_correct(1250.0, 1250.0))
        self.assertFalse(gsm.is_correct(1249.0, 1250.0))
        self.assertFalse(gsm.is_correct(None, 3.0))
        with self.assertRaises(ValueError):
            gsm.gold_answer("no final line")


class TestGSMPrompts(unittest.TestCase):
    def test_exemplars_end_in_their_answer(self):
        self.assertEqual(len(gsm.EXEMPLARS), 8)
        for _, a in gsm.EXEMPLARS:
            final = gsm.parse_answer(a)
            self.assertTrue(final[1])
            self.assertIn(str(int(final[0])), a.split("The answer is")[0])  # the answer was computed above it

    def test_messages(self):
        msgs = gsm.build_messages("How many?")
        self.assertEqual(len(msgs), 17)
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant"] * 8 + ["user"])
        self.assertTrue(all(m["content"].endswith(gsm.INSTRUCTION) for m in msgs if m["role"] == "user"))
        self.assertTrue(msgs[-1]["content"].startswith("How many?"))


class TestLlamaCppTokens(unittest.TestCase):
    """run_llamacpp.py sends token ids it builds with transformers; they must equal the MLX pipeline's."""

    @classmethod
    def setUpClass(cls):
        try:
            from huggingface_hub import snapshot_download
            from mlx_lm.tokenizer_utils import load as load_tokenizer

            import run_llamacpp as RL
        except ImportError as e:
            raise unittest.SkipTest(f"needs MLX and transformers: {e}")
        repo, rev = RL.MODELS["1.7B"]
        try:
            path = Path(snapshot_download(repo, revision=rev, local_files_only=True))
        except Exception as e:
            raise unittest.SkipTest(f"Qwen3-1.7B not cached: {e}")
        cls.mlx_tok = load_tokenizer(path)
        cls.encode = staticmethod(RL.encoder("1.7B"))

    def test_same_ids(self):
        from qdepth.models import encode_chat
        from qdepth.prompts import build_messages
        from qdepth.tasks import make_item

        for fam in ("arith", "boxes"):
            for fmt in ("cot", "direct"):
                for d in (1, 16):
                    msgs = build_messages(make_item(fam, d, 3), fmt)
                    self.assertEqual(self.encode(msgs), encode_chat(self.mlx_tok, msgs))


if __name__ == "__main__":
    unittest.main()
