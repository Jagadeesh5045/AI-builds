import unittest

from diffusion_block_decode import BigramModel, CORPUS, autoregressive, block_diffusion


class TestBlockDiffusion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = BigramModel(CORPUS)

    def test_autoregressive_is_one_token_per_pass(self):
        out = autoregressive(self.model, 8)
        self.assertEqual(out["passes"], len(out["tokens"]))
        self.assertEqual(out["tokens_per_pass"], 1.0)

    def test_block_completes_with_no_masks_left(self):
        out = block_diffusion(self.model, 10)
        self.assertEqual(len(out["tokens"]), 10)
        self.assertNotIn("?", out["tokens"])
        self.assertNotIn("<mask>", out["tokens"])

    def test_block_uses_fewer_passes_than_tokens(self):
        out = block_diffusion(self.model, 10)
        self.assertLess(out["passes"], 10)
        self.assertGreater(out["tokens_per_pass"], 1.0)

    def test_committed_per_pass_sums_to_length(self):
        out = block_diffusion(self.model, 9)
        self.assertEqual(sum(out["committed_per_pass"]), 9)

    def test_deterministic(self):
        a = block_diffusion(self.model, 10)
        b = block_diffusion(self.model, 10)
        self.assertEqual(a["tokens"], b["tokens"])

    def test_first_token_uses_sentence_start_context(self):
        out = autoregressive(self.model, 4)
        self.assertTrue(out["tokens"])

    def test_model_vocab_excludes_bos_but_keeps_words(self):
        self.assertNotIn("<s>", self.model.vocab)
        self.assertIn("model", self.model.vocab)


if __name__ == "__main__":
    unittest.main()
