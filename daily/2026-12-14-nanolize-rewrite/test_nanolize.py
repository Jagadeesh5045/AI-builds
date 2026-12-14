"""Tests for the Nanolize miniature. Run: python3 -m unittest -v"""
import unittest

import checks
import nano_lib
import nanolize
import original_lib


class GoldenTests(unittest.TestCase):
    def test_tokenize(self):
        for lib in (original_lib, nano_lib):
            self.assertEqual(lib.tokenize("Hello, World! 42"),
                             ["hello", "world", "42"])

    def test_chunk_reaches_end_once(self):
        words = " ".join(f"w{i}" for i in range(25))
        for lib in (original_lib, nano_lib):
            chunks = lib.chunk_text(words, size=10, overlap=2)
            self.assertEqual(len(chunks), 3)
            self.assertTrue(chunks[-1].endswith("w24"))

    def test_chunk_rejects_bad_overlap(self):
        for lib in (original_lib, nano_lib):
            with self.assertRaises(ValueError):
                lib.chunk_text("a b c", size=2, overlap=2)

    def test_search_ranks_matching_doc_first(self):
        hits = nano_lib.search("language model retrieval", checks.DOCS, k=1)
        # Docs 2 and 3 tie on score; the index tie-break puts doc 2 first.
        self.assertEqual(hits[0][0], 2)
        original_hits = original_lib.search("language model retrieval",
                                            checks.DOCS, k=1)
        self.assertEqual([h[0] for h in hits], [h[0] for h in original_hits])
        # Scores agree to 1e-12, not bit-exactly: the rewrite sums in a
        # different order, and float addition is not associative.
        for (_, nano_score), (_, orig_score) in zip(hits, original_hits):
            self.assertAlmostEqual(nano_score, orig_score, places=12)


class FrozenCheckTests(unittest.TestCase):
    def test_all_frozen_checks_pass(self):
        results, failed = checks.run_all()
        self.assertEqual(failed, [], f"failed checks: {failed}")
        self.assertGreater(len(results), 100)


class SizeTests(unittest.TestCase):
    def test_rewrite_is_smaller_on_every_metric(self):
        original = nanolize.measure("original_lib.py")
        nano = nanolize.measure("nano_lib.py")
        for key in original:
            self.assertLess(nano[key], original[key], key)

    def test_rewrite_saves_at_least_a_quarter_of_lines(self):
        original = nanolize.measure("original_lib.py")
        nano = nanolize.measure("nano_lib.py")
        reduction = 1.0 - nano["lines"] / original["lines"]
        self.assertGreaterEqual(reduction, 0.25)


if __name__ == "__main__":
    unittest.main()
