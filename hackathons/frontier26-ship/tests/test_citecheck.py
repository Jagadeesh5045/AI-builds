import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from citecheck.index import TfidfIndex
from citecheck.text import extract_citations, split_sentences, strip_citations, tokenize
from citecheck.verify import summarise, verify_answer

SOURCES = [
    "The central library opens at 9 am and closes at 8 pm on weekdays.",
    "Members may borrow up to twelve books at a time for three weeks.",
    "The weekly coding club for teenagers meets on Thursday evenings.",
]


class TextTests(unittest.TestCase):
    def test_tokenize_removes_stopwords_and_punctuation(self):
        self.assertEqual(tokenize("The Library, opens!"), ["library", "opens"])

    def test_split_sentences(self):
        self.assertEqual(
            split_sentences("One claim here. Another claim follows."),
            ["One claim here.", "Another claim follows."],
        )

    def test_citations(self):
        self.assertEqual(extract_citations("Borrowing rules apply [2]."), [2])
        self.assertEqual(strip_citations("Borrowing rules apply [2]."), "Borrowing rules apply .")


class IndexTests(unittest.TestCase):
    def test_identical_text_scores_highest_against_itself(self):
        index = TfidfIndex(SOURCES)
        scores = index.score(SOURCES[0])
        self.assertEqual(max(range(len(scores)), key=lambda i: scores[i]), 0)
        self.assertGreater(scores[0], 0.9)

    def test_unrelated_text_scores_low_everywhere(self):
        index = TfidfIndex(SOURCES)
        scores = index.score("Quantum entanglement experiments require cryogenic vacuum chambers.")
        self.assertTrue(all(s < 0.15 for s in scores))


class VerifyTests(unittest.TestCase):
    def test_verbatim_claim_is_supported(self):
        results = verify_answer("Members may borrow up to twelve books at a time for three weeks [2].", SOURCES)
        self.assertEqual(results[0].verdict, "supported")
        self.assertEqual(results[0].best_source, 2)
        self.assertFalse(results[0].citation_mismatch)

    def test_fabricated_claim_is_unsupported(self):
        results = verify_answer("The library offers free scuba diving lessons every Sunday.", SOURCES)
        self.assertEqual(results[0].verdict, "unsupported")

    def test_wrong_citation_is_flagged_as_mismatch(self):
        # The claim matches source 2 but cites source 3, which does not support it.
        results = verify_answer("Members may borrow up to twelve books at a time for three weeks [3].", SOURCES)
        self.assertTrue(results[0].citation_mismatch)

    def test_summarise_counts(self):
        results = verify_answer(
            "Members may borrow up to twelve books at a time for three weeks. "
            "The library offers free scuba diving lessons every Sunday.",
            SOURCES,
        )
        counts = summarise(results)
        self.assertEqual(counts["supported"], 1)
        self.assertEqual(counts["unsupported"], 1)


class DemoDataTests(unittest.TestCase):
    def test_demo_labels_match_predictions(self):
        data = json.loads(
            (Path(__file__).resolve().parent.parent / "data" / "demo.json").read_text(encoding="utf-8")
        )
        for answer in data["answers"]:
            results = verify_answer(answer["text"], data["sources"])
            self.assertEqual(len(results), len(answer["labels"]))
            for result, label in zip(results, answer["labels"]):
                predicted = "supported" if result.verdict in ("supported", "weak") else "unsupported"
                self.assertEqual(predicted, label, msg=result.claim)


if __name__ == "__main__":
    unittest.main()
