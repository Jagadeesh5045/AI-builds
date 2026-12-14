"""Frozen behaviour checks for the Nanolize miniature.

The idea taken from Nvidia's Nanolize (reported 14 Dec 2026): before an
agent rewrites a library, freeze what the original does. The rewrite is
only accepted if every frozen check still passes. Here the freeze is two
layers:

1. Golden literals: small expected outputs written down from the original
   library's documented behaviour (tokenising, chunking, top terms).
2. An equivalence battery: a fixed set of inputs run through BOTH the
   original and the rewrite, comparing results exactly (floats to 1e-12).

If a future edit changes behaviour, this file fails before anything else.
"""
import math

import nano_lib
import original_lib

DOCS = [
    "the cat sat on the mat and the cat slept",
    "dogs chase cats and dogs bark at night",
    "retrieval augmented generation grounds language models in documents",
    "a language model retrieves documents and generates grounded answers",
    "the quick brown fox jumps over the lazy dog",
    "",
    "data data data pipelines pipelines",
]

QUERIES = ["cat", "language model retrieval", "dogs bark", "zebra", "",
           "data pipelines"]

TEXTS = [
    "Data pipelines move data, and data quality checks guard the data.",
    "the the the cat cat dog",
    "",
    "One two three four five six seven eight nine ten eleven twelve",
    "RAG rag RaG retrieval Retrieval",
]


def _close(a, b):
    if isinstance(a, float) or isinstance(b, float):
        return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=1e-12)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_close(x, y) for x, y in zip(a, b))
    return a == b


def golden_checks():
    """Literal expectations, hand-verifiable from the original's contract."""
    results = []
    for lib in (original_lib, nano_lib):
        results.append(("tokenize golden", lib.tokenize("Hello, World! 42") == ["hello", "world", "42"]))
        results.append(("top_terms golden", lib.top_terms("the cat cat dog", 2) == [("cat", 2), ("dog", 1)]))
        results.append(("chunk golden", lib.chunk_text("a b c d e", size=3, overlap=1) == ["a b c", "c d e"]))
        results.append(("tf golden", lib.term_frequencies(["x", "x", "y"]) == {"x": 2 / 3, "y": 1 / 3}))
        results.append(("search empty", lib.search("zebra", DOCS) == []))
    return results


def equivalence_battery():
    results = []
    for text in TEXTS + DOCS:
        for fn in ("tokenize",):
            results.append((f"{fn} {text[:18]!r}",
                            _close(getattr(original_lib, fn)(text),
                                   getattr(nano_lib, fn)(text))))
        results.append((f"top_terms {text[:18]!r}",
                        _close(original_lib.top_terms(text),
                               nano_lib.top_terms(text))))
        for size, overlap in ((10, 2), (3, 1), (4, 0), (5, 4)):
            results.append((f"chunk {size}/{overlap} {text[:12]!r}",
                            original_lib.chunk_text(text, size, overlap) ==
                            nano_lib.chunk_text(text, size, overlap)))
    tokenised = [original_lib.remove_stopwords(original_lib.tokenize(d))
                 for d in DOCS]
    results.append(("idf equivalence",
                    _close(original_lib.inverse_document_frequencies(tokenised),
                           nano_lib.inverse_document_frequencies(tokenised))))
    for query in QUERIES:
        for k in (1, 3, 10):
            results.append((f"search {query!r} k={k}",
                            _close(original_lib.search(query, DOCS, k),
                                   nano_lib.search(query, DOCS, k))))
    return results


def run_all():
    results = golden_checks() + equivalence_battery()
    failed = [name for name, ok in results if not ok]
    return results, failed


if __name__ == "__main__":
    all_results, failed = run_all()
    print(f"frozen checks: {len(all_results) - len(failed)}/{len(all_results)} passed")
    for name in failed:
        print("FAILED:", name)
    raise SystemExit(1 if failed else 0)
