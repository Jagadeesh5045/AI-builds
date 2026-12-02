"""Tests for subquadratic.py. Plain runner: python3 test_subquadratic.py"""
import math

import subquadratic as sq


def test_cosine_basics():
    a = (1.0, 0.0, 0.0)
    assert abs(sq.cosine(a, a) - 1.0) < 1e-9
    assert abs(sq.cosine(a, (0.0, 1.0, 0.0))) < 1e-9


def test_document_structure():
    doc = sq.build_document(4096, 20, seed=7)
    assert doc.n_tokens == 4096
    assert doc.n_blocks == 4096 // sq.BLOCK
    assert doc.n_supers == math.ceil(doc.n_blocks / sq.SUPER)
    assert len(doc.needles) == 20
    for pos, val in doc.needles.items():
        assert doc.values[pos] == val
        assert doc.block_of[pos] == pos // sq.BLOCK


def test_document_deterministic():
    d1 = sq.build_document(2048, 8, seed=3)
    d2 = sq.build_document(2048, 8, seed=3)
    assert d1.tokens == d2.tokens and d1.needles == d2.needles


def test_dense_finds_planted_needle_small():
    doc = sq.build_document(1024, 4, seed=5)
    pos, want = next(iter(doc.needles.items()))
    r = sq.dense_retrieve(doc, doc.tokens[pos])
    assert r.value == want
    assert r.comparisons == 1024  # dense always scans everything


def test_dense_comparisons_scale_linearly_per_query():
    for n in (2048, 4096):
        doc = sq.build_document(n, 4, seed=5)
        pos = next(iter(doc.needles))
        assert sq.dense_retrieve(doc, doc.tokens[pos]).comparisons == n


def test_block_routing_cheaper_than_dense():
    doc = sq.build_document(16384, 20, seed=7)
    pos = next(iter(doc.needles))
    r = sq.block_retrieve(doc, doc.tokens[pos], top_blocks=4)
    assert r.comparisons < doc.n_tokens // 10


def test_block_routing_recall_at_k4():
    exp = sq.run_experiment()
    rows = {row["n"]: row for row in exp["lengths"]}
    assert rows[4096]["block"][4]["recall"] == 1.0
    assert rows[16384]["block"][4]["recall"] == 1.0
    assert rows[65536]["block"][4]["recall"] >= 0.9


def test_two_level_dilution_failure_is_real():
    # The honest negative result: mean-pooled superblock summaries lose the
    # needle at 65k tokens while flat block routing keeps it.
    exp = sq.run_experiment()
    row = {r["n"]: r for r in exp["lengths"]}[65536]
    assert row["two_level_k4"]["recall"] <= 0.5
    assert row["two_level_k4"]["recall"] < row["block"][4]["recall"]
    assert row["two_level_k4"]["comparisons_per_query"] < row["block"][4]["comparisons_per_query"]


def test_wider_routing_never_hurts_block_recall():
    exp = sq.run_experiment()
    for row in exp["lengths"]:
        assert row["block"][8]["recall"] >= row["block"][1]["recall"]


def test_attention_pairs_arithmetic():
    assert sq.dense_attention_pairs(1000) == 1_000_000
    assert sq.routed_attention_pairs_per_token() == sq.WINDOW + 4 * sq.BLOCK
    d, r = sq.full_sequence_pairs(4_000_000)
    assert d == 16_000_000_000_000
    assert r < d // 1000  # >1000x fewer at Savant's 4M length


def test_routed_advantage_grows_with_length():
    ratios = []
    for n in (100_000, 1_000_000, 4_000_000):
        d, r = sq.full_sequence_pairs(n)
        ratios.append(d / r)
    assert ratios[0] < ratios[1] < ratios[2]


def test_savant_pricing():
    # Article check: a full uncached 4M-token input costs about $0.40.
    assert abs(sq.savant_cost(4_000_000, 0) - 0.40) < 1e-9
    assert abs(sq.savant_cost(1_000_000, 1_000_000) - 0.60) < 1e-9
    # Cached input is 10x cheaper than uncached input per token.
    assert sq.savant_cost(1_000_000, 0, cached_tokens=1_000_000) < \
        sq.savant_cost(1_000_000, 0) / 9


def test_no_needle_value_leaks_into_nonkey_tokens():
    doc = sq.build_document(2048, 8, seed=11)
    for i, v in enumerate(doc.values):
        if v is not None:
            assert i in doc.needles


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(fns)}/{len(fns)} tests passing")
