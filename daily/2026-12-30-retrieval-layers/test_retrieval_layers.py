"""Tests for the Retrieval Layers miniature. Run: python3 -m pytest -q
or plain: python3 test_retrieval_layers.py
"""

import random

from retrieval_layers import (
    exact_value_accuracy,
    multi_hop_recall,
    prefill_exact_value_accuracy,
    prefill_rag_cost,
    retrieval_layer_cost,
    slots_for_budget,
)


def test_prefill_context_grows_with_chunks():
    c = prefill_rag_cost(prompt_tokens=256, chunks=8, chunk_tokens=512,
                         corpus_chunks=1_000_000)
    assert c.context_tokens == 256 + 8 * 512
    assert c.kv_tokens == c.context_tokens
    assert c.attention_pairs == c.context_tokens ** 2
    assert c.index_scan_pairs == 1_000_000


def test_retrieval_layer_context_stays_at_prompt():
    c = retrieval_layer_cost(prompt_tokens=256, latent_slots=64,
                             corpus_chunks=1_000_000)
    assert c.context_tokens == 256
    assert c.kv_tokens == 256 + 64
    assert c.attention_pairs == 256 * 256 + 256 * 64
    assert c.index_scan_pairs == 1_000_000


def test_layer_cheaper_than_prefill_at_matched_candidates():
    # 64 latent slots vs 8 prefilled chunks: layer sees 8x the candidates
    # for far fewer attention pairs.
    prefill = prefill_rag_cost(256, 8, 512, 1_000_000)
    layer = retrieval_layer_cost(256, 64, 1_000_000)
    assert layer.attention_pairs < prefill.attention_pairs / 10
    assert layer.kv_tokens < prefill.kv_tokens / 10


def test_slots_for_budget_favours_latent_slots():
    budget = (256 + 8 * 512) ** 2
    chunks, slots = slots_for_budget(256, 512, budget)
    assert chunks == 8
    assert slots > 100 * chunks


def test_index_scan_charged_to_both():
    # No free lunch: the corpus scan appears in both totals.
    assert prefill_rag_cost(128, 4, 256, 5000).total_pairs > 5000
    assert retrieval_layer_cost(128, 16, 5000).total_pairs > 5000


def test_recall_improves_with_slots_and_crowds_at_two():
    rng = random.Random(20261230)
    recall = multi_hop_recall(rng, trials=300)
    assert recall[32] >= recall[16] >= recall[8] >= recall[2]
    # Near-duplicate distractors crowd the 2-slot case hard: a system that
    # can only afford 2 candidates rarely holds both hops.
    assert recall[2] < 0.5
    assert recall[32] > recall[2] + 0.2


def test_recall_is_deterministic_per_seed():
    a = multi_hop_recall(random.Random(42), trials=50)
    b = multi_hop_recall(random.Random(42), trials=50)
    assert a == b


def test_pooled_latent_loses_exact_detail_as_chunks_grow():
    rng = random.Random(7)
    short = exact_value_accuracy(rng, chunk_tokens=16)
    long = exact_value_accuracy(rng, chunk_tokens=1024)
    assert short > long + 0.15
    # At 1024 tokens the pooled readout is barely above 1/8 chance.
    assert long < 0.35


def test_prefill_keeps_exact_detail():
    rng = random.Random(7)
    assert prefill_exact_value_accuracy(rng) > 0.85


def test_zero_slots_layer_is_prompt_only():
    c = retrieval_layer_cost(256, 0, 1000)
    assert c.attention_pairs == 256 * 256
    assert c.kv_tokens == 256


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"ok {test.__name__}")
    print(f"{len(tests)} tests passed")
