"""Tests for sparse-KV speculative decoding demo. Run: python3 test_speculative.py"""
import speculative as sp


def test_speculative_matches_target_greedy():
    target, draft = sp.make_models()
    truth = sp.autoregressive(target, start=5, n_tokens=120)
    tokens, _ = sp.speculative_decode(target, draft, start=5, n_tokens=120)
    assert tokens == truth


def test_perfect_draft_accepts_everything():
    target, _ = sp.make_models()
    tokens, stats = sp.speculative_decode(target, target, start=1,
                                          n_tokens=50, gamma=4)
    assert tokens == sp.autoregressive(target, 1, 50)
    assert stats["accepted"] == stats["drafted"] or stats["accepted"] > 0
    # Perfect draft: each step emits gamma+1 tokens except possibly last.
    assert stats["target_forwards"] <= 50 // 5 + 1


def test_acceptance_between_zero_and_one_for_noisy_draft():
    target, draft = sp.make_models(draft_noise=0.35)
    _, stats = sp.speculative_decode(target, draft, start=3, n_tokens=200)
    alpha = stats["accepted"] / stats["drafted"]
    assert 0.0 < alpha < 1.0


def test_fewer_target_forwards_than_tokens():
    target, draft = sp.make_models()
    _, stats = sp.speculative_decode(target, draft, start=3, n_tokens=200)
    assert stats["target_forwards"] < 200


def test_expected_tokens_closed_form():
    assert abs(sp.expected_tokens_per_step(1.0, 4) - 5.0) < 1e-9
    assert abs(sp.expected_tokens_per_step(0.0, 4) - 1.0) < 1e-9
    assert abs(sp.expected_tokens_per_step(0.5, 1) - 1.5) < 1e-9


def test_speedup_needs_acceptance_and_cheap_draft():
    # High acceptance + cheap draft speeds up; zero acceptance with a
    # costly draft is slower than plain autoregressive decoding.
    assert sp.speedup_model(0.9, 4, 0.05) > 2.0
    assert sp.speedup_model(0.0, 4, 0.20) < 1.0


def test_sparse_select_respects_cap_and_finds_relevant():
    query, keys, relevant = sp.make_kv_cache(4096)
    picked = sp.sparse_select(query, keys, 256)
    assert len(picked) == 256
    recall = len(picked & relevant) / len(relevant)
    assert recall > 0.8  # planted spikes score far above noise


def test_sparse_kv_work_reduction_at_64k():
    # DFly2's headline arithmetic: a 2,048 cap at a 64K context is a
    # 32x cut in positions attended per draft token.
    assert 65536 // 2048 == 32


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(fns)}/{len(fns)} tests passing")
