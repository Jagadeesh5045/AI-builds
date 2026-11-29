# Sparse-KV speculative decoding (DFly2-style), in miniature

**Trending:** on 28 Nov 2026 Tencent's Hunyuan infrastructure team open-sourced DFly2, a 0.85B-parameter speculative-decoding drafter that reuses the target model's sparse KV cache: each draft token attends to at most 2,048 positions of the target cache, instead of the drafter building and scanning its own full cache. Tencent's reported figures (theirs, not measured here): up to 4.2x generation speedup on long-context and agentic work, and up to 81% more throughput on DeepSeek-V4.1-Flash at a 64K SWE context, released in AngelSpec v0.2.0 with weights on Hugging Face.

## What this demo shows

`speculative.py` (stdlib only) isolates the two ideas:

1. **Speculative decoding.** A cheap draft model proposes gamma tokens, the expensive target verifies them in one parallel forward pass. The toy models are seeded bigram transition tables over a 32-token vocabulary: a sharp target, and a noised, smoothed draft. Under greedy verification the speculative output is *exactly* the target model's own greedy output (asserted in the tests): speculation changes cost, never the result.
2. **Sparse KV reuse.** A synthetic KV cache with planted relevant positions: the drafter selects the top-cap positions by query-key dot product instead of attending to the whole cache.

## Measured results (this code, seed 7)

- 200 tokens generated, identical to target-only greedy decoding
- 67 target forwards instead of 200 (2.99 tokens per target forward)
- Draft acceptance rate 0.504 at gamma 4
- Modelled speedup: 1.62x if a draft forward costs 0.05x a target forward, 1.08x at 0.20x, and below 1.0x (slower than plain decoding) when acceptance collapses and the draft is costly
- Sparse KV at a 64K context: attending to 2,048 of 65,536 positions is 32x less KV work per draft token, with relevant-position recall 1.000 on the synthetic cache (planted spikes are easy to find; real caches are messier)

## One honest nuance

The textbook expected-tokens formula assumes each drafted token is accepted independently with probability alpha. At alpha 0.504 and gamma 4 that predicts 1.95 tokens per step, but the demo measures 2.99. Acceptance here is state-dependent, not independent: in a deterministic bigram world, once the draft is on the target's preferred path it tends to stay on it for several tokens. Real LLM acceptance is also correlated along a sequence, which is one reason production speedups can beat the naive formula, and why a single average alpha is a weak planning number.

## Run it

```bash
python3 speculative.py
python3 test_speculative.py   # 8/8 tests
```

## Why it matters

At long contexts the drafter itself becomes the bottleneck: a draft model attending to a full 64K cache pays near-target attention costs 4 or 5 times per verification step. Reusing the target's cache sparsely is what keeps the draft cheap exactly where speculative decoding is most valuable, in long-context and agentic workloads with many sequential tokens.
