"""Retrieval Layers miniature: latent lookup vs prefill RAG.

Trending source (30 Dec 2026): Agrawal et al., "Retrieval Layers: Fast
End-to-End Retrieval with Sparse Attention", arXiv:2612.44477. The paper
inserts end-to-end learnable sparse cross-attention layers into a language
model so it looks up external text in latent space instead of prefilling
retrieved text into the context. The authors report (their figures, not
reproduced here) higher multi-hop QA accuracy than vanilla and post-trained
RAG, over 3x lower time to first token, and needle retrieval extended to
32M tokens, using a Qwen3-4B backbone (ReLay-LM).

This stdlib-only miniature isolates the mechanism with synthetic data:

1. Cost accounting. Vanilla RAG pays prefill self-attention over
   prompt + k retrieved chunks, and its KV cache grows by every retrieved
   token. A retrieval layer keeps the context at prompt length and pays a
   sparse cross-attention over m latent slots, plus an index scan over the
   corpus. The index scan is charged openly, not hidden.

2. Multi-hop recall. A question needs two fact chunks. Both systems use the
   same scorer, so recall differences come only from how many slots each
   system can afford: prefill slots are expensive (whole chunks), latent
   slots are cheap, so the layer can look at more candidates for the same
   attention budget. Near-duplicate distractors crowd small slot counts.

3. Honest failure mode. A pooled latent vector dilutes token-level detail:
   an exact value buried in a long chunk carries signal ~1/sqrt(chunk_len)
   in the pooled slot, while prefilled text keeps every token. The
   miniature models that dilution directly, so long chunks hurt exact-value
   readout through the latent path even when chunk-level recall is perfect.
   Real retrieval layers attend over token latents sparsely rather than one
   pooled vector per chunk; the point here is the pressure that pooling or
   aggressive compression puts on fine detail.

No model weights, no network, deterministic seeds.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


# --------------------------------------------------------------------------
# Cost model
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Cost:
    """Attention-pair and cache accounting for one query."""

    context_tokens: int        # tokens resident in the main context
    attention_pairs: int       # query-key pairs computed before generation
    index_scan_pairs: int      # corpus scoring pairs (charged to both)
    kv_tokens: int             # tokens held in KV cache after lookup

    @property
    def total_pairs(self) -> int:
        return self.attention_pairs + self.index_scan_pairs


def prefill_rag_cost(prompt_tokens: int, chunks: int, chunk_tokens: int,
                     corpus_chunks: int) -> Cost:
    """Vanilla RAG: retrieve k chunks, prefill all their text.

    Prefill self-attention is quadratic in the full context. The external
    retriever still scans the corpus index, so that cost is charged here too.
    """
    context = prompt_tokens + chunks * chunk_tokens
    return Cost(
        context_tokens=context,
        attention_pairs=context * context,
        index_scan_pairs=corpus_chunks,  # one score per chunk in the index
        kv_tokens=context,
    )


def retrieval_layer_cost(prompt_tokens: int, latent_slots: int,
                         corpus_chunks: int) -> Cost:
    """Retrieval layer: context stays at prompt length.

    The prompt self-attends (prompt^2), then cross-attends sparsely over
    m latent slots (prompt * m). The corpus index scan is charged openly.
    KV cache holds the prompt plus the m latent slots, not whole chunks.
    """
    return Cost(
        context_tokens=prompt_tokens,
        attention_pairs=prompt_tokens * prompt_tokens
        + prompt_tokens * latent_slots,
        index_scan_pairs=corpus_chunks,
        kv_tokens=prompt_tokens + latent_slots,
    )


def slots_for_budget(prompt_tokens: int, chunk_tokens: int,
                     pair_budget: int) -> tuple[int, int]:
    """How many chunks prefill RAG affords vs latent slots, same budget.

    Returns (prefill_chunks, latent_slots) under an attention-pair budget
    that excludes the shared index scan. Prefill chunks grow the quadratic
    term; latent slots grow only a linear term.
    """
    chunks = 0
    while (prompt_tokens + (chunks + 1) * chunk_tokens) ** 2 <= pair_budget:
        chunks += 1
    remaining = pair_budget - prompt_tokens * prompt_tokens
    slots = max(0, remaining // prompt_tokens)
    return chunks, slots


# --------------------------------------------------------------------------
# Synthetic corpus and scorer
# --------------------------------------------------------------------------

@dataclass
class Chunk:
    chunk_id: int
    topic: int
    vector: list[float]  # latent representation of the chunk
    is_fact: bool = False


def _unit(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def make_corpus(rng: random.Random, n_chunks: int, n_topics: int,
                dim: int, duplicate_share: float) -> tuple[list[Chunk], list[list[float]]]:
    """Chunks cluster around topic centres.

    A share of chunks are near-duplicates of a topic centre (high similarity,
    no fact), which is what crowds small slot counts in real corpora.
    """
    centres = [_unit([rng.gauss(0, 1) for _ in range(dim)])
               for _ in range(n_topics)]
    chunks: list[Chunk] = []
    for i in range(n_chunks):
        topic = rng.randrange(n_topics)
        # Noise is scaled by 1/sqrt(dim) so `noise` is the total noise
        # norm relative to the unit centre, independent of dimension.
        if rng.random() < duplicate_share:
            noise = 0.15  # near-duplicate of the centre
        else:
            noise = 0.85
        step = noise / math.sqrt(dim)
        vec = _unit([c + rng.gauss(0, step) for c in centres[topic]])
        chunks.append(Chunk(i, topic, vec))
    return chunks, centres


def multi_hop_recall(rng: random.Random, n_chunks: int = 4000,
                     n_topics: int = 128, dim: int = 32,
                     duplicate_share: float = 0.10, trials: int = 300,
                     slot_counts: tuple[int, ...] = (2, 4, 8, 16, 32)
                     ) -> dict[int, float]:
    """Fraction of two-hop questions where both fact chunks fit in m slots.

    Each trial picks two distinct topics, plants one fact chunk per topic
    (fact vector = centre + moderate noise, like a real document that is on
    topic but not a duplicate of it), and queries with the sum of the two
    centres plus noise. Both systems would use this same scorer; only the
    affordable slot count differs.
    """
    chunks, centres = make_corpus(rng, n_chunks, n_topics, dim, duplicate_share)
    hits = {m: 0 for m in slot_counts}
    max_slots = max(slot_counts)
    for _ in range(trials):
        t1, t2 = rng.sample(range(n_topics), 2)
        facts: list[Chunk] = []
        for topic in (t1, t2):
            vec = _unit([c + rng.gauss(0, 0.45 / math.sqrt(dim))
                         for c in centres[topic]])
            facts.append(Chunk(-1, topic, vec, is_fact=True))
        query = _unit([a + b + rng.gauss(0, 0.2 / math.sqrt(dim))
                       for a, b in zip(centres[t1], centres[t2])])  # query noise below
        scored = sorted(
            ((_dot(query, c.vector), c) for c in chunks + facts),
            key=lambda pair: pair[0], reverse=True,
        )[:max_slots]
        ranked_facts = [rank for rank, (_, c) in enumerate(scored) if c.is_fact]
        for m in slot_counts:
            if len(ranked_facts) == 2 and ranked_facts[1] < m:
                hits[m] += 1
    return {m: hits[m] / trials for m in slot_counts}


# --------------------------------------------------------------------------
# Pooled-latent detail loss (the honest failure mode)
# --------------------------------------------------------------------------

def exact_value_accuracy(rng: random.Random, chunk_tokens: int,
                         trials: int = 4000, candidates: int = 8) -> float:
    """Read an exact value out of a chunk, latent path vs prefilled text.

    Model: the value is one token among chunk_tokens. Prefilled text keeps
    that token, so readout signal is 1.0 against unit noise per candidate.
    A mean-pooled latent slot dilutes the value token's contribution to
    1/sqrt(chunk_tokens) of its original strength (standard mean-pooling
    SNR scaling). Accuracy is the chance the true candidate's noisy score
    beats every distractor. This is a deliberately simple SNR model, not a
    claim about the paper's architecture.
    """
    signal = 1.0 / math.sqrt(chunk_tokens)
    wins = 0
    for _ in range(trials):
        true_score = signal + rng.gauss(0, 1.0 / math.sqrt(candidates))
        if all(true_score > rng.gauss(0, 1.0 / math.sqrt(candidates))
               for _ in range(candidates - 1)):
            wins += 1
    return wins / trials


def prefill_exact_value_accuracy(rng: random.Random, trials: int = 4000,
                                 candidates: int = 8) -> float:
    """Same readout with the token present in context: signal stays 1.0."""
    wins = 0
    for _ in range(trials):
        true_score = 1.0 + rng.gauss(0, 1.0 / math.sqrt(candidates))
        if all(true_score > rng.gauss(0, 1.0 / math.sqrt(candidates))
               for _ in range(candidates - 1)):
            wins += 1
    return wins / trials


# --------------------------------------------------------------------------
# Demo
# --------------------------------------------------------------------------

def main() -> None:
    prompt, chunk_tokens = 256, 512
    print("Cost per query (prompt 256 tokens, chunks of 512 tokens,")
    print("corpus 1,000,000 chunks; index scan charged to both systems)")
    print(f"{'system':<28}{'context':>9}{'attn pairs':>14}{'KV tokens':>11}")
    for k in (4, 8, 16):
        c = prefill_rag_cost(prompt, k, chunk_tokens, 1_000_000)
        print(f"{'prefill RAG k=' + str(k):<28}{c.context_tokens:>9,}"
              f"{c.attention_pairs:>14,}{c.kv_tokens:>11,}")
    for m in (16, 64, 256):
        c = retrieval_layer_cost(prompt, m, 1_000_000)
        print(f"{'retrieval layer m=' + str(m):<28}{c.context_tokens:>9,}"
              f"{c.attention_pairs:>14,}{c.kv_tokens:>11,}")

    budget = (prompt + 8 * chunk_tokens) ** 2
    chunks, slots = slots_for_budget(prompt, chunk_tokens, budget)
    print(f"\nSame attention budget as prefill k=8 ({budget:,} pairs):")
    print(f"  prefill affords {chunks} chunks, "
          f"retrieval layer affords {slots:,} latent slots")

    rng = random.Random(20261230)
    recall = multi_hop_recall(rng)
    print("\nTwo-hop recall (both fact chunks inside the slot count),")
    print("4,000-chunk corpus, 128 topics, 10% near-duplicate distractors, 300 trials:")
    for m, r in recall.items():
        print(f"  slots={m:<3} recall={r:.3f}")

    rng = random.Random(7)
    print("\nExact-value readout accuracy (8 candidates):")
    print(f"  prefilled text (token in context): "
          f"{prefill_exact_value_accuracy(rng):.3f}")
    for length in (16, 64, 256, 1024):
        acc = exact_value_accuracy(rng, length)
        print(f"  pooled latent, chunk={length:<5} tokens: {acc:.3f}")


if __name__ == "__main__":
    main()
