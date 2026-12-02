"""Subquadratic-context toy: block-routed sparse attention vs dense attention.

Trending context (2 Dec 2026): Subquadratic released Savant, its first
generally available model, with a 4-million-token context window built on
sparse attention instead of dense attention (SiliconANGLE, 2 Dec 2026).
Dense attention weighs every token against every other token, so its work
grows quadratically: doubling the context quadruples the work. Savant's
reported figures (company claims, via the launch coverage): 92.6% across
the 13 RULER benchmarks at the full 4M length, pricing of $0.10 per million
input tokens, $0.50 per million output tokens and $0.01 per million cached
tokens, so one full uncached 4M-token input costs about $0.40.

This module is NOT Savant's architecture (Subquadratic does not publish the
exact scheme in the launch coverage; it says only "sparse attention"). It is
a small, honest demonstration of the underlying idea:

  * a document is split into blocks of B tokens;
  * each block gets a summary vector (the mean of its token vectors), and
    blocks are grouped into superblocks with their own summaries, forming a
    two-level routing index;
  * a query scores block summaries, then reads every token in the top-k
    routed blocks plus a local recency window. The token-level comparisons
    per query are fixed by (k, B, window) instead of growing with the
    document; the remaining growth term is the block-summary scan, linear
    in n/B. Real long-context systems shrink that term further with
    approximate nearest-neighbour indexes; the toy keeps the exact scan so
    every count below is auditable;
  * a two-level variant (superblock summaries over groups of blocks) is
    included as a comparison, and it fails honestly at scale: mean-pooling
    16 block summaries dilutes one needle's topic until routing misses it.
    Keeping recall, not saving comparisons, is the hard part.

The experiment plants needle key -> value pairs in a synthetic long
document and measures recall and exact comparison counts for dense scan,
block routing and two-level routing at several lengths and routing widths.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

DIM = 24
BLOCK = 64          # tokens per block
SUPER = 16          # blocks per superblock
WINDOW = 128        # local recency window, in tokens
TOPIC_POOL = 512    # distinct block topics in the synthetic document


# ---------------------------------------------------------------- vectors

def _rand_unit(rng: random.Random, dim: int = DIM) -> tuple[float, ...]:
    v = [rng.gauss(0.0, 1.0) for _ in range(dim)]
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return tuple(x / n for x in v)


def _add(a: tuple[float, ...], b: tuple[float, ...], w: float = 1.0):
    return tuple(x + w * y for x, y in zip(a, b))


def _norm(v: tuple[float, ...]) -> tuple[float, ...]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return tuple(x / n for x in v)


def cosine(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    return sum(x * y for x, y in zip(a, b))


# ---------------------------------------------------------------- document

@dataclass
class Document:
    tokens: list[tuple[float, ...]]          # one vector per token
    values: list[int | None]                 # value id if token is a key, else None
    block_of: list[int]                      # block index per token
    block_summaries: list[tuple[float, ...]] # mean vector per block
    super_summaries: list[tuple[float, ...]] # mean of block summaries per superblock
    needles: dict[int, int]                  # key token position -> value id

    @property
    def n_tokens(self) -> int:
        return len(self.tokens)

    @property
    def n_blocks(self) -> int:
        return len(self.block_summaries)

    @property
    def n_supers(self) -> int:
        return len(self.super_summaries)


def build_document(n_tokens: int, n_needles: int, seed: int = 7) -> Document:
    """Synthetic long document: topic blocks plus planted needle pairs.

    Each block has one topic drawn from TOPIC_POOL topics. A needle is a key
    token whose vector is exactly its block's topic, followed by a value
    token carrying a value id. A query for that topic should retrieve the
    value. Other blocks sharing the same topic are natural distractors.
    """
    assert n_tokens % BLOCK == 0, "document length must be a whole number of blocks"
    rng = random.Random(seed)
    topics = [_rand_unit(rng) for _ in range(TOPIC_POOL)]
    n_blocks = n_tokens // BLOCK

    block_topic = [rng.randrange(TOPIC_POOL) for _ in range(n_blocks)]
    # choose needle blocks spread across the document, one needle per block
    step = max(1, n_blocks // max(1, n_needles))
    needle_blocks = list(range(0, n_blocks, step))[:n_needles]

    tokens: list[tuple[float, ...]] = []
    values: list[int | None] = []
    block_of: list[int] = []
    needles: dict[int, int] = {}
    value_id = 0
    for b in range(n_blocks):
        topic = topics[block_topic[b]]
        is_needle = b in needle_blocks
        key_pos_in_block = rng.randrange(4, BLOCK - 4) if is_needle else -1
        for i in range(BLOCK):
            if i == key_pos_in_block:
                tokens.append(topic)                      # the key token
                values.append(value_id)
                needles[len(tokens) - 1] = value_id
                value_id += 1
            elif i == key_pos_in_block + 1:
                # value token: topic perturbed so it is not itself a key match
                tokens.append(_norm(_add(topic, _rand_unit(rng), 0.9)))
                values.append(None)
            else:
                noise = _rand_unit(rng)
                tokens.append(_norm(_add(topic, noise, 0.35)))
                values.append(None)
            block_of.append(b)

    block_summaries = []
    for b in range(n_blocks):
        seg = tokens[b * BLOCK:(b + 1) * BLOCK]
        mean = tuple(sum(t[d] for t in seg) / BLOCK for d in range(DIM))
        block_summaries.append(_norm(mean))
    super_summaries = []
    for s in range(0, n_blocks, SUPER):
        seg = block_summaries[s:s + SUPER]
        mean = tuple(sum(t[d] for t in seg) / len(seg) for d in range(DIM))
        super_summaries.append(_norm(mean))
    return Document(tokens, values, block_of, block_summaries,
                    super_summaries, needles)


# ---------------------------------------------------------------- retrievers

@dataclass
class Result:
    value: int | None
    comparisons: int          # exact count of cosine scores computed


def dense_retrieve(doc: Document, query: tuple[float, ...]) -> Result:
    """Score the query against every token; return the best key's value."""
    best, best_score = None, -2.0
    for i, tok in enumerate(doc.tokens):
        s = cosine(query, tok)
        if s > best_score:
            best_score, best = s, i
    return Result(doc.values[best] if best is not None else None, doc.n_tokens)


def block_retrieve(doc: Document, query: tuple[float, ...],
                   top_blocks: int = 4) -> Result:
    """Block-routed retrieval: score every block summary (n/B scores), then
    read every token in the top_blocks winning blocks plus the local window."""
    comparisons = 0
    block_scores = []
    for b, bs in enumerate(doc.block_summaries):
        block_scores.append((cosine(query, bs), b))
        comparisons += 1
    block_scores.sort(reverse=True)
    chosen = {b for _, b in block_scores[:top_blocks]}
    positions: set[int] = set()
    for b in chosen:
        positions.update(range(b * BLOCK, (b + 1) * BLOCK))
    positions.update(range(max(0, doc.n_tokens - WINDOW), doc.n_tokens))
    best, best_score = None, -2.0
    for i in sorted(positions):
        s = cosine(query, doc.tokens[i])
        comparisons += 1
        if s > best_score:
            best_score, best = s, i
    return Result(doc.values[best] if best is not None else None, comparisons)


def routed_retrieve(doc: Document, query: tuple[float, ...],
                    top_super: int = 4, top_blocks: int = 4) -> Result:
    """Two-level routed retrieval.

    1. score every superblock summary (n_blocks/SUPER scores);
    2. score block summaries inside the best superblocks;
    3. read every token in the top_blocks winning blocks, plus the local
       recency window at the end of the document.
    """
    comparisons = 0
    super_scores = []
    for si, ss in enumerate(doc.super_summaries):
        super_scores.append((cosine(query, ss), si))
        comparisons += 1
    super_scores.sort(reverse=True)
    candidate_blocks: list[int] = []
    for _, si in super_scores[:top_super]:
        candidate_blocks.extend(range(si * SUPER, min((si + 1) * SUPER, doc.n_blocks)))
    block_scores = []
    for b in candidate_blocks:
        block_scores.append((cosine(query, doc.block_summaries[b]), b))
        comparisons += 1
    block_scores.sort(reverse=True)
    chosen = {b for _, b in block_scores[:top_blocks]}

    positions: set[int] = set()
    for b in chosen:
        positions.update(range(b * BLOCK, (b + 1) * BLOCK))
    positions.update(range(max(0, doc.n_tokens - WINDOW), doc.n_tokens))

    best, best_score = None, -2.0
    for i in sorted(positions):
        s = cosine(query, doc.tokens[i])
        comparisons += 1
        if s > best_score:
            best_score, best = s, i
    return Result(doc.values[best] if best is not None else None, comparisons)


# ---------------------------------------------------------------- arithmetic

def dense_attention_pairs(n: int) -> int:
    """Dense self-attention scores every ordered pair: n^2."""
    return n * n


def routed_attention_pairs_per_token(block: int = BLOCK, top_blocks: int = 4,
                                     window: int = WINDOW) -> int:
    """Token-level scores one token computes under block routing: its local
    window plus the tokens of its routed blocks. Independent of n."""
    return window + top_blocks * block


def full_sequence_pairs(n: int, block: int = BLOCK, top_blocks: int = 4,
                        window: int = WINDOW) -> tuple[int, int]:
    """(dense, routed) total pair scores for one full pass over n tokens.

    The routed total charges each token its fixed attended set, plus one
    block-summary scan per block ((n/B) scans of n/B summaries), which is
    the honest remaining growth term discussed in the module docstring.
    """
    dense = dense_attention_pairs(n)
    per_token = routed_attention_pairs_per_token(block, top_blocks, window)
    routing_scan = (n // block) * (n // block)
    return dense, n * per_token + routing_scan


def savant_cost(input_tokens: int, output_tokens: int,
                cached_tokens: int = 0) -> float:
    """USD at Savant's launch pricing: $0.10/M input, $0.50/M output,
    $0.01/M cached input (cached tokens are part of the input total)."""
    uncached = input_tokens - cached_tokens
    return (uncached * 0.10 + cached_tokens * 0.01 + output_tokens * 0.50) / 1_000_000


# ---------------------------------------------------------------- experiment

def run_experiment() -> dict:
    out: dict = {"lengths": []}
    for n in (4096, 16384, 65536):
        doc = build_document(n, n_needles=20, seed=7)
        dense_hits = 0
        dense_comp = 0
        block_hits: dict[int, int] = {1: 0, 4: 0, 8: 0}
        block_comp: dict[int, int] = {1: 0, 4: 0, 8: 0}
        two_hits: dict[int, int] = {4: 0}
        two_comp: dict[int, int] = {4: 0}
        for pos, want in doc.needles.items():
            q = doc.tokens[pos]  # the key token IS the query
            r = dense_retrieve(doc, q)
            dense_comp += r.comparisons
            dense_hits += 1 if r.value == want else 0
            for k in (1, 4, 8):
                rr = block_retrieve(doc, q, top_blocks=k)
                block_comp[k] += rr.comparisons
                block_hits[k] += 1 if rr.value == want else 0
            rr = routed_retrieve(doc, q, top_blocks=4)
            two_comp[4] += rr.comparisons
            two_hits[4] += 1 if rr.value == want else 0
        m = len(doc.needles)
        out["lengths"].append({
            "n": n, "needles": m,
            "dense_recall": dense_hits / m,
            "dense_comparisons_per_query": dense_comp // m,
            "block": {k: {"recall": block_hits[k] / m,
                          "comparisons_per_query": block_comp[k] // m}
                      for k in (1, 4, 8)},
            "two_level_k4": {"recall": two_hits[4] / m,
                             "comparisons_per_query": two_comp[4] // m},
        })
    return out


def main() -> None:
    exp = run_experiment()
    print("Needle retrieval: dense vs block-routed vs two-level (seeded)")
    for row in exp["lengths"]:
        print(f"\n  n = {row['n']:,} tokens, {row['needles']} needles")
        print(f"    dense        recall {row['dense_recall']:.2f}  "
              f"comparisons/query {row['dense_comparisons_per_query']:,}")
        for k, r in row["block"].items():
            print(f"    block  k={k}   recall {r['recall']:.2f}  "
                  f"comparisons/query {r['comparisons_per_query']:,}")
        r = row["two_level_k4"]
        print(f"    two-level k=4 recall {r['recall']:.2f}  "
              f"comparisons/query {r['comparisons_per_query']:,}")
    print("\nFull-sequence attention pair scores (dense vs routed estimate):")
    for n in (100_000, 1_000_000, 4_000_000):
        d, r = full_sequence_pairs(n)
        print(f"    n = {n:>9,}: dense {d:>15,}   routed {r:>13,}   "
              f"({d / r:,.0f}x fewer)")
    full = savant_cost(4_000_000, 0)
    print(f"\nSavant pricing check: one full uncached 4M-token input = ${full:.2f}")
    print(f"  4M input + 100k output, half the input cached = "
          f"${savant_cost(4_000_000, 100_000, cached_tokens=2_000_000):.2f}")


if __name__ == "__main__":
    main()
