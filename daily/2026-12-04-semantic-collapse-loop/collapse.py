"""Closed-loop semantic collapse: a small, honest simulation.

Trending context (4 Dec 2026): researchers from the University of Chicago
and the University of Toronto reported in Nature Machine Intelligence that
when LLMs talk only to each other in a closed loop, semantic diversity
collapses even while surface vocabulary keeps growing, and that 13
intervention strategies did not reliably fix the pattern across model
families (as reported in the coverage read for this experiment).

This file does NOT run real LLMs. It simulates the mechanism that plausibly
drives the effect with a transparent preferential-attachment sampler:

  * A pool of short messages covers several distinct topics.
  * Each round, every "agent" writes a new message by sampling words from
    the PREVIOUS round's messages, biased towards words that were already
    frequent (rich-get-richer, like a model favouring high-probability
    continuations of its own context).
  * Diversity is measured every round, so the collapse is a number, not
    a vibe: distinct-1 ratio, topic entropy, and mean pairwise distance.

Interventions tested (mirroring families tried in the literature):
  * seed_injection - a fresh human-written message enters every k rounds
  * grounding      - each sample mixes in words from the ORIGINAL corpus
                     (the RAG-style anchor: retrieve from a fixed source)
  * novelty_bonus  - frequent words are DOWN-weighted instead of boosted

Run:  python3 collapse.py     (prints a round-by-round table)
"""
from __future__ import annotations

import math
import random
import re
from collections import Counter

TOPICS: dict[str, list[str]] = {
    "cooking": "simmer garlic onion tomato basil pasta sauce slowly taste salt pepper olive pan".split(),
    "astronomy": "telescope orbit planet star gravity lunar eclipse comet nebula galaxy photon telescope".split(),
    "gardening": "soil compost seedling prune watering mulch sunlight harvest roots leaves season".split(),
    "finance": "budget savings interest dividend portfolio inflation mortgage pension index risk".split(),
    "music": "melody rhythm chord tempo violin rehearsal harmony octave chorus tempo".split(),
    "medicine": "diagnosis dosage vaccine symptom therapy clinic dosage recovery immune trial".split(),
}

SEED_MESSAGES: list[tuple[str, str]] = [
    ("cooking", "simmer garlic and tomato with basil then taste the sauce"),
    ("cooking", "heat olive oil in the pan and add onion and pepper"),
    ("astronomy", "the telescope tracked a comet past a bright nebula"),
    ("astronomy", "lunar gravity shapes the orbit of the small moon"),
    ("gardening", "prune the seedling and add compost to the soil"),
    ("gardening", "watering and mulch protect roots through the season"),
    ("finance", "the portfolio balanced dividend income against inflation risk"),
    ("finance", "savings and a pension index fund grow with interest"),
    ("music", "the violin rehearsal slowed the tempo of the chorus"),
    ("music", "a new chord changed the harmony and melody"),
    ("medicine", "the clinic trial measured dosage and immune recovery"),
    ("medicine", "early diagnosis improved the symptom therapy outcome"),
]
HUMAN_RESERVE: list[tuple[str, str]] = [
    ("cooking", "fresh pasta needs salt pepper and a slow simmer"),
    ("astronomy", "a galaxy photon signal reached the telescope at dawn"),
    ("gardening", "sunlight and a late harvest reward patient watering"),
    ("finance", "a mortgage budget must survive an interest rise"),
    ("music", "the octave chorus rehearsal found a gentler rhythm"),
    ("medicine", "a vaccine trial reported a clear immune response"),
]

WORD = re.compile(r"[a-z]+")


def tokens(text: str) -> list[str]:
    return WORD.findall(text.lower())


def topic_entropy(messages: list[str]) -> float:
    """Entropy (bits) over the dominant topic of each message."""
    counts: Counter[str] = Counter()
    vocab = {t: set(ws) for t, ws in TOPICS.items()}
    for msg in messages:
        toks = set(tokens(msg))
        best = max(vocab, key=lambda t: len(toks & vocab[t]))
        counts[best] += 1
    total = sum(counts.values()) or 1
    return -sum((c / total) * math.log2(c / total) for c in counts.values())


def distinct1(messages: list[str]) -> float:
    all_toks = [t for m in messages for t in tokens(m)]
    return len(set(all_toks)) / max(1, len(all_toks))


def mean_pairwise_distance(messages: list[str]) -> float:
    """1 - mean Jaccard similarity between message token sets."""
    sets = [set(tokens(m)) for m in messages]
    if len(sets) < 2:
        return 0.0
    sims = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            union = sets[i] | sets[j]
            sims.append(len(sets[i] & sets[j]) / len(union) if union else 0.0)
    return 1.0 - (sum(sims) / len(sims))


def sample_message(pool: list[str], rng: random.Random, length: int = 8,
                   novelty: bool = False) -> str:
    """Sample a message from pool words; frequent words weigh more.

    Linear preferential attachment (weight = frequency) is the collapse
    driver. novelty=True flattens the distribution to uniform over word
    types, so rare words are no longer crowded out.
    """
    freq: Counter[str] = Counter(t for m in pool for t in tokens(m))
    words = list(freq)
    if novelty:
        weights = [1.0 for _ in words]
    else:
        weights = [float(freq[w]) for w in words]
    return " ".join(rng.choices(words, weights=weights, k=length))


def run_loop(rounds: int = 12, agents: int = 12, seed: int = 7,
             intervention: str = "none", inject_every: int = 3,
             ground_mix: float = 0.35) -> list[dict]:
    """Run the closed loop; return per-round diversity metrics."""
    rng = random.Random(seed)
    current = [text for _, text in SEED_MESSAGES[:agents]]
    original = list(current)
    history = []
    for r in range(rounds + 1):
        history.append({
            "round": r,
            "distinct1": round(distinct1(current), 3),
            "topic_entropy": round(topic_entropy(current), 3),
            "pairwise_distance": round(mean_pairwise_distance(current), 3),
        })
        if r == rounds:
            break
        pool = list(current)
        if intervention == "grounding":
            # RAG-style anchor: part of the sampling pool is the fixed corpus.
            pool = pool + original * max(1, int(len(pool) * ground_mix))
        nxt = []
        for _ in range(agents):
            nxt.append(sample_message(
                pool, rng, novelty=(intervention == "novelty_bonus")))
        if intervention == "seed_injection" and (r + 1) % inject_every == 0:
            fresh = HUMAN_RESERVE[((r + 1) // inject_every - 1) % len(HUMAN_RESERVE)]
            nxt[rng.randrange(agents)] = fresh[1]
        current = nxt
    return history


def main() -> None:
    for name in ("none", "seed_injection", "grounding", "novelty_bonus"):
        hist = run_loop(intervention=name)
        first, last = hist[0], hist[-1]
        print(f"{name:15s} distinct1 {first['distinct1']:.3f} -> "
              f"{last['distinct1']:.3f} | topic entropy "
              f"{first['topic_entropy']:.3f} -> {last['topic_entropy']:.3f} bits | "
              f"pairwise distance {first['pairwise_distance']:.3f} -> "
              f"{last['pairwise_distance']:.3f}")


if __name__ == "__main__":
    main()
