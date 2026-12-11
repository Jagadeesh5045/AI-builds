"""Block diffusion decoding, in miniature.

Trending context (11 Dec 2026 news round-ups): Black Forest Labs released
Flung 8B, described as a diffusion language model that denoises 128-token
blocks instead of writing one token at a time, producing up to 6.5 tokens
per pass (vendor-reported figure). Zyphra's ZAYA1.5 diffusion model was
described in the same round-up as drafting a block and verifying it
autoregressively in one pass.

This stdlib-only demo makes the *decoding schedule* concrete, not the
neural network. A tiny bigram model learned from a small corpus supplies
per-position probabilities. We then compare:

* autoregressive decoding: exactly 1 token committed per pass, and
* block diffusion decoding: start from a fully masked block, score every
  masked position in parallel each pass, and unmask (commit) only the
  positions whose confidence clears a threshold that relaxes over time.

The honest claim is about passes, not wall-clock speed: a real diffusion
model pays for a full forward pass over the block each iteration, so
fewer passes does not automatically mean proportionally faster. What the
demo does show, measurably, is tokens committed per pass, how confidence
gating protects early low-context positions, and why the final text can
differ from the greedy autoregressive text (bidirectional context).
"""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict

MASK = "<mask>"
BOS = "<s>"
EOS = "</s>"

CORPUS = [
    "the model reads the whole block before it writes a token",
    "the model writes one token at a time in order",
    "a masked token is guessed from both sides at once",
    "the whole block is refined in a few passes",
    "confidence decides which tokens are fixed first",
    "the model reads the block and fills the gaps",
    "a token on the left helps guess a token on the right",
    "the block starts as masks and ends as text",
]


class BigramModel:
    """Smoothed bigram counts in both directions."""

    def __init__(self, corpus: list[str]) -> None:
        self.left: dict[str, Counter] = defaultdict(Counter)   # prev -> next
        self.right: dict[str, Counter] = defaultdict(Counter)  # next -> prev
        self.unigram: Counter = Counter()
        for sentence in corpus:
            tokens = [BOS] + sentence.split() + [EOS]
            for tok in tokens:
                self.unigram[tok] += 1
            for a, b in zip(tokens, tokens[1:]):
                self.left[a][b] += 1
                self.right[b][a] += 1
        self.vocab = sorted(set(self.unigram) - {BOS})

    def prob_next(self, prev: str, tok: str, alpha: float = 0.1) -> float:
        counts = self.left.get(prev, Counter())
        total = sum(counts.values()) + alpha * len(self.vocab)
        return (counts.get(tok, 0) + alpha) / total

    def score(self, prev: str | None, tok: str, nxt: str | None) -> float:
        """Log score of tok given whichever neighbours are known."""
        parts = []
        if prev is not None:
            parts.append(math.log(self.prob_next(prev, tok)))
        if nxt is not None:
            # P(prev=nxt's predecessor is tok) read backwards.
            counts = self.right.get(nxt, Counter())
            total = sum(counts.values()) + 0.1 * len(self.vocab)
            parts.append(math.log((counts.get(tok, 0) + 0.1) / total))
        if not parts:
            total = sum(self.unigram.values())
            parts.append(math.log(self.unigram.get(tok, 0) / total))
        return sum(parts) / len(parts)

    def best(self, prev: str | None, nxt: str | None) -> tuple[str, float]:
        scored = [(self.score(prev, tok, nxt), tok) for tok in self.vocab if tok != EOS or prev is None]
        scored.sort(reverse=True)
        top_score, top_tok = scored[0], scored[0][1]
        # Confidence: softmax gap between best and runner-up, squashed.
        if len(scored) > 1:
            gap = scored[0][0] - scored[1][0]
        else:
            gap = 1.0
        confidence = 1.0 - math.exp(-gap)
        return top_tok, confidence


def autoregressive(model: BigramModel, length: int, seed: int = 0) -> dict:
    """Greedy left-to-right decoding: one token per pass by construction."""
    rng = random.Random(seed)
    tokens: list[str] = []
    prev = BOS
    for _ in range(length):
        tok, _ = model.best(prev, None)
        if tok == EOS:
            break
        tokens.append(tok)
        prev = tok
    _ = rng  # determinism is greedy; seed kept for API symmetry
    return {"tokens": tokens, "passes": len(tokens),
            "tokens_per_pass": 1.0 if tokens else 0.0}


def block_diffusion(model: BigramModel, length: int,
                    thresholds: tuple[float, ...] = (0.55, 0.15, 0.0)) -> dict:
    """Denoise a fully masked block, committing confident positions first.

    Each pass scores every still-masked position using both neighbours
    (skipping neighbours that are themselves still masked). Positions at
    or above the pass threshold are committed; the last threshold is 0.0,
    so the block always finishes.
    """
    block: list[str | None] = [None] * length
    committed_per_pass: list[int] = []
    for threshold in thresholds:
        newly = 0
        proposals: dict[int, tuple[str, float]] = {}
        for i in range(length):
            if block[i] is not None:
                continue
            prev = block[i - 1] if i > 0 and block[i - 1] is not None else (BOS if i == 0 else None)
            nxt = block[i + 1] if i + 1 < length and block[i + 1] is not None else None
            proposals[i] = model.best(prev, nxt)
        for i, (tok, conf) in proposals.items():
            if conf >= threshold:
                block[i] = tok
                newly += 1
        committed_per_pass.append(newly)
        if all(t is not None for t in block):
            break
    tokens = [t if t is not None else "?" for t in block]
    passes = len(committed_per_pass)
    return {"tokens": tokens, "passes": passes,
            "tokens_per_pass": (len(tokens) / passes) if passes else 0.0,
            "committed_per_pass": committed_per_pass}


def main() -> None:
    model = BigramModel(CORPUS)
    length = 10
    ar = autoregressive(model, length)
    bd = block_diffusion(model, length)
    print("Autoregressive (1 token per pass):")
    print("  text:", " ".join(ar["tokens"]))
    print(f"  passes={ar['passes']}  tokens/pass={ar['tokens_per_pass']:.2f}")
    print("Block diffusion (denoise a masked block):")
    print("  text:", " ".join(bd["tokens"]))
    print(f"  passes={bd['passes']}  tokens/pass={bd['tokens_per_pass']:.2f}")
    print(f"  committed per pass: {bd['committed_per_pass']}")
    print("Note: fewer passes is not free. Each diffusion pass scores the")
    print("whole block, so the win depends on hardware parallelism, exactly")
    print("the trade-off behind the vendor figures quoted in the README.")


if __name__ == "__main__":
    main()
