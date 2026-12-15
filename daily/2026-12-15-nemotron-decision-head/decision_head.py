"""A miniature decision head, in the spirit of NVIDIA Nemotron 3.5 Decision.

Trending context (15 Dec 2026): NVIDIA released Nemotron 3.5 Decision, an
open 8B "decision model". Instead of generating text, it takes three inputs
(evidence, a question, and a set of options) and returns a probability for
every option in one pass. Agent stacks use those probabilities for the many
small choices inside a loop: which tool to call, whether an action is safe,
whether a retrieved passage is relevant, and whether to escalate to a bigger
model or a human. Vendor figures (about 18 ms per decision on one RTX PRO
6000, fastest 5-10B model on the Decision Index leaderboard) are NVIDIA's,
labelled as such in the README; nothing here uses their weights.

This file is a stdlib-only miniature of the *interface and the maths around
it*, not of the neural model:

  * scoring: each option is scored against the evidence+question by
    IDF-weighted token overlap (rare option tokens count more, tokens shared
    by every option count for almost nothing) plus a bonus for option
    bigrams that appear verbatim in the context, length-normalised;
  * probabilities: softmax over the scores, so the outputs sum to 1 and can
    be consumed exactly like a real decision model's: argmax, confidence,
    margin;
  * gating: a decision is ACCEPTED only when the top probability clears a
    confidence threshold AND beats the runner-up by a margin, otherwise it
    is ESCALATED (to a larger model or a human) instead of guessed;
  * calibration accounting: Brier score and expected calibration error
    (ECE) over a labelled battery, and the selective-prediction trade-off
    (coverage falls, accepted accuracy rises) that escalation buys.

Run `python3 decision_head.py` for the demo battery and the metrics.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "to", "of", "in",
    "on", "for", "and", "or", "with", "without", "this", "that", "it",
    "as", "at", "by", "from", "should", "would", "can", "could",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenise(text: str) -> list[str]:
    """Lowercase word tokens with stopwords removed."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def _bigrams(tokens: list[str]) -> set[tuple[str, str]]:
    return set(zip(tokens, tokens[1:]))


@dataclass
class Decision:
    """One decision: a probability for every option, plus the gate verdict."""

    probabilities: dict[str, float]
    chosen: str
    confidence: float          # probability of the chosen option
    margin: float              # chosen prob minus runner-up prob
    action: str                # "accept" or "escalate"
    scores: dict[str, float] = field(default_factory=dict)


class DecisionHead:
    """Softmax decision head over textual options.

    temperature: lower sharpens the distribution, higher flattens it.
    accept_threshold / margin_threshold: the escalation gate. A real stack
    tunes these on held-out decisions; the defaults are deliberately
    conservative so ambiguous cases escalate rather than guess.
    """

    def __init__(self, temperature: float = 0.7,
                 accept_threshold: float = 0.55,
                 margin_threshold: float = 0.15,
                 bigram_bonus: float = 2.0):
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.temperature = temperature
        self.accept_threshold = accept_threshold
        self.margin_threshold = margin_threshold
        self.bigram_bonus = bigram_bonus

    # -- scoring ---------------------------------------------------------
    def _scores(self, context_tokens: list[str],
                options: list[str]) -> dict[str, float]:
        context_counts: dict[str, int] = {}
        for tok in context_tokens:
            context_counts[tok] = context_counts.get(tok, 0) + 1
        context_bigrams = _bigrams(context_tokens)

        option_tokens = [tokenise(o) for o in options]
        n = len(options)
        # Document frequency of each token *across the options*: a token in
        # every option (e.g. "action") cannot discriminate between them.
        df: dict[str, int] = {}
        for toks in option_tokens:
            for tok in set(toks):
                df[tok] = df.get(tok, 0) + 1

        scores: dict[str, float] = {}
        for option, toks in zip(options, option_tokens):
            if not toks:
                scores[option] = 0.0
                continue
            total = 0.0
            for tok in set(toks):
                if tok in context_counts:
                    idf = math.log((n + 1) / (df[tok] + 1)) + 1.0
                    total += idf * (1.0 + math.log1p(context_counts[tok] - 1))
            phrase_hits = len(_bigrams(toks) & context_bigrams)
            total += self.bigram_bonus * phrase_hits
            # Length normalisation: a long option should not win just by
            # containing more words that happen to overlap.
            scores[option] = total / math.sqrt(len(set(toks)))
        return scores

    # -- the decision ----------------------------------------------------
    def decide(self, evidence: str, question: str,
               options: list[str]) -> Decision:
        """Return a probability for every option, in one pass.

        `options` may be a pick from a list (tool names with descriptions,
        candidate passages), a yes/no pair written as descriptive phrases,
        or rubric levels. Probabilities sum to 1.
        """
        if len(options) < 2:
            raise ValueError("a decision needs at least two options")
        if len(set(options)) != len(options):
            raise ValueError("options must be distinct")
        # The question is the task; weight it by counting it twice.
        context = tokenise(evidence) + tokenise(question) * 2
        scores = self._scores(context, options)

        scaled = {o: s / self.temperature for o, s in scores.items()}
        peak = max(scaled.values())
        exps = {o: math.exp(s - peak) for o, s in scaled.items()}
        total = sum(exps.values())
        probs = {o: e / total for o, e in exps.items()}

        ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
        chosen, confidence = ranked[0]
        margin = confidence - ranked[1][1]
        accept = (confidence >= self.accept_threshold
                  and margin >= self.margin_threshold)
        return Decision(probabilities=probs, chosen=chosen,
                        confidence=confidence, margin=margin,
                        action="accept" if accept else "escalate",
                        scores=scores)


# -- calibration accounting ------------------------------------------------

def brier_score(decisions: list[Decision], golds: list[str]) -> float:
    """Mean multi-class Brier score: sum over options of (p - onehot)^2."""
    if not decisions:
        raise ValueError("no decisions")
    total = 0.0
    for dec, gold in zip(decisions, golds):
        total += sum((p - (1.0 if opt == gold else 0.0)) ** 2
                     for opt, p in dec.probabilities.items())
    return total / len(decisions)


def expected_calibration_error(decisions: list[Decision], golds: list[str],
                               bins: int = 5) -> float:
    """ECE on the chosen option: |accuracy - confidence| per bin, weighted."""
    if not decisions:
        raise ValueError("no decisions")
    buckets: list[list[tuple[float, bool]]] = [[] for _ in range(bins)]
    for dec, gold in zip(decisions, golds):
        idx = min(int(dec.confidence * bins), bins - 1)
        buckets[idx].append((dec.confidence, dec.chosen == gold))
    ece = 0.0
    for bucket in buckets:
        if not bucket:
            continue
        mean_conf = sum(c for c, _ in bucket) / len(bucket)
        acc = sum(1 for _, ok in bucket if ok) / len(bucket)
        ece += (len(bucket) / len(decisions)) * abs(acc - mean_conf)
    return ece


def selective_curve(decisions: list[Decision],
                    golds: list[str]) -> list[tuple[float, float]]:
    """(coverage, accepted accuracy) as the least-confident are escalated.

    Escalating the k least-confident decisions leaves coverage
    (n-k)/n; the curve shows what accuracy on the *accepted* remainder
    costs in coverage. Points are returned from full coverage downwards.
    """
    order = sorted(range(len(decisions)),
                   key=lambda i: decisions[i].confidence)
    points = []
    remaining = list(range(len(decisions)))
    for k in range(len(decisions)):
        if remaining:
            correct = sum(1 for i in remaining
                          if decisions[i].chosen == golds[i])
            points.append((len(remaining) / len(decisions),
                           correct / len(remaining)))
        remaining.remove(order[k])
    return points
