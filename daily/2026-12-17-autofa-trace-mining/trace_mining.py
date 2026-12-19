"""AutoFA-style agent trace failure mining, in miniature (stdlib only).

Trending context (17 Dec 2026): NVIDIA unveiled AutoFA, an open-source
research preview that analyses agent traces, surfaces recurring failure
patterns, and turns them into checks you can rerun after a fix. LangChain's
raven-1 landed the same day aiming at the neighbouring problem (grading
every production run cheaply). This module implements the AutoFA loop
deterministically, with no model in it:

1. Represent each agent run as a trace of (tool, outcome) steps plus a
   success/failure label.
2. Mine contiguous step n-grams (length 2-3) and score each pattern by
   support, confidence P(fail | pattern) and lift over the base failure
   rate. Lift is what separates a real failure signature from a step that
   merely appears in most traces, successful or not.
3. De-duplicate near-identical patterns (a 3-gram and its own sub-2-gram
   usually cover the same failing traces) with a Jaccard overlap filter.
4. Turn each surviving pattern into a rerunnable Check: "this exact step
   sequence must not appear". After a fix ships, rerun the checks on new
   traces; a check that still fires means the failure mode is still live.

The miner never sees the ground-truth failure_mode label the synthetic
generator plants; that label exists only so the demo can score whether
the mined patterns match the planted ones.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class Step:
    tool: str
    outcome: str  # ok | empty | error | timeout | auth_expired | ...

    @property
    def token(self) -> str:
        return f"{self.tool}:{self.outcome}"


@dataclass(frozen=True)
class Trace:
    trace_id: str
    steps: tuple[Step, ...]
    success: bool
    failure_mode: str | None = None  # ground truth for scoring only

    @property
    def tokens(self) -> tuple[str, ...]:
        return tuple(s.token for s in self.steps)


@dataclass(frozen=True)
class Pattern:
    sequence: tuple[str, ...]
    support: int          # traces containing the pattern
    fail_support: int     # of those, traces that failed
    confidence: float     # P(fail | pattern)
    lift: float           # confidence / base failure rate
    fail_coverage: float  # share of all failures this pattern touches

    def __str__(self) -> str:
        return " -> ".join(self.sequence)


def _ngrams(tokens: tuple[str, ...], lengths=(2, 3)):
    seen = set()
    for n in lengths:
        for i in range(len(tokens) - n + 1):
            gram = tokens[i:i + n]
            if gram not in seen:
                seen.add(gram)
                yield gram


def mine_patterns(traces, min_support=15, min_confidence=0.7, min_lift=1.5,
                  max_patterns=10, dedupe_jaccard=0.8):
    """Mine recurring failure patterns from labelled traces.

    Returns patterns ranked by fail_coverage, near-duplicates removed.
    """
    if not traces:
        return []
    failures = [t for t in traces if not t.success]
    if not failures:
        return []
    base_rate = len(failures) / len(traces)

    support = Counter()
    fail_support = Counter()
    fail_trace_ids = defaultdict(set)
    for trace in traces:
        for gram in _ngrams(trace.tokens):
            support[gram] += 1
            if not trace.success:
                fail_support[gram] += 1
                fail_trace_ids[gram].add(trace.trace_id)

    candidates = []
    for gram, sup in support.items():
        if sup < min_support:
            continue
        conf = fail_support[gram] / sup
        lift = conf / base_rate if base_rate else 0.0
        if conf < min_confidence or lift < min_lift:
            continue
        candidates.append(Pattern(
            sequence=gram,
            support=sup,
            fail_support=fail_support[gram],
            confidence=conf,
            lift=lift,
            fail_coverage=fail_support[gram] / len(failures),
        ))

    # Rank by how much of the failure mass a pattern explains. On ties
    # prefer the shorter pattern: a 3-gram that only adds a ubiquitous
    # prefix step ("plan:ok -> ...") explains nothing extra, and the
    # Jaccard filter below then drops it as a near-duplicate.
    candidates.sort(key=lambda p: (p.fail_coverage, p.confidence,
                                   -len(p.sequence)), reverse=True)

    selected, selected_id_sets = [], []
    for cand in candidates:
        ids = fail_trace_ids[cand.sequence]
        duplicate = False
        for kept_ids in selected_id_sets:
            union = ids | kept_ids
            jaccard = len(ids & kept_ids) / len(union) if union else 0.0
            if jaccard > dedupe_jaccard:
                duplicate = True
                break
        if duplicate:
            continue
        selected.append(cand)
        selected_id_sets.append(ids)
        if len(selected) >= max_patterns:
            break
    return selected


@dataclass(frozen=True)
class Check:
    """A rerunnable regression check generated from a mined pattern."""
    name: str
    pattern: Pattern

    def fires(self, trace: Trace) -> bool:
        seq, tokens = self.pattern.sequence, trace.tokens
        n = len(seq)
        return any(tokens[i:i + n] == seq for i in range(len(tokens) - n + 1))

    def describe(self) -> str:
        p = self.pattern
        return (f"{self.name}: must not contain [{p}] "
                f"(mined: {p.fail_support}/{p.support} traces failed, "
                f"confidence {p.confidence:.2f}, lift {p.lift:.2f}x)")


def make_checks(patterns):
    return [Check(name=f"check_{i + 1:02d}", pattern=p)
            for i, p in enumerate(patterns)]


def evaluate_checks(checks, traces):
    """Score "any check fires" as a failure predictor, plus per-check stats."""
    tp = fp = fn = tn = 0
    per_check = []
    for check in checks:
        fired = [t for t in traces if check.fires(t)]
        per_check.append({
            "name": check.name,
            "fired": len(fired),
            "fired_on_failures": sum(1 for t in fired if not t.success),
        })
    for trace in traces:
        predicted_fail = any(c.fires(trace) for c in checks)
        if predicted_fail and not trace.success:
            tp += 1
        elif predicted_fail and trace.success:
            fp += 1
        elif not predicted_fail and not trace.success:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": precision, "recall": recall,
            "per_check": per_check}


# --------------------------------------------------------------------------
# Synthetic trace generator with three planted failure modes, plus the
# healthy contrast behaviour for each (the same first bad step, handled
# correctly). The contrasts are what force the miner to learn sequences,
# not single steps: "search:empty" alone is not a failure signature,
# repeating it unchanged is.
# --------------------------------------------------------------------------

def _s(tool, outcome="ok"):
    return Step(tool, outcome)


_HEALTHY_PREFIX = (_s("plan"),)
_HEALTHY_SUFFIX = (_s("summarise"), _s("answer"))


def _healthy_body(rng):
    body = [_s("search"), _s("fetch")]
    if rng.random() < 0.4:
        body.append(_s("calculator"))
    if rng.random() < 0.3:
        body.insert(1, _s("db_query"))
    return tuple(body)


def generate_traces(n=400, seed=17):
    rng = random.Random(seed)
    traces = []
    for i in range(n):
        roll = rng.random()
        mode = None
        if roll < 0.13:
            # Planted mode 1: empty search, same query retried unchanged.
            body = (_s("search", "empty"),) * 3
            success, mode = False, "empty_search_loop"
        elif roll < 0.24:
            # Planted mode 2: auth expired, retried without refreshing.
            body = (_s("api", "auth_expired"), _s("api", "auth_expired"))
            success, mode = False, "auth_retry_no_refresh"
        elif roll < 0.34:
            # Planted mode 3: upload timeout, same payload retried whole.
            body = (_s("upload", "timeout"), _s("upload", "timeout"))
            success, mode = False, "timeout_whole_retry"
        elif roll < 0.42:
            # Contrast: empty search, then reformulate and recover.
            body = (_s("search", "empty"), _s("reformulate"), _s("search"),
                    _s("fetch"))
            success = True
        elif roll < 0.49:
            # Contrast: auth expired, refresh, then succeed.
            body = (_s("api", "auth_expired"), _s("auth", "refresh"),
                    _s("api"), _s("fetch"))
            success = True
        elif roll < 0.56:
            # Contrast: upload timeout, then chunked upload succeeds.
            body = (_s("upload", "timeout"), _s("upload", "chunked"))
            success = True
        elif roll < 0.61:
            # Noise failure: no recurring signature to mine.
            body = _healthy_body(rng) + (_s("fetch", "error"),)
            success, mode = False, "noise"
        else:
            body = _healthy_body(rng)
            success = True
        steps = _HEALTHY_PREFIX + body + (
            _HEALTHY_SUFFIX if success else (_s("give_up", "error"),))
        traces.append(Trace(f"trace-{i:04d}", steps, success, mode))
    return traces


_FIXES = {
    # What the agent does after each fix ships: same first bad step,
    # then the recovery behaviour instead of the blind retry.
    "empty_search_loop": (_s("search", "empty"), _s("reformulate"),
                          _s("search"), _s("fetch")),
    "auth_retry_no_refresh": (_s("api", "auth_expired"),
                              _s("auth", "refresh"), _s("api"), _s("fetch")),
    "timeout_whole_retry": (_s("upload", "timeout"), _s("upload", "chunked")),
}


def apply_fixes(traces):
    """Simulate the post-fix world: planted failure modes now recover."""
    fixed = []
    for trace in traces:
        if trace.failure_mode in _FIXES:
            steps = _HEALTHY_PREFIX + _FIXES[trace.failure_mode] + _HEALTHY_SUFFIX
            fixed.append(Trace(trace.trace_id, steps, True, None))
        else:
            fixed.append(trace)
    return fixed
