"""Answer-space-guided information acquisition: a SCOPE miniature.

Inspired by SCOPE (Guan and Deng, arXiv:2612.50002, submitted 31 Dec 2026),
which separates two decisions an LLM agent usually makes by feel: what to ask
next, and when to stop asking. SCOPE translates task rules into executable
constraints, keeps the set of answers still consistent with the evidence, asks
questions that distinguish those answers, and stops as soon as only one answer
remains, even if some facts are still unknown.

This stdlib-only miniature reproduces that mechanism on a synthetic,
exhaustive task so every number can be checked exactly:

* A hidden "world" is 8 binary facts about a support case (for example,
  whether the customer is on a paid plan, whether data loss occurred).
* The required answer is one of 6 handling routes, decided by a fixed rule
  over the facts. Many worlds share the same route, so the answer can become
  certain long before every fact is known.
* An agent may ask yes/no questions, one fact at a time. After each answer a
  solver recomputes which worlds, and therefore which routes, remain
  consistent with everything heard so far.

Policies compared over all 256 worlds (no sampling, no randomness):

1. ``scope``       - ask the question with the largest expected reduction in
                     answer entropy; stop when one route remains.
2. ``fact_first``  - same greedy choice, but stop only when one *world*
                     remains (every relevant fact pinned down).
3. ``random_ask``  - ask facts in a fixed shuffled order; solver stopping.
4. ``early_guess`` - ask 2 greedy questions, then guess the most likely
                     remaining route (a stand-in for an agent that feels
                     confident before the evidence supports an answer).
5. ``fixed_six``   - always ask exactly 6 greedy questions, then answer,
                     whether or not the route was already certain.

Metrics: mean questions asked, answer accuracy, evidence-supported completion
(the answer was the only route consistent with the evidence when given), and
wasted questions asked after the route was already determined.

Run:  python3 scope_agent.py
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

# --------------------------------------------------------------------------
# Task definition: 8 binary facts, 6 possible routes.
# --------------------------------------------------------------------------

FACTS = (
    "paid_plan",
    "data_loss",
    "security_risk",
    "billing_dispute",
    "outage_affecting_many",
    "within_warranty",
    "repeat_issue",
    "vip_account",
)

ROUTES = (
    "security_escalation",
    "data_recovery",
    "service_outage",
    "billing_review",
    "warranty_repair",
    "standard_support",
)


def route_for(world: tuple[bool, ...]) -> str:
    """The task rule: facts in, exactly one handling route out.

    Priority order matters: a security risk outranks everything, data loss
    outranks an outage, and so on. Because lower-priority facts cannot change
    the route once a higher-priority one fires, most worlds are decided by a
    subset of their facts.
    """
    f = dict(zip(FACTS, world))
    if f["security_risk"]:
        return "security_escalation"
    if f["data_loss"]:
        return "data_recovery"
    if f["outage_affecting_many"]:
        return "service_outage"
    if f["billing_dispute"] and f["paid_plan"]:
        return "billing_review"
    if f["within_warranty"] and not f["repeat_issue"]:
        return "warranty_repair"
    return "standard_support"


ALL_WORLDS: tuple[tuple[bool, ...], ...] = tuple(
    tuple(bool((n >> i) & 1) for i in range(len(FACTS))) for n in range(256)
)


# --------------------------------------------------------------------------
# The solver: which worlds / routes are still consistent with the evidence?
# --------------------------------------------------------------------------


def consistent_worlds(known: dict[int, bool]) -> list[tuple[bool, ...]]:
    """Every world that agrees with all answers heard so far."""
    return [w for w in ALL_WORLDS if all(w[i] == v for i, v in known.items())]


def consistent_routes(known: dict[int, bool]) -> Counter:
    """Route counts over the consistent worlds (uniform prior over worlds)."""
    return Counter(route_for(w) for w in consistent_worlds(known))


def _entropy(counts: Counter) -> float:
    total = sum(counts.values())
    if total == 0:
        return 0.0
    return -sum((c / total) * math.log2(c / total) for c in counts.values() if c)


def expected_answer_entropy_gain(known: dict[int, bool], fact: int) -> float:
    """Expected drop in route entropy from asking about ``fact``.

    This is the answer-space criterion: a question is valuable only insofar
    as its possible answers split the *routes* still in play. A fact that
    distinguishes worlds but never changes the route scores zero.
    """
    worlds = consistent_worlds(known)
    if not worlds:
        return 0.0
    base = _entropy(Counter(route_for(w) for w in worlds))
    expected = 0.0
    for value in (False, True):
        branch = [w for w in worlds if w[fact] == value]
        if branch:
            expected += (len(branch) / len(worlds)) * _entropy(
                Counter(route_for(w) for w in branch)
            )
    return base - expected


def greedy_question(known: dict[int, bool]) -> int | None:
    """Unasked fact with the largest expected answer-entropy gain.

    Ties break by fact order so runs are deterministic. Returns None when
    every fact has been asked.
    """
    unasked = [i for i in range(len(FACTS)) if i not in known]
    if not unasked:
        return None
    return max(unasked, key=lambda i: (expected_answer_entropy_gain(known, i), -i))


# --------------------------------------------------------------------------
# Policies
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Episode:
    questions: int
    answer: str
    correct: bool
    evidence_supported: bool  # answer was the only consistent route
    wasted: int  # questions asked after the route was already certain


def _episode(world, known, answer, wasted) -> Episode:
    routes = consistent_routes(known)
    return Episode(
        questions=len(known),
        answer=answer,
        correct=answer == route_for(world),
        evidence_supported=len(routes) == 1 and answer in routes,
        wasted=wasted,
    )


def run_scope(world) -> Episode:
    """Greedy answer-space questions; stop when one route remains."""
    known: dict[int, bool] = {}
    while len(consistent_routes(known)) > 1:
        fact = greedy_question(known)
        assert fact is not None  # one world left means one route left
        known[fact] = world[fact]
    return _episode(world, known, next(iter(consistent_routes(known))), wasted=0)


def run_fact_first(world) -> Episode:
    """Same questions, but keep asking until the exact world is known."""
    known: dict[int, bool] = {}
    wasted = 0
    while len(consistent_worlds(known)) > 1:
        if len(consistent_routes(known)) == 1:
            wasted += 1
        fact = greedy_question(known)
        if fact is None:
            break
        known[fact] = world[fact]
    return _episode(world, known, route_for(world), wasted=wasted)


# A fixed "shuffled" order, standing in for unguided question choice while
# keeping the run deterministic and exhaustive.
RANDOM_ORDER = (6, 0, 4, 1, 7, 2, 5, 3)


def run_random_ask(world) -> Episode:
    """Unguided question order, but still solver stopping."""
    known: dict[int, bool] = {}
    for fact in RANDOM_ORDER:
        if len(consistent_routes(known)) == 1:
            break
        known[fact] = world[fact]
    return _episode(world, known, next(iter(consistent_routes(known))), wasted=0)


def run_early_guess(world, budget: int = 2) -> Episode:
    """Ask a couple of questions, then guess the most likely route."""
    known: dict[int, bool] = {}
    for _ in range(budget):
        if len(consistent_routes(known)) == 1:
            break
        fact = greedy_question(known)
        assert fact is not None
        known[fact] = world[fact]
    routes = consistent_routes(known)
    guess = routes.most_common(1)[0][0]
    return _episode(world, known, guess, wasted=0)


def run_fixed_budget(world, budget: int = 6) -> Episode:
    """Always ask exactly ``budget`` questions, certain or not."""
    known: dict[int, bool] = {}
    wasted = 0
    for _ in range(budget):
        if len(consistent_routes(known)) == 1:
            wasted += 1
        fact = greedy_question(known)
        if fact is None:
            break
        known[fact] = world[fact]
    routes = consistent_routes(known)
    answer = routes.most_common(1)[0][0]
    return _episode(world, known, answer, wasted=wasted)


POLICIES = {
    "scope (answer-space, solver stop)": run_scope,
    "fact_first (stop at one world)": run_fact_first,
    "random_ask (unguided, solver stop)": run_random_ask,
    "early_guess (2 questions, then guess)": run_early_guess,
    "fixed_six (always 6 questions)": run_fixed_budget,
}


@dataclass(frozen=True)
class Summary:
    policy: str
    mean_questions: float
    max_questions: int
    accuracy: float
    evidence_supported: float
    mean_wasted: float


def evaluate(policy) -> Summary:
    episodes = [policy(w) for w in ALL_WORLDS]
    n = len(episodes)
    return Summary(
        policy="",
        mean_questions=sum(e.questions for e in episodes) / n,
        max_questions=max(e.questions for e in episodes),
        accuracy=sum(e.correct for e in episodes) / n,
        evidence_supported=sum(e.evidence_supported for e in episodes) / n,
        mean_wasted=sum(e.wasted for e in episodes) / n,
    )


def main() -> None:
    route_counts = Counter(route_for(w) for w in ALL_WORLDS)
    print(f"{len(ALL_WORLDS)} worlds, {len(FACTS)} binary facts, "
          f"{len(ROUTES)} routes")
    print("route distribution:", dict(sorted(route_counts.items())))
    print()
    header = (f"{'policy':<42} {'mean Q':>7} {'max Q':>6} "
              f"{'accuracy':>9} {'evid.-supp.':>12} {'wasted Q':>9}")
    print(header)
    print("-" * len(header))
    for name, policy in POLICIES.items():
        s = evaluate(policy)
        print(f"{name:<42} {s.mean_questions:>7.2f} {s.max_questions:>6} "
              f"{s.accuracy:>9.3f} {s.evidence_supported:>12.3f} "
              f"{s.mean_wasted:>9.2f}")

    # One worked trace: a security risk decides the route immediately, so
    # SCOPE stops while 7 of 8 facts are still unknown.
    world = (True, False, True, True, False, True, False, True)
    known: dict[int, bool] = {}
    print("\nTrace for world", dict(zip(FACTS, world)))
    print("true route:", route_for(world))
    while len(consistent_routes(known)) > 1:
        fact = greedy_question(known)
        known[fact] = world[fact]
        print(f"  ask {FACTS[fact]} -> {world[fact]}; "
              f"routes left: {sorted(consistent_routes(known))}")
    print(f"  stop after {len(known)} question(s); "
          f"{len(FACTS) - len(known)} facts never asked")


if __name__ == "__main__":
    main()
