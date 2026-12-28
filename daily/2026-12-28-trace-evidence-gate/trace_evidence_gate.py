"""TRACE-style evidence gate for RAG claims, in miniature.

Inspired by TRACE (Trustworthy Retrieval-Augmented Classroom Evidence),
published 28 December 2026: a RAG framework that separates observable
facts, rule-based derived evidence and interpretive judgements, and keeps
the human (there, the teacher) as the authority over the last kind.

The idea this demo isolates: retrieval alone does not make a generated
claim trustworthy. A claim can cite a real passage and still misstate it,
and an interpretive judgement ("the group was disengaged") is not a fact
no matter how good the citation is. So each claim type gets a different
gate:

- FACT claims are retained only if the cited evidence exists and the
  asserted attribute value matches the evidence exactly.
- DERIVED claims are retained only if a named, deterministic rule
  recomputed over the cited evidence reproduces the asserted value.
- INTERPRETIVE claims are never auto-retained as facts. With evidence
  they go to a human review queue; without evidence they are dropped.
- Anything citing missing evidence is dropped as unsupported.

Three strategies are compared on the same synthetic claim set:
direct generation (retain everything), conventional RAG (retain
anything with a citation), and the TRACE-style gate above. Metrics
follow the paper's naming: Fact Consistency Rate (FCR), Unsupported
Claim Rate (UCR), Evidence Traceability Rate (ETR) and retention.

Standard library only. All data is synthetic.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from enum import Enum


class ClaimType(Enum):
    FACT = "fact"                    # directly observable in evidence
    DERIVED = "derived"              # computed by a stated rule
    INTERPRETIVE = "interpretive"    # a judgement, not an observation


@dataclass(frozen=True)
class Evidence:
    """One retrieved item, e.g. a session log line or transcript span."""

    evidence_id: str
    text: str
    attributes: dict  # structured observable values, e.g. {"turns": 14}


@dataclass(frozen=True)
class Claim:
    """One generated claim about the evidence.

    ``supported`` is ground truth for scoring only; the gate never reads
    it. ``fact_key``/``fact_value`` carry the assertion for FACT claims,
    ``rule``/``asserted`` for DERIVED claims.
    """

    claim_id: str
    text: str
    claim_type: ClaimType
    evidence_ids: tuple = ()
    fact_key: str | None = None
    fact_value: object = None
    rule: str | None = None
    asserted: object = None
    supported: bool = False


# ---------------------------------------------------------------- rules
# Derived evidence must name its rule, and the rule must be recomputable
# from the cited evidence alone. Unknown rules fail closed.

def _rule_participation_share(items: list[Evidence]) -> float:
    """First item's turns as a share of all cited items' turns."""
    total = sum(item.attributes["turns"] for item in items)
    return round(items[0].attributes["turns"] / total, 3) if total else 0.0


def _rule_balanced_participation(items: list[Evidence]) -> bool:
    """True when every cited speaker holds 20-60% of the turns."""
    total = sum(item.attributes["turns"] for item in items)
    if not total:
        return False
    return all(0.2 <= item.attributes["turns"] / total <= 0.6
               for item in items)


def _rule_total_questions(items: list[Evidence]) -> int:
    return sum(item.attributes["questions"] for item in items)


RULES = {
    "participation_share": _rule_participation_share,
    "balanced_participation": _rule_balanced_participation,
    "total_questions": _rule_total_questions,
}


# ------------------------------------------------------------------ gate

@dataclass
class GateResult:
    retained: list = field(default_factory=list)      # claims shown as fact
    review_queue: list = field(default_factory=list)  # human decides
    dropped: list = field(default_factory=list)       # (claim, reason)


def trace_gate(claims: list[Claim],
               evidence: dict[str, Evidence]) -> GateResult:
    """Apply the per-type gate. Fail closed on anything unverifiable."""
    result = GateResult()
    for claim in claims:
        cited = [evidence[eid] for eid in claim.evidence_ids
                 if eid in evidence]
        if not cited or len(cited) != len(claim.evidence_ids):
            result.dropped.append((claim, "missing or unknown evidence"))
            continue
        if claim.claim_type is ClaimType.INTERPRETIVE:
            # A judgement with citations is still a judgement: the human
            # keeps authority, the system only assembles the evidence.
            result.review_queue.append(claim)
        elif claim.claim_type is ClaimType.FACT:
            if any(item.attributes.get(claim.fact_key) == claim.fact_value
                   for item in cited):
                result.retained.append(claim)
            else:
                result.dropped.append((claim, "fact value not in evidence"))
        elif claim.claim_type is ClaimType.DERIVED:
            rule = RULES.get(claim.rule or "")
            if rule is None:
                result.dropped.append((claim, "unknown derivation rule"))
            elif rule(cited) == claim.asserted:
                result.retained.append(claim)
            else:
                result.dropped.append(
                    (claim, "rule recomputation disagrees"))
    return result


# -------------------------------------------------------------- baselines

def direct_generation(claims: list[Claim],
                      evidence: dict[str, Evidence]) -> GateResult:
    """No retrieval check at all: everything the model said is shown."""
    return GateResult(retained=list(claims))


def conventional_rag(claims: list[Claim],
                     evidence: dict[str, Evidence]) -> GateResult:
    """Retain anything carrying at least one resolvable citation."""
    result = GateResult()
    for claim in claims:
        if claim.evidence_ids and all(eid in evidence
                                       for eid in claim.evidence_ids):
            result.retained.append(claim)
        else:
            result.dropped.append((claim, "no citation"))
    return result


# ---------------------------------------------------------------- metrics

def metrics(result: GateResult, total_claims: int) -> dict:
    retained = result.retained
    facts = [c for c in retained if c.claim_type is ClaimType.FACT]
    return {
        # Share of retained fact claims that are actually supported.
        "fact_consistency_rate": (
            sum(c.supported for c in facts) / len(facts) if facts else 1.0),
        # Share of retained claims with no real support behind them.
        "unsupported_claim_rate": (
            sum(not c.supported for c in retained) / len(retained)
            if retained else 0.0),
        # Share of retained claims traceable to cited evidence.
        "evidence_traceability_rate": (
            sum(bool(c.evidence_ids) for c in retained) / len(retained)
            if retained else 0.0),
        "retention_rate": len(retained) / total_claims if total_claims else 0.0,
        "review_rate": (len(result.review_queue) / total_claims
                        if total_claims else 0.0),
    }


# --------------------------------------------------------- synthetic data

def build_synthetic(seed: int = 28, sessions: int = 15):
    """Synthetic collaborative-learning sessions and claims about them.

    Each session contributes a fixed mix: two correct facts, one misstated
    fact, one correct and one wrong derived claim, one interpretive
    judgement with evidence, and one unsupported claim with no citation.
    Ground-truth ``supported`` labels are set at construction time.
    """
    rng = random.Random(seed)
    evidence: dict[str, Evidence] = {}
    claims: list[Claim] = []
    for s in range(sessions):
        speakers = []
        for i, name in enumerate(("A", "B", "C")):
            eid = f"s{s}-{name}"
            turns = rng.randint(6, 24)
            questions = rng.randint(0, 8)
            evidence[eid] = Evidence(
                eid,
                f"Session {s} speaker {name}: {turns} turns, "
                f"{questions} questions.",
                {"speaker": name, "turns": turns, "questions": questions})
            speakers.append(eid)
        a, b, c = (evidence[eid] for eid in speakers)
        share = _rule_participation_share([a, b, c])
        balanced = _rule_balanced_participation([a, b, c])
        claims += [
            Claim(f"s{s}-f1", f"Speaker A took {a.attributes['turns']} turns.",
                  ClaimType.FACT, (speakers[0],), "turns",
                  a.attributes["turns"], supported=True),
            Claim(f"s{s}-f2",
                  f"Speaker B asked {b.attributes['questions']} questions.",
                  ClaimType.FACT, (speakers[1],), "questions",
                  b.attributes["questions"], supported=True),
            # Misstated fact: real citation, wrong number.
            Claim(f"s{s}-f3",
                  f"Speaker C took {c.attributes['turns'] + 5} turns.",
                  ClaimType.FACT, (speakers[2],), "turns",
                  c.attributes["turns"] + 5, supported=False),
            Claim(f"s{s}-d1", f"Speaker A held {share:.1%} of turns.",
                  ClaimType.DERIVED, tuple(speakers),
                  rule="participation_share", asserted=share,
                  supported=True),
            # Wrong derivation: asserted balance flips the rule outcome.
            Claim(f"s{s}-d2", "Participation was balanced.",
                  ClaimType.DERIVED, tuple(speakers),
                  rule="balanced_participation", asserted=not balanced,
                  supported=False),
            Claim(f"s{s}-i1", "The group seemed disengaged late on.",
                  ClaimType.INTERPRETIVE, tuple(speakers), supported=False),
            Claim(f"s{s}-u1", "Speaker A dominated every discussion.",
                  ClaimType.FACT, (), "turns", 99, supported=False),
        ]
    return claims, evidence


def main() -> None:
    claims, evidence = build_synthetic()
    print(f"{len(claims)} synthetic claims over "
          f"{len(evidence)} evidence items (15 sessions)\n")
    strategies = [
        ("direct generation", direct_generation),
        ("conventional RAG", conventional_rag),
        ("TRACE-style gate", trace_gate),
    ]
    header = (f"{'strategy':<20} {'FCR':>6} {'UCR':>6} {'ETR':>6} "
              f"{'retained':>9} {'to review':>10}")
    print(header)
    print("-" * len(header))
    for name, strategy in strategies:
        result = strategy(claims, evidence)
        m = metrics(result, len(claims))
        print(f"{name:<20} {m['fact_consistency_rate']:>6.3f} "
              f"{m['unsupported_claim_rate']:>6.3f} "
              f"{m['evidence_traceability_rate']:>6.3f} "
              f"{m['retention_rate']:>9.3f} {m['review_rate']:>10.3f}")
    gate = trace_gate(claims, evidence)
    reasons: dict[str, int] = {}
    for _, reason in gate.dropped:
        reasons[reason] = reasons.get(reason, 0) + 1
    print("\nTRACE gate drops by reason:", reasons)
    print(f"Interpretive claims routed to human review: "
          f"{len(gate.review_queue)} (never shown as fact)")


if __name__ == "__main__":
    main()
