"""TAGGRAPH-style hierarchical 5W filtering for auditable agent memory.

Trending trigger (22 Dec 2026): TAGGRAPH v2, "Hierarchical 5W Filtering for
Auditable Agent Memory Retrieval" (arXiv:2612.36145). The paper indexes each
preserved interaction with grounded Who / What / When / Where / Why / Extra
tags and makes candidate admission, ranking and whole-body packing explicit,
so every evidence-selection decision can be inspected. It reports, on 325
Qwen-ingested LongMemEval-S-cleaned questions, 84.62% QA accuracy versus
76.62% for BM25, 74.46% for MiniLM dense retrieval and 81.85% for hybrid
(those are the authors' figures, on their setup; some evaluation questions
had informed earlier filter development, which they disclose).

This miniature re-implements the *shape* of that pipeline in pure stdlib
Python, with no LLM and no embeddings:

1. Admission is hierarchical. Coarse facets (Who, When) gate first, then
   Where / What, then Why / Extra. A facet the query does not specify admits
   everything at that stage, and the trace says so.
2. Every memory gets an audit record: the stage that admitted or rejected
   it and the exact reason. Nothing is silently dropped.
3. Admitted memories are ranked by weighted tag agreement plus lexical
   overlap with the query text.
4. Packing is whole-body: a memory is included complete or not at all.
   Bodies are never truncated to fit the reader budget, and a body that
   does not fit is skipped (a smaller lower-ranked body may still fit),
   with the decision recorded.

A keyword-only baseline (TF-IDF cosine over bodies, the lexical family BM25
belongs to) runs on the same synthetic store so the failure mode the paper
targets is visible: distractors that share the query's words but belong to
the wrong person or the wrong week rank highly for the baseline and are
rejected, with a named reason, by the 5W filter.

The synthetic store is deliberately adversarial in that one specific way.
It is not evidence about real LongMemEval performance; it only shows the
mechanism working end to end.
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass, field
from datetime import date, timedelta

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with",
    "was", "were", "is", "are", "at", "by", "from", "that", "this", "it",
}


def tokens(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


@dataclass(frozen=True)
class Memory:
    """One preserved interaction plus its grounded 5W + Extra tags."""

    mem_id: str
    body: str
    who: str
    what: str
    when: date
    where: str
    why: str
    extra: tuple[str, ...] = ()

    @property
    def size(self) -> int:
        """Reader-budget cost, approximated as whitespace tokens."""
        return len(self.body.split())


@dataclass(frozen=True)
class Query:
    """A memory question. Any facet left as None is unconstrained."""

    text: str
    who: str | None = None
    what: str | None = None
    when_from: date | None = None
    when_to: date | None = None
    where: str | None = None
    why: str | None = None
    extra: tuple[str, ...] = ()


@dataclass
class AuditRecord:
    mem_id: str
    admitted: bool
    stage: str          # stage that decided admission, or "admitted"
    reason: str
    score: float = 0.0
    packed: bool = False
    pack_reason: str = ""


# --------------------------------------------------------------------------
# Hierarchical admission
# --------------------------------------------------------------------------

def _stage_checks(mem: Memory, q: Query):
    """Yield (stage, passed, reason) coarse to fine, stopping at first fail."""
    # Stage 1 (coarse): Who.
    if q.who is None:
        yield "who", True, "who unconstrained"
    elif mem.who == q.who:
        yield "who", True, f"who={mem.who} matches"
    else:
        yield "who", False, f"who={mem.who} != query who={q.who}"
        return
    # Stage 2 (coarse): When window.
    if q.when_from is None and q.when_to is None:
        yield "when", True, "when unconstrained"
    elif (q.when_from is None or mem.when >= q.when_from) and (
        q.when_to is None or mem.when <= q.when_to
    ):
        yield "when", True, f"when={mem.when.isoformat()} inside window"
    else:
        yield "when", False, f"when={mem.when.isoformat()} outside window"
        return
    # Stage 3 (mid): Where.
    if q.where is None:
        yield "where", True, "where unconstrained"
    elif mem.where == q.where:
        yield "where", True, f"where={mem.where} matches"
    else:
        yield "where", False, f"where={mem.where} != query where={q.where}"
        return
    # Stage 4 (mid): What.
    if q.what is None:
        yield "what", True, "what unconstrained"
    elif mem.what == q.what:
        yield "what", True, f"what={mem.what} matches"
    else:
        yield "what", False, f"what={mem.what} != query what={q.what}"
        return
    # Stage 5 (fine): Why.
    if q.why is None:
        yield "why", True, "why unconstrained"
    elif mem.why == q.why:
        yield "why", True, f"why={mem.why} matches"
    else:
        yield "why", False, f"why={mem.why} != query why={q.why}"
        return
    # Stage 6 (fine): Extra tags must all be present.
    if not q.extra:
        yield "extra", True, "extra unconstrained"
    elif set(q.extra) <= set(mem.extra):
        yield "extra", True, f"extra {sorted(q.extra)} present"
    else:
        missing = sorted(set(q.extra) - set(mem.extra))
        yield "extra", False, f"extra missing {missing}"
        return


def admit(mem: Memory, q: Query) -> AuditRecord:
    last_stage, last_reason = "admitted", "passed all stages"
    for stage, passed, reason in _stage_checks(mem, q):
        last_stage, last_reason = stage, reason
        if not passed:
            return AuditRecord(mem.mem_id, False, stage, reason)
    return AuditRecord(mem.mem_id, True, "admitted", last_reason)


# --------------------------------------------------------------------------
# Ranking admitted memories
# --------------------------------------------------------------------------

TAG_WEIGHTS = {"who": 3.0, "what": 2.0, "where": 1.5, "why": 1.5}


def rank_score(mem: Memory, q: Query) -> float:
    score = 0.0
    for facet, weight in TAG_WEIGHTS.items():
        wanted = getattr(q, facet)
        if wanted is not None and getattr(mem, facet) == wanted:
            score += weight
    score += 0.75 * len(set(q.extra) & set(mem.extra))
    query_tokens = set(tokens(q.text))
    body_tokens = set(tokens(mem.body))
    if query_tokens:
        score += 2.0 * len(query_tokens & body_tokens) / len(query_tokens)
    # Mild recency tie-break inside an admitted set: newer first.
    score += mem.when.toordinal() / 10_000_000.0
    return score


# --------------------------------------------------------------------------
# Whole-body packing under a reader budget
# --------------------------------------------------------------------------

def retrieve_5w(
    store: list[Memory], q: Query, budget_tokens: int
) -> tuple[list[Memory], list[AuditRecord]]:
    """Admit hierarchically, rank, then pack whole bodies greedily."""
    audit: dict[str, AuditRecord] = {}
    admitted: list[Memory] = []
    for mem in store:
        rec = admit(mem, q)
        audit[mem.mem_id] = rec
        if rec.admitted:
            rec.score = rank_score(mem, q)
            admitted.append(mem)
    admitted.sort(key=lambda m: audit[m.mem_id].score, reverse=True)

    packed: list[Memory] = []
    used = 0
    for mem in admitted:
        rec = audit[mem.mem_id]
        if used + mem.size <= budget_tokens:
            packed.append(mem)
            used += mem.size
            rec.packed = True
            rec.pack_reason = f"packed whole ({mem.size} tokens, {used}/{budget_tokens} used)"
        else:
            # Never truncate: skip this body, keep scanning smaller ones.
            rec.pack_reason = (
                f"skipped whole: {mem.size} tokens would exceed "
                f"budget ({used}/{budget_tokens} used)"
            )
    return packed, [audit[m.mem_id] for m in store]


# --------------------------------------------------------------------------
# Keyword-only baseline (TF-IDF cosine over bodies)
# --------------------------------------------------------------------------

def retrieve_keyword(store: list[Memory], q: Query, k: int) -> list[Memory]:
    docs = [tokens(m.body) for m in store]
    n = len(store)
    df: dict[str, int] = {}
    for doc in docs:
        for tok in set(doc):
            df[tok] = df.get(tok, 0) + 1

    def vec(doc: list[str]) -> dict[str, float]:
        counts: dict[str, int] = {}
        for tok in doc:
            counts[tok] = counts.get(tok, 0) + 1
        return {
            tok: (1 + math.log(c)) * math.log((n + 1) / (df.get(tok, 0) + 1))
            for tok, c in counts.items()
        }

    qv = vec(tokens(q.text))
    qnorm = math.sqrt(sum(v * v for v in qv.values())) or 1.0
    scored = []
    for mem, doc in zip(store, docs):
        dv = vec(doc)
        dnorm = math.sqrt(sum(v * v for v in dv.values())) or 1.0
        cos = sum(qv.get(t, 0.0) * v for t, v in dv.items()) / (qnorm * dnorm)
        scored.append((cos, mem))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [mem for _, mem in scored[:k]]


# --------------------------------------------------------------------------
# Synthetic store: gold memories plus keyword-sharing distractors
# --------------------------------------------------------------------------

PEOPLE = ["Priya", "Marcus", "Elena", "Tom"]
PLACES = ["clinic", "office", "lab", "depot"]
TOPICS = {
    "appointment": ("reschedule", "appointment clinic visit booking slot"),
    "invoice": ("payment", "invoice payment billing amount due"),
    "experiment": ("deadline", "experiment results dataset analysis deadline"),
    "delivery": ("tracking", "delivery parcel tracking shipment arrival"),
}
BASE = date(2026, 11, 2)  # a Monday


def build_store(seed: int = 7, weeks: int = 6) -> list[Memory]:
    """Every person x topic x week gets a memory; bodies share vocabulary
    across people and weeks, so keywords alone cannot separate them."""
    rng = random.Random(seed)
    store: list[Memory] = []
    for week in range(weeks):
        for person in PEOPLE:
            for what, (why, vocab) in TOPICS.items():
                where = PLACES[(PEOPLE.index(person) + week) % len(PLACES)]
                when = BASE + timedelta(days=7 * week + rng.randrange(5))
                body = (
                    f"{person} discussed the {vocab} at the {where}. "
                    f"The {what} note for week {week} records the agreed "
                    f"next step and the reference code {person[:2].upper()}"
                    f"{week}{what[:2].upper()} for follow up."
                )
                store.append(
                    Memory(
                        mem_id=f"{person}-{what}-w{week}",
                        body=body,
                        who=person,
                        what=what,
                        when=when,
                        where=where,
                        why=why,
                        extra=(f"week{week}",),
                    )
                )
    rng.shuffle(store)
    return store


def gold_ids(store: list[Memory], q: Query) -> set[str]:
    """Ground truth by construction: memories matching every set facet."""
    return {m.mem_id for m in store if admit(m, q).admitted}


def evaluate(store: list[Memory], queries: list[Query], budget: int, k: int):
    rows = []
    for q in queries:
        gold = gold_ids(store, q)
        packed, audit = retrieve_5w(store, q, budget)
        baseline = retrieve_keyword(store, q, k)
        packed_ids = {m.mem_id for m in packed}
        base_ids = {m.mem_id for m in baseline}

        def pr(found: set[str]) -> tuple[float, float]:
            precision = len(found & gold) / len(found) if found else 0.0
            recall = len(found & gold) / len(gold) if gold else 0.0
            return precision, recall

        p5, r5 = pr(packed_ids)
        pb, rb = pr(base_ids)
        rows.append(
            {
                "query": q.text,
                "gold": len(gold),
                "audit_records": len(audit),
                "rejected_with_reason": sum(
                    1 for a in audit if not a.admitted and a.reason
                ),
                "packed_tokens": sum(m.size for m in packed),
                "precision_5w": p5,
                "recall_5w": r5,
                "precision_keyword": pb,
                "recall_keyword": rb,
            }
        )
    return rows


def demo_queries() -> list[Query]:
    return [
        Query(
            text="Priya appointment clinic visit booking slot reschedule",
            who="Priya", what="appointment",
            when_from=BASE + timedelta(days=14),
            when_to=BASE + timedelta(days=20),
        ),
        Query(
            text="Marcus invoice payment billing amount due",
            who="Marcus", what="invoice", why="payment",
            when_from=BASE + timedelta(days=7),
            when_to=BASE + timedelta(days=27),
        ),
        Query(
            text="Elena experiment results dataset analysis deadline",
            who="Elena", what="experiment", extra=("week4",),
        ),
        Query(
            text="Tom delivery parcel tracking shipment arrival",
            who="Tom", what="delivery",
            when_from=BASE, when_to=BASE + timedelta(days=13),
        ),
    ]


def main() -> None:
    store = build_store()
    queries = demo_queries()
    budget, k = 220, 5
    print(f"store: {len(store)} memories, budget {budget} tokens, baseline top-{k}")
    for row in evaluate(store, queries, budget, k):
        print(
            f"- {row['query'][:52]:<52} gold={row['gold']} "
            f"5W P={row['precision_5w']:.2f} R={row['recall_5w']:.2f} | "
            f"keyword P={row['precision_keyword']:.2f} "
            f"R={row['recall_keyword']:.2f} | "
            f"packed={row['packed_tokens']} tokens, "
            f"audit={row['audit_records']} records, "
            f"{row['rejected_with_reason']} rejections with reasons"
        )

    # Show one full audit slice: why the top keyword hit can be wrong.
    q = queries[0]
    packed, audit = retrieve_5w(store, q, budget)
    print("\nFirst query, packed evidence:")
    for mem in packed:
        print(f"  [{mem.mem_id}] {mem.body}")
    print("Sample rejections (stage: reason):")
    shown = 0
    for rec in audit:
        if not rec.admitted and shown < 4:
            print(f"  {rec.mem_id}: {rec.stage}: {rec.reason}")
            shown += 1
    baseline_top = retrieve_keyword(store, q, 3)
    print("Keyword baseline top-3 (note wrong person/week distractors):")
    for mem in baseline_top:
        print(f"  [{mem.mem_id}] who={mem.who} when={mem.when.isoformat()}")


if __name__ == "__main__":
    main()
