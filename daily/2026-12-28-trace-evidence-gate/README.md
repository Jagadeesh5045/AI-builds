# TRACE-style evidence gate for RAG claims

A miniature of the idea behind TRACE (Trustworthy Retrieval-Augmented
Classroom Evidence), published 28 December 2026:
https://www.mdpi.com/2076-3417/17/1/264

TRACE separates three kinds of generated claim, because each deserves a
different level of trust:

- **Observable facts** that can be checked directly against evidence.
- **Rule-based derived evidence**, computed from observations by a stated
  rule.
- **Interpretive judgements**, where the human (in the paper, the
  teacher) keeps authority and the system only assembles evidence.

In the paper's simulation (their figures, not reproduced here), TRACE at
Top-k = 8 reached a Fact Consistency Rate of 1.0000, an Unsupported Claim
Rate of 0.0000 and an Evidence Traceability Rate of 1.0000 for retained
claims, with retention around 0.93.

## What this demo does

Standard library only, synthetic data. Fifteen synthetic
collaborative-learning sessions produce 105 claims in a fixed mix: correct
facts, misstated facts carrying real citations, correct and wrong derived
claims, interpretive judgements with evidence, and unsupported claims with
no citation. Three strategies see the same claims:

1. **Direct generation** retains everything.
2. **Conventional RAG** retains anything with a resolvable citation.
3. **TRACE-style gate** checks fact values against the cited evidence,
   recomputes derived claims with named deterministic rules (unknown
   rules fail closed), drops anything citing missing evidence, and routes
   interpretive claims to a human review queue instead of showing them as
   findings.

## Results (this demo, seed 28)

| strategy | FCR | UCR | ETR | retained | to review |
|---|---|---|---|---|---|
| direct generation | 0.500 | 0.571 | 0.857 | 1.000 | 0.000 |
| conventional RAG | 0.667 | 0.500 | 1.000 | 0.857 | 0.000 |
| TRACE-style gate | 1.000 | 0.000 | 1.000 | 0.429 | 0.143 |

The honest caveat: retention is low here by construction, because the
synthetic mix is deliberately adversarial (only 3 of every 7 claims are
sound). The point is the trade, not the level. Conventional RAG fixes
traceability (ETR 1.000) yet still shows every misstated number and every
judgement dressed as a finding, because a citation proves a passage was
retrieved, not that the claim matches it. The per-type gate is what closes
that gap, at the cost of dropping or deferring claims a citation-only
check would have waved through.

## Run

```bash
python3 trace_evidence_gate.py
python3 -m unittest -v   # 14 tests
```

## Where this applies beyond classrooms

Any RAG surface that reports on people or operations has the same three
claim types: observed values (check them), computed indicators (name the
rule and recompute), and judgements (route to a human with the evidence
attached). Splitting the gate by claim type is cheaper than a second LLM
judge and fails closed by default.
