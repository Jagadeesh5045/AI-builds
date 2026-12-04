"""Claim-level verification of an answer against its source chunks."""

from dataclasses import dataclass, field

from .index import TfidfIndex
from .text import extract_citations, split_sentences, strip_citations

SUPPORTED_THRESHOLD = 0.30
WEAK_THRESHOLD = 0.15


@dataclass
class ClaimResult:
    claim: str
    verdict: str  # "supported", "weak" or "unsupported"
    best_source: int  # 1-based index of the best matching source, 0 if none
    best_score: float
    cited_sources: list = field(default_factory=list)
    cited_score: float = 0.0
    citation_mismatch: bool = False


def verify_answer(answer, sources):
    """Verify every sentence-length claim in answer against sources.

    Returns a list of ClaimResult, one per sentence in the answer.
    """
    index = TfidfIndex(sources)
    results = []
    for sentence in split_sentences(answer):
        cited = extract_citations(sentence)
        clean = strip_citations(sentence)
        scores = index.score(clean)
        best_pos = max(range(len(scores)), key=lambda i: scores[i]) if scores else -1
        best_score = scores[best_pos] if best_pos >= 0 else 0.0

        if best_score >= SUPPORTED_THRESHOLD:
            verdict = "supported"
        elif best_score >= WEAK_THRESHOLD:
            verdict = "weak"
        else:
            verdict = "unsupported"

        cited_score = 0.0
        mismatch = False
        if cited:
            valid = [c - 1 for c in cited if 0 < c <= len(scores)]
            if valid:
                cited_score = max(scores[i] for i in valid)
                # The citation points at a chunk that does not support the
                # claim, while another chunk clearly does.
                if cited_score < WEAK_THRESHOLD and best_score >= SUPPORTED_THRESHOLD:
                    mismatch = True

        results.append(
            ClaimResult(
                claim=clean,
                verdict=verdict,
                best_source=best_pos + 1 if best_pos >= 0 else 0,
                best_score=round(best_score, 4),
                cited_sources=cited,
                cited_score=round(cited_score, 4),
                citation_mismatch=mismatch,
            )
        )
    return results


def summarise(results):
    """Count verdicts in a list of ClaimResult."""
    counts = {"supported": 0, "weak": 0, "unsupported": 0, "citation_mismatch": 0}
    for r in results:
        counts[r.verdict] += 1
        if r.citation_mismatch:
            counts["citation_mismatch"] += 1
    return counts
