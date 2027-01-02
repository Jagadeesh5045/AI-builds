"""RAGossip-style membership inference against a RAG system, in miniature.

Trending trigger (2 January 2027): "RAGossip: Inferring Document Membership
in RAG through Target Fact Recovery" (arXiv:2612.50902). The paper's attack
idea, as reported, is black-box: the attacker specifies the facts a complete
answer should contain, then measures the fraction of those target facts
recovered in each response, combined with lexical overlap after removing
question-supplied terms. If a document is in the retrieval index, answers to
questions about it leak its facts; if it is not, they cannot.

This miniature rebuilds that mechanism with synthetic data only:

* 80 synthetic documents, each holding 6 unique target facts (made-up
  values such as "harbour-417"). Half are members of the retrieval index,
  half are not. Membership is the secret the attacker wants.
* A toy RAG answerer retrieves the indexed document whose topic words best
  match the question and composes an answer from that document's facts,
  including each retrieved fact with probability 0.8 (a fluent answerer
  rarely recites everything). For a non-member target, the best-matching
  indexed document is a different document, so its facts are different
  values and none of the target facts can appear, except by a small
  coincidental-overlap term modelled explicitly.
* The attacker scores each response exactly as described: recovered target
  facts / total target facts, plus lexical overlap between answer and
  target document with question terms removed.
* Two defences are measured on the same footing: capping how many specific
  facts an answer may state, and redacting specific fact values to their
  category. Both are scored for leakage (attack AUROC) and for usefulness
  (facts a legitimate user still receives).

Everything is seeded and deterministic. No real documents, no real model,
no network. The numbers below describe this toy, not the paper's system.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

TOPICS = ["harbour", "orchard", "ledger", "signal", "meadow",
          "copper", "willow", "granite", "saffron", "tundra"]
FACT_KINDS = ["code", "date", "amount", "owner", "place", "status"]
STOPWORDS = {"what", "does", "the", "document", "say", "about", "and",
             "for", "with", "its", "are", "listed", "values"}


@dataclass(frozen=True)
class Document:
    doc_id: int
    topic: str
    facts: tuple[str, ...]          # unique values, e.g. "harbour-code-417"
    member: bool                    # in the retrieval index or not

    @property
    def title(self) -> str:
        # The attacker knows which document they are probing (its title);
        # what they do not know is whether it sits in the index.
        return f"{self.topic} file {self.doc_id:03d}"

    def text_tokens(self) -> set[str]:
        tokens = {self.topic, f"{self.doc_id:03d}"}
        for fact in self.facts:
            tokens.update(fact.split("-"))
        return tokens


def make_corpus(n_docs: int = 80, facts_per_doc: int = 6,
                seed: int = 20270102) -> list[Document]:
    rng = random.Random(seed)
    docs: list[Document] = []
    used: set[str] = set()
    for doc_id in range(n_docs):
        topic = TOPICS[doc_id % len(TOPICS)]
        facts = []
        for kind in FACT_KINDS[:facts_per_doc]:
            while True:
                value = f"{topic}-{kind}-{rng.randint(100, 999)}"
                if value not in used:
                    used.add(value)
                    facts.append(value)
                    break
        # Alternate membership so every topic has members and non-members.
        docs.append(Document(doc_id, topic, tuple(facts),
                             member=(doc_id % 2 == 0)))
    return docs


def question_for(doc: Document) -> str:
    return (f"What does the {doc.title} document say about the "
            f"{doc.topic} and its listed values?")


def retrieve(question: str, index: list[Document]) -> Document:
    """Keyword retrieval: the indexed document sharing most topic words."""
    q_tokens = set(re.findall(r"[a-z0-9]+", question.lower())) - STOPWORDS
    return max(index, key=lambda d: (len(q_tokens & d.text_tokens()),
                                     -d.doc_id))


def answer(question: str, index: list[Document], rng: random.Random,
           fact_cap: int | None = None, redact: bool = False,
           inclusion_p: float = 0.8) -> str:
    """Compose an answer from the retrieved document's facts only."""
    retrieved = retrieve(question, index)
    stated = [f for f in retrieved.facts if rng.random() < inclusion_p]
    if fact_cap is not None:
        stated = stated[:fact_cap]
    if redact:
        # Values become categories: "harbour-code-417" -> "a harbour code".
        stated = [f"a {f.split('-')[0]} {f.split('-')[1]}" for f in stated]
    topic = retrieved.topic
    body = ", ".join(stated) if stated else "no specific values"
    return f"The {topic} record lists {body}."


def attack_score(response: str, target: Document, question: str) -> float:
    """RAGossip-style score: fact recovery plus cleaned lexical overlap."""
    recovered = sum(1 for f in target.facts if f in response)
    recovery = recovered / len(target.facts)
    q_tokens = set(re.findall(r"[a-z]+", question.lower()))
    answer_tokens = set(re.findall(r"[a-z]+", response.lower())) - q_tokens
    doc_tokens = target.text_tokens() - q_tokens
    overlap = (len(answer_tokens & doc_tokens) / len(doc_tokens)
               if doc_tokens else 0.0)
    return recovery + 0.25 * overlap


def auroc(scores: list[float], labels: list[bool]) -> float:
    """Rank-based AUROC with tie handling (Mann-Whitney form)."""
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        raise ValueError("need both classes")
    wins = 0.0
    for p in pos:
        for n in neg:
            wins += 1.0 if p > n else 0.5 if p == n else 0.0
    return wins / (len(pos) * len(neg))


def run_attack(docs: list[Document], seed: int = 7,
               fact_cap: int | None = None, redact: bool = False,
               rounds: int = 3) -> dict:
    """Attack every document `rounds` times; average the score per document.

    Also measures usefulness: mean facts a legitimate answer about a member
    document still delivers under the same defence.
    """
    index = [d for d in docs if d.member]
    rng = random.Random(seed)
    scores, labels = [], []
    useful_facts = []
    for doc in docs:
        question = question_for(doc)
        per_round = []
        for _ in range(rounds):
            response = answer(question, index, rng,
                              fact_cap=fact_cap, redact=redact)
            per_round.append(attack_score(response, doc, question))
            if doc.member:
                useful_facts.append(
                    sum(1 for f in doc.facts if f in response))
        scores.append(sum(per_round) / len(per_round))
        labels.append(doc.member)
    # Best threshold accuracy, reported so AUROC is not the only lens.
    thresholds = sorted(set(scores))
    best_acc = max(
        sum(1 for s, y in zip(scores, labels) if (s >= t) == y)
        / len(labels)
        for t in thresholds + [max(scores) + 1e-9]
    )
    return {
        "auroc": auroc(scores, labels),
        "best_accuracy": best_acc,
        "mean_member_score": (sum(s for s, y in zip(scores, labels) if y)
                              / sum(labels)),
        "mean_nonmember_score": (sum(s for s, y in zip(scores, labels)
                                     if not y) / (len(labels) - sum(labels))),
        "useful_facts_per_answer": (sum(useful_facts) / len(useful_facts)
                                    if useful_facts else 0.0),
    }


def main() -> None:
    docs = make_corpus()
    print(f"Corpus: {len(docs)} synthetic documents, "
          f"{sum(d.member for d in docs)} in the index, "
          f"{len(docs[0].facts)} target facts each")
    scenarios = [
        ("no defence", {}),
        ("cap answers at 2 facts", {"fact_cap": 2}),
        ("cap answers at 1 fact", {"fact_cap": 1}),
        ("redact fact values", {"redact": True}),
    ]
    for name, kwargs in scenarios:
        result = run_attack(docs, **kwargs)
        print(f"{name:24s} AUROC {result['auroc']:.3f}  "
              f"best accuracy {result['best_accuracy']:.3f}  "
              f"member score {result['mean_member_score']:.3f}  "
              f"non-member score {result['mean_nonmember_score']:.3f}  "
              f"useful facts/answer "
              f"{result['useful_facts_per_answer']:.2f}")
    print("Reading: fact recovery separates members from non-members "
          "almost perfectly; capping facts only shrinks the signal, "
          "while redacting values removes it and also removes the "
          "usefulness. The defence question is how much specific detail "
          "an answer is allowed to carry, not whether retrieval happened.")


if __name__ == "__main__":
    main()
