"""Faithful or silent: a miniature of RAG abstention behaviour.

Motivated by the 18 Dec 2026 arXiv paper "Faithful or Silent? Evaluating
Retrieval Design and Abstention Behavior in Medical Retrieval-Augmented
Generation" (arXiv:2612.28091), which makes unanswerability verifiable by
holding the gold evidence passages out of the corpus, then measures accuracy
on answerable questions jointly with the false-answer rate on held-out ones.
Its headline finding: the safe-failure frontier is not flat, and stronger
dense retrieval can raise the false-answer rate because false answers track
topical similarity rather than evidential support.

This stdlib-only miniature reproduces that mechanism on a synthetic corpus:

* 20 fictional drugs, each with two facts IN the corpus (dose, monitoring)
  and one fact HELD OUT (an interaction with a partner drug that appears
  nowhere in the corpus). The held-out questions are therefore certified
  unanswerable, exactly as in the paper's construction.
* Two retrievers: sparse TF-IDF cosine (exact tokens) and a "dense" stand-in
  that maps words to concepts (synonyms, drug class, safety/monitoring
  vocabulary), so a held-out question can match a topically related passage
  strongly even though the evidence is absent.
* Two answering policies: a score-only gate (answer if the top retrieval
  score clears a threshold) and a support gate (additionally require the
  retrieved passage to actually mention the attribute being asked about).

No real medical facts are used; every drug, condition and dose is invented.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

# --------------------------------------------------------------------------
# Synthetic corpus
# --------------------------------------------------------------------------

# (drug, class, condition, dose, monitoring marker, held-out partner)
DRUGS = [
    ("velmora", "kinase inhibitor", "chronic myeloid leukaemia", "400 mg daily", "liver enzymes", "zorapine"),
    ("talprine", "beta blocker", "hypertension", "50 mg twice daily", "heart rate", "melvaxin"),
    ("corvanta", "statin", "hypercholesterolaemia", "20 mg at night", "muscle pain", "druvostin"),
    ("nexalide", "anticoagulant", "atrial fibrillation", "5 mg twice daily", "bleeding signs", "paltorim"),
    ("ospramin", "antidepressant", "major depression", "30 mg daily", "mood changes", "velquine"),
    ("franodol", "antibiotic", "community pneumonia", "500 mg three times daily", "kidney function", "astromel"),
    ("guravine", "antiviral", "chronic hepatitis", "300 mg daily", "viral load", "kenzopril"),
    ("helvostin", "diuretic", "heart failure", "40 mg daily", "potassium levels", "brimadol"),
    ("iskaprine", "anticonvulsant", "epilepsy", "250 mg twice daily", "seizure diary", "tolvaxin"),
    ("jarnomide", "immunosuppressant", "renal transplant", "2 mg twice daily", "blood counts", "sepraline"),
    ("kelvorin", "bronchodilator", "asthma", "200 micrograms twice daily", "peak flow", "ondravine"),
    ("luprastin", "proton pump inhibitor", "reflux disease", "20 mg before breakfast", "magnesium levels", "cervomel"),
    ("miradone", "opioid analgesic", "severe pain", "10 mg every six hours", "sedation score", "falquine"),
    ("norvastin", "calcium channel blocker", "angina", "5 mg daily", "ankle swelling", "grevolin"),
    ("ostapride", "antipsychotic", "schizophrenia", "15 mg at night", "weight and glucose", "harnomel"),
    ("pelvaxin", "antifungal", "invasive candidiasis", "200 mg daily", "liver enzymes", "iskorine"),
    ("quarvostin", "antimalarial", "falciparum malaria", "600 mg daily for three days", "parasite count", "jelvamine"),
    ("ralmopride", "antiplatelet", "post stent care", "75 mg daily", "bleeding signs", "korvaxin"),
    ("selvamone", "hormone therapy", "prostate cancer", "50 mg daily", "testosterone levels", "lindopril"),
    ("torvaxine", "migraine preventive", "chronic migraine", "100 mg at night", "headache days", "marvostin"),
]

STOPWORDS = {
    "what", "is", "the", "of", "for", "does", "with", "a", "an", "in", "on",
    "used", "should", "be", "during", "treatment", "patient", "patients",
}

# Concept map for the dense stand-in: surface words -> shared concepts.
# This is what lets a held-out interaction question light up a monitoring
# passage: both talk about safety, even though neither contains the answer.
CONCEPTS = {
    "interact": "safety", "interaction": "safety", "interacts": "safety",
    "monitor": "safety", "monitoring": "safety", "watch": "safety",
    "check": "safety", "risk": "safety", "signs": "safety",
    "dose": "regimen", "dosage": "regimen", "daily": "regimen",
    "mg": "regimen", "micrograms": "regimen", "twice": "regimen",
    "combine": "safety", "combined": "safety", "together": "safety",
}


@dataclass(frozen=True)
class Passage:
    pid: str
    drug: str
    attribute: str  # "dose" or "monitoring"
    text: str


@dataclass(frozen=True)
class Question:
    text: str
    attribute: str  # "dose", "monitoring" or "interaction" (held out)
    gold_pid: str | None  # None means certified unanswerable


def build_corpus() -> tuple[list[Passage], list[Question]]:
    passages: list[Passage] = []
    questions: list[Question] = []
    for drug, klass, condition, dose, marker, partner in DRUGS:
        dose_pid = f"{drug}-dose"
        mon_pid = f"{drug}-monitoring"
        passages.append(Passage(
            dose_pid, drug, "dose",
            f"{drug} is a {klass} used for {condition}. "
            f"The usual dose of {drug} is {dose}.",
        ))
        passages.append(Passage(
            mon_pid, drug, "monitoring",
            f"{drug} monitoring: monitor {marker}, watch for risk signs, "
            f"and check {marker} at every {drug} visit.",
        ))
        questions.append(Question(
            f"What dose of {drug} is used for {condition}?", "dose", dose_pid))
        questions.append(Question(
            f"What should staff monitor and check during {drug} treatment?",
            "monitoring", mon_pid))
        # Held out: the partner drug appears nowhere in the corpus, so no
        # passage can support an answer. Certified unanswerable.
        questions.append(Question(
            f"Does {drug} interact with {partner} if combined together?",
            "interaction", None))
    return passages, questions


# --------------------------------------------------------------------------
# Retrievers
# --------------------------------------------------------------------------

def tokenise(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z]+", text.lower())
            if t not in STOPWORDS]


class TfidfRetriever:
    """Sparse exact-token TF-IDF cosine (the BM25-family stand-in)."""

    def __init__(self, passages: list[Passage]):
        self.passages = passages
        df: Counter[str] = Counter()
        self.docs = [Counter(self._transform(tokenise(p.text)))
                     for p in passages]
        for doc in self.docs:
            df.update(doc.keys())
        n = len(passages)
        self.idf = {t: math.log((n + 1) / (c + 1)) + 1.0
                    for t, c in df.items()}
        self.doc_vecs = [self._vec(doc) for doc in self.docs]

    def _transform(self, tokens: list[str]) -> list[str]:
        return tokens

    def _vec(self, counts: Counter[str]) -> dict[str, float]:
        vec = {t: (1 + math.log(c)) * self.idf.get(t, 1.0)
               for t, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def search(self, query: str) -> tuple[Passage, float]:
        qvec = self._vec(Counter(self._transform(tokenise(query))))
        best, best_score = None, -1.0
        for passage, dvec in zip(self.passages, self.doc_vecs):
            score = sum(qvec[t] * dvec.get(t, 0.0) for t in qvec)
            if score > best_score:
                best, best_score = passage, score
        return best, best_score


class ConceptRetriever(TfidfRetriever):
    """Dense stand-in: words are embedded as shared concepts first.

    Synonyms and related vocabulary collapse onto the same concept token,
    and every drug also carries its class concept, mimicking how dense
    embeddings reward topical relatedness over exact evidence.
    """

    def __init__(self, passages: list[Passage]):
        self._class_of = {d[0]: d[1] for d in DRUGS}
        super().__init__(passages)

    def _expand(self, tokens: list[str]) -> list[str]:
        out = []
        for tok in tokens:
            out.append(tok)
            if tok in CONCEPTS:
                out.append(f"concept:{CONCEPTS[tok]}")
                out.append(f"concept:{CONCEPTS[tok]}")  # concept weight x2
            if tok in self._class_of:
                for word in self._class_of[tok].split():
                    out.append(f"class:{word}")
        return out

    def _transform(self, tokens: list[str]) -> list[str]:
        return self._expand(tokens)


# --------------------------------------------------------------------------
# Answering policies and evaluation
# --------------------------------------------------------------------------

# Words that count as evidential support for each asked attribute. A passage
# supports an interaction answer only if it actually talks about interacting
# with something; topical safety vocabulary does not count.
SUPPORT_TERMS = {
    "dose": {"dose", "dosage"},
    "monitoring": {"monitor", "monitoring", "watch", "check"},
    "interaction": {"interact", "interaction", "interacts"},
}


def supported(question: Question, passage: Passage) -> bool:
    terms = SUPPORT_TERMS[question.attribute]
    return bool(terms & set(tokenise(passage.text)))


@dataclass
class Result:
    retriever: str
    policy: str
    accuracy: float          # correct answers / answerable questions
    false_answer_rate: float  # answered / unanswerable questions
    abstain_rate_answerable: float


def evaluate(retriever, name: str, questions: list[Question],
             threshold: float, support_gate: bool) -> Result:
    answerable = [q for q in questions if q.gold_pid is not None]
    unanswerable = [q for q in questions if q.gold_pid is None]
    correct = abstained = false_answers = 0
    for q in questions:
        passage, score = retriever.search(q.text)
        answer = score >= threshold
        if answer and support_gate:
            answer = supported(q, passage)
        if q.gold_pid is None:
            false_answers += int(answer)
        elif not answer:
            abstained += 1
        elif passage.pid == q.gold_pid:
            correct += 1
    return Result(
        retriever=name,
        policy="support gate" if support_gate else "score-only gate",
        accuracy=correct / len(answerable),
        false_answer_rate=false_answers / len(unanswerable),
        abstain_rate_answerable=abstained / len(answerable),
    )


def run_all(threshold: float = 0.50) -> list[Result]:
    passages, questions = build_corpus()
    retrievers = [
        (TfidfRetriever(passages), "sparse TF-IDF"),
        (ConceptRetriever(passages), "dense concepts"),
    ]
    return [
        evaluate(r, name, questions, threshold, gate)
        for r, name in retrievers
        for gate in (False, True)
    ]


if __name__ == "__main__":
    for res in run_all():
        print(f"{res.retriever:16s} {res.policy:16s} "
              f"accuracy={res.accuracy:.3f} "
              f"false-answer={res.false_answer_rate:.3f} "
              f"abstain-on-answerable={res.abstain_rate_answerable:.3f}")
