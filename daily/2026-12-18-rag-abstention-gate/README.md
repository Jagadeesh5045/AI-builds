# Faithful or silent: RAG abstention and the safe-failure frontier

Daily build, 18 Dec 2026. A stdlib-only miniature of the mechanism in the
arXiv paper published today, "Faithful or Silent? Evaluating Retrieval
Design and Abstention Behavior in Medical Retrieval-Augmented Generation"
(arXiv:2612.28091).

## The trending idea

Medical RAG should answer from a trusted corpus and abstain when the corpus
does not contain the answer. The paper makes unanswerability verifiable with
a held-out-context construction on PubMedQA: the gold evidence for 250
questions is excluded from a 52,101-passage corpus, then accuracy on 400
answerable questions is measured jointly with the false-answer rate on the
held-out set across 13 retrieval configurations (paper-reported figures).
Their headline result: the safe-failure frontier is not flat. Within one
model family the false-answer rate rose from 12.4% with BM25 to 32.8% with
the strongest dense retriever, and false answers tracked topical similarity
rather than evidential support. Better retrieval, measured the usual way,
made the system less safe.

## What this miniature does

- 20 fictional drugs (no real medical facts anywhere), each with two facts
  in the corpus, dose and monitoring, giving 40 passages and 40 answerable
  questions.
- One fact per drug is held out: an interaction with a partner drug that
  appears nowhere in the corpus. Those 20 questions are certified
  unanswerable, the same construction as the paper, and a test proves the
  partner names are absent from every passage.
- Two retrievers: sparse TF-IDF cosine (exact tokens, BM25-family stand-in)
  and a dense stand-in that collapses words onto shared concepts (safety,
  regimen, drug class), so topical relatedness scores highly even when the
  evidence is missing.
- Two answering policies at the same operating point (answer if the top
  retrieval score is at least 0.50): a score-only gate, and a support gate
  that additionally requires the retrieved passage to actually mention the
  attribute being asked about.

## Measured results (this repo, synthetic corpus)

| Retriever | Policy | Accuracy (answerable) | False-answer rate (held out) |
|---|---|---|---|
| sparse TF-IDF | score-only gate | 1.000 | 0.550 |
| sparse TF-IDF | support gate | 1.000 | 0.000 |
| dense concepts | score-only gate | 1.000 | 1.000 |
| dense concepts | support gate | 1.000 | 0.000 |

Both retrievers answer every answerable question correctly, yet the dense
retriever also answers every held-out question: topical similarity is not
evidential support. Tightening the score threshold alone does not fix it.
On sparse, tau 0.55 finally zeroes false answers but accuracy collapses to
0.550; on dense, false answers stay at 1.000 through tau 0.60. The support
gate is what separates the two populations, at no accuracy cost here.

Honest limits: the corpus is tiny and templated, the dense retriever is a
concept-expansion stand-in rather than a learned embedding, and the support
check is a keyword test for the asked attribute rather than an entailment
model. The point is the measurement shape: report accuracy and false-answer
rate jointly on a certified-unanswerable set, or a retrieval upgrade can
quietly buy accuracy with fabrication.

## Run it

```bash
python3 demo.py
python3 -m unittest -v   # 8 tests
```

Files: `rag_abstention.py` (corpus, retrievers, policies, evaluation),
`demo.py` (operating point plus threshold frontier), `test_rag_abstention.py`.
