"""Demo: the safe-failure frontier is not flat.

Prints accuracy on answerable questions next to the false-answer rate on
certified-unanswerable (held-out evidence) questions, for sparse vs dense
retrieval and for a score-only gate vs an evidence-support gate.
"""

from rag_abstention import (
    ConceptRetriever,
    TfidfRetriever,
    build_corpus,
    evaluate,
    run_all,
)


def main() -> None:
    passages, questions = build_corpus()
    answerable = sum(1 for q in questions if q.gold_pid is not None)
    held_out = sum(1 for q in questions if q.gold_pid is None)
    print(f"corpus: {len(passages)} passages, {answerable} answerable "
          f"questions, {held_out} certified-unanswerable (evidence held out)")
    print("\noperating point: answer if top retrieval score >= 0.50")
    print(f"{'retriever':16s} {'policy':16s} {'accuracy':>9s} "
          f"{'false-answer':>13s} {'abstain-ok':>11s}")
    for res in run_all(threshold=0.50):
        print(f"{res.retriever:16s} {res.policy:16s} "
              f"{res.accuracy:9.3f} {res.false_answer_rate:13.3f} "
              f"{res.abstain_rate_answerable:11.3f}")

    print("\nscore-only frontier as the threshold tightens "
          "(accuracy / false-answer):")
    for name, retriever in [("sparse TF-IDF", TfidfRetriever(passages)),
                            ("dense concepts", ConceptRetriever(passages))]:
        cells = []
        for tau in (0.35, 0.45, 0.50, 0.55, 0.60):
            res = evaluate(retriever, name, questions, tau, support_gate=False)
            cells.append(f"tau={tau:.2f}: {res.accuracy:.3f}/{res.false_answer_rate:.3f}")
        print(f"  {name:16s} " + "  ".join(cells))

    print("\nreading: at the same threshold both retrievers answer every")
    print("answerable question correctly, but the dense retriever also")
    print("answers every held-out question, because topical similarity is")
    print("not evidential support. Requiring the retrieved passage to")
    print("actually mention the asked attribute (support gate) drives the")
    print("false-answer rate to zero without losing accuracy. Tightening")
    print("the score threshold alone trades accuracy away first on sparse")
    print("and barely dents dense false answers: the frontier is not flat.")


if __name__ == "__main__":
    main()
