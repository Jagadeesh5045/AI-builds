"""Run the decision battery and print the calibration accounting.

    python3 demo.py
"""

from cases import CASES
from decision_head import (DecisionHead, brier_score,
                           expected_calibration_error, selective_curve)


def main() -> None:
    head = DecisionHead()
    labelled_decisions, golds = [], []
    escalated_ambiguous = 0
    ambiguous_total = 0

    for case in CASES:
        dec = head.decide(case["evidence"], case["question"], case["options"])
        probs = ", ".join(f"{p:.2f}" for p in dec.probabilities.values())
        print(f"[{case['kind']:9s}] action={dec.action:8s} "
              f"conf={dec.confidence:.2f} margin={dec.margin:.2f} "
              f"probs=[{probs}]")
        print(f"            chosen: {dec.chosen[:80]}")
        if case["gold"] is None:
            ambiguous_total += 1
            escalated_ambiguous += dec.action == "escalate"
        else:
            labelled_decisions.append(dec)
            golds.append(case["gold"])

    correct = sum(d.chosen == g for d, g in zip(labelled_decisions, golds))
    accepted = [d for d in labelled_decisions if d.action == "accept"]
    accepted_golds = [g for d, g in zip(labelled_decisions, golds)
                      if d.action == "accept"]
    acc_accepted = (sum(d.chosen == g for d, g in zip(accepted, accepted_golds))
                    / len(accepted)) if accepted else 0.0

    print()
    print(f"labelled cases: {len(golds)}  raw accuracy: "
          f"{correct}/{len(golds)} = {correct / len(golds):.3f}")
    print(f"accepted: {len(accepted)}/{len(golds)}  accepted accuracy: "
          f"{acc_accepted:.3f}")
    print(f"ambiguous cases escalated: {escalated_ambiguous}/{ambiguous_total}")
    print(f"Brier score: {brier_score(labelled_decisions, golds):.4f} "
          f"(0 is perfect, lower is better)")
    print(f"ECE (5 bins): "
          f"{expected_calibration_error(labelled_decisions, golds):.4f} "
          f"(0 is perfectly calibrated)")
    print("selective curve (escalate least-confident first):")
    for coverage, acc in selective_curve(labelled_decisions, golds):
        print(f"  coverage {coverage:.2f} -> accepted accuracy {acc:.3f}")


if __name__ == "__main__":
    main()
