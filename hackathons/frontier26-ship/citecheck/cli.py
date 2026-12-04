"""Command line interface for CiteCheck.

Usage:
    python -m citecheck demo
    python -m citecheck check ANSWER_FILE SOURCES_FILE

SOURCES_FILE is a JSON file containing a list of source chunk strings.
"""

import json
import sys
from pathlib import Path

from .verify import summarise, verify_answer

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "demo.json"


def run_demo():
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    sources = data["sources"]
    total = correct = 0
    confusion = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    for answer in data["answers"]:
        results = verify_answer(answer["text"], sources)
        print("Answer:")
        for result, label in zip(results, answer["labels"]):
            predicted = "supported" if result.verdict in ("supported", "weak") else "unsupported"
            ok = predicted == label
            total += 1
            correct += int(ok)
            if label == "supported" and predicted == "supported":
                confusion["tp"] += 1
            elif label == "supported":
                confusion["fn"] += 1
            elif predicted == "supported":
                confusion["fp"] += 1
            else:
                confusion["tn"] += 1
            mark = "OK " if ok else "MISS"
            print(
                f"  [{mark}] verdict={result.verdict:<11} label={label:<11} "
                f"best_source={result.best_source} score={result.best_score:.3f} "
                f"claim={result.claim[:70]}"
            )
        print(f"  Summary: {summarise(results)}")
    print(
        f"\nDemo totals: {correct}/{total} claims classified as labelled "
        f"(tp={confusion['tp']}, tn={confusion['tn']}, "
        f"fp={confusion['fp']}, fn={confusion['fn']})"
    )
    return 0


def run_check(answer_path, sources_path):
    answer = Path(answer_path).read_text(encoding="utf-8")
    sources = json.loads(Path(sources_path).read_text(encoding="utf-8"))
    results = verify_answer(answer, sources)
    for result in results:
        print(
            f"{result.verdict:<11} best_source={result.best_source} "
            f"score={result.best_score:.3f} mismatch={result.citation_mismatch} "
            f"claim={result.claim}"
        )
    print(f"Summary: {summarise(results)}")
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "demo":
        return run_demo()
    if len(argv) == 3 and argv[0] == "check":
        return run_check(argv[1], argv[2])
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
