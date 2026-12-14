"""Nanolize miniature: measure a rewrite, then let the frozen checks judge.

Run:  python3 nanolize.py

It reports the size of the original library and its compact rewrite
(lines, characters, AST nodes) and the percentage reduction, then runs
the frozen behaviour checks from checks.py. The rewrite only 'passes'
if the size went down AND every check still passes, which is the whole
discipline: smaller is worthless if behaviour moved.
"""
import ast
import io
import os
import tokenize

import checks

HERE = os.path.dirname(os.path.abspath(__file__))


def measure(filename):
    path = os.path.join(HERE, filename)
    with open(path, encoding="utf-8") as handle:
        source = handle.read()
    lines = [line for line in source.splitlines() if line.strip()]
    nodes = sum(1 for _ in ast.walk(ast.parse(source)))
    tokens = sum(1 for _ in tokenize.generate_tokens(
        io.StringIO(source).readline))
    return {"lines": len(lines), "chars": len(source),
            "ast_nodes": nodes, "tokens": tokens}


def main():
    original = measure("original_lib.py")
    nano = measure("nano_lib.py")
    print(f"{'metric':<12}{'original':>10}{'nano':>10}{'reduction':>12}")
    for key in ("lines", "chars", "ast_nodes", "tokens"):
        reduction = 100.0 * (original[key] - nano[key]) / original[key]
        print(f"{key:<12}{original[key]:>10}{nano[key]:>10}{reduction:>11.1f}%")
    results, failed = checks.run_all()
    print(f"frozen checks: {len(results) - len(failed)}/{len(results)} passed")
    smaller = all(nano[k] < original[k] for k in original)
    verdict = "PASS" if smaller and not failed else "FAIL"
    print(f"verdict: {verdict} "
          f"(smaller on every metric: {smaller}, failed checks: {len(failed)})")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
