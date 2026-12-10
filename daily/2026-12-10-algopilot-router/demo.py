"""Run the benchmark suite: routed solver vs one-method greedy baseline."""
from algopilot import greedy_baseline, solve

GRID = ["..#..",
        "..#..",
        "..#..",
        "..#..",
        "....."]

SUITE = [
    {"name": "word count", "kind": "natural_language", "hard": False,
     "statement": "For this text, count the word 'data' - how many times does it appear?",
     "payload": {"text": "Data pipelines move data, and clean data wins. Data!",
                 "count_word": "data"},
     "expected": 4},
    {"name": "sentiment score", "kind": "natural_language", "hard": False,
     "statement": "Text sentiment: count positive words minus negative words in this text.",
     "payload": {"text": "A fast, reliable and excellent tool, never slow or broken.",
                 "ask": "positive minus negative"},
     "expected": 1},
    {"name": "exact arithmetic", "kind": "code_generation", "hard": False,
     "statement": "Calculate exactly: evaluate the arithmetic expression.",
     "payload": {"expression": "17 * 6 + (240 / 8) - 2 ** 5"},
     "expected": 100.0},
    {"name": "knapsack under budget", "kind": "optimisation", "hard": True,
     "statement": "Choose items to maximise value, at most the budget capacity (knapsack allocate).",
     "payload": {"items": [[60, 10], [100, 20], [120, 30]], "capacity": 50},
     "expected": {"value": 220, "pick": [1, 2]}},
    {"name": "detour around walls", "kind": "planning", "hard": True,
     "statement": "Grid navigation: shortest path route from start to goal cell, obstacle cells block.",
     "payload": {"grid": GRID, "start": [0, 0], "goal": [0, 4]},
     "expected": 12},
    {"name": "all-different timetable", "kind": "constraint", "hard": True,
     "statement": "Assign slots so no two sessions share one: all different constraint, schedule them.",
     "payload": {"variables": ["maths", "cs", "ai"], "domain": [1, 2, 3]},
     "expected": {"maths": 1, "cs": 2, "ai": 3}},
]


def main():
    routed_ok = base_ok = 0
    for problem in SUITE:
        result = solve(problem)
        routed_ok += result["answer"] == problem["expected"]
        try:
            base_ok += greedy_baseline(problem) == problem["expected"]
        except Exception:
            pass
        print(f"{problem['name']:26s} paradigm={result['paradigm']:17s} "
              f"guided={result['guided']!s:5s} answer={result['answer']}")
    n = len(SUITE)
    print(f"\nrouted solver : {routed_ok}/{n} correct")
    print(f"greedy baseline: {base_ok}/{n} correct "
          "(fails where a real solver, search or backtracking was needed)")


if __name__ == "__main__":
    main()
