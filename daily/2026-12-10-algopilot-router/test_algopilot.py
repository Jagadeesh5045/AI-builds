import unittest

from algopilot import greedy_baseline, guide, solve, steer
from demo import GRID, SUITE


class TestSteer(unittest.TestCase):
    def test_each_suite_problem_routes_to_its_paradigm(self):
        for problem in SUITE:
            self.assertEqual(steer(problem).paradigm, problem["kind"], problem["name"])

    def test_guidance_only_for_hard_structured_problems(self):
        for problem in SUITE:
            self.assertEqual(steer(problem).needs_guide, problem["hard"], problem["name"])

    def test_guide_formulates_hard_optimisation(self):
        problem = SUITE[3]
        out = guide(problem, steer(problem))
        self.assertTrue(out["formulated"])
        self.assertIn("objective", out["data"])

    def test_guide_passes_easy_problems_through(self):
        problem = SUITE[0]
        out = guide(problem, steer(problem))
        self.assertFalse(out["formulated"])


class TestSolvers(unittest.TestCase):
    def test_suite_all_correct_when_routed(self):
        for problem in SUITE:
            self.assertEqual(solve(problem)["answer"], problem["expected"],
                             problem["name"])

    def test_knapsack_beats_greedy_density(self):
        problem = SUITE[3]
        self.assertEqual(solve(problem)["answer"]["value"], 220)
        self.assertLess(greedy_baseline(problem)["value"], 220)

    def test_planning_counts_the_detour_not_manhattan(self):
        problem = SUITE[4]
        self.assertEqual(solve(problem)["answer"], 12)
        self.assertNotEqual(greedy_baseline(problem), 12)

    def test_planning_unreachable_returns_none(self):
        problem = {"kind": "planning", "hard": True,
                   "statement": "Grid shortest path route from start to goal cell, obstacle blocks.",
                   "payload": {"grid": [".#", "#."], "start": [0, 0], "goal": [1, 1]}}
        self.assertIsNone(solve(problem)["answer"])

    def test_constraint_solution_is_all_different(self):
        answer = solve(SUITE[5])["answer"]
        self.assertEqual(len(set(answer.values())), 3)

    def test_expression_rejects_unsafe_nodes(self):
        problem = {"kind": "code_generation", "hard": False,
                   "statement": "Evaluate the arithmetic expression, calculate exactly.",
                   "payload": {"expression": "__import__('os')"}}
        with self.assertRaises(ValueError):
            solve(problem)

    def test_grid_fixture_is_well_formed(self):
        self.assertTrue(all(len(row) == 5 for row in GRID))


if __name__ == "__main__":
    unittest.main()
