"""Tests for the AgentGo miniature."""

import unittest

from agentgo import (
    GRAPH,
    Decision,
    Path,
    Trace,
    all_assignments,
    classify,
    directed_yield,
    enumerate_paths,
    fault_injection_suite,
    random_prompt_yield,
    satisfying_assignments,
    solve,
    synthesise_prompt,
)


class TestPaths(unittest.TestCase):
    def setUp(self) -> None:
        self.paths = enumerate_paths()

    def test_six_paths_with_unique_leaves(self) -> None:
        self.assertEqual(len(self.paths), 6)
        self.assertEqual(len({p.leaf for p in self.paths}), 6)

    def test_every_path_starts_at_root_and_ends_at_leaf(self) -> None:
        for path in self.paths:
            self.assertEqual(path.nodes[0], "classify_intent")
            self.assertEqual(GRAPH[path.leaf].kind, "leaf")
            self.assertEqual(len(path.decisions), len(path.nodes) - 1)

    def test_paths_partition_the_input_space(self) -> None:
        # Every possible input follows exactly one root-to-leaf path.
        covered = sum(len(satisfying_assignments(p)) for p in self.paths)
        self.assertEqual(covered, len(all_assignments()))


class TestSolver(unittest.TestCase):
    def setUp(self) -> None:
        self.paths = enumerate_paths()

    def test_every_path_is_solvable_and_assignment_matches(self) -> None:
        for path in self.paths:
            assignment = solve(path)
            self.assertIsNotNone(assignment)
            for decision in path.decisions:
                self.assertTrue(decision.satisfied_by(assignment))

    def test_solving_is_deterministic(self) -> None:
        for path in self.paths:
            self.assertEqual(solve(path), solve(path))

    def test_contradictory_path_is_unsatisfiable(self) -> None:
        impossible = Path(
            nodes=("classify_intent", "check_amount", "auto_refund"),
            decisions=(
                Decision("check_amount", "amount_gbp <= 50",
                         lambda a: a["amount_gbp"] <= 50, True),
                Decision("check_amount", "amount_gbp > 100",
                         lambda a: a["amount_gbp"] > 100, True),
            ),
        )
        self.assertIsNone(solve(impossible))
        self.assertEqual(satisfying_assignments(impossible), [])

    def test_rarest_paths_have_twelve_inputs(self) -> None:
        counts = sorted(len(satisfying_assignments(p)) for p in self.paths)
        self.assertEqual(counts[0], 12)
        self.assertEqual(counts[-1], 192)  # general_help takes two thirds

    def test_prompt_states_the_solved_facts(self) -> None:
        assignment = solve(self.paths[0])
        prompt = synthesise_prompt(assignment)
        self.assertIn(str(assignment["intent"]), prompt)
        self.assertIn(f"GBP {assignment['amount_gbp']}", prompt)


class TestYield(unittest.TestCase):
    def test_random_macro_yield_is_one_sixth(self) -> None:
        self.assertAlmostEqual(random_prompt_yield(enumerate_paths()), 1 / 6, places=9)

    def test_directed_yield_is_complete(self) -> None:
        self.assertEqual(directed_yield(enumerate_paths()), 1.0)


class TestOracle(unittest.TestCase):
    def setUp(self) -> None:
        self.paths = enumerate_paths()
        self.by_leaf = {p.leaf: p for p in self.paths}

    def test_pass(self) -> None:
        path = self.by_leaf["auto_refund"]
        trace = Trace(list(path.nodes), ["verify_identity", "issue_refund"])
        self.assertEqual(classify(path, trace).outcome, "pass")

    def test_path_deviation_reports_divergence(self) -> None:
        path = self.by_leaf["request_receipt"]
        trace = Trace(list(path.nodes[:-1]) + ["auto_refund"], ["issue_refund"])
        verdict = classify(path, trace)
        self.assertEqual(verdict.outcome, "path_deviation")
        self.assertEqual(verdict.divergence_index, len(path.nodes) - 1)

    def test_execution_violation_on_aligned_path(self) -> None:
        # Right nodes, but the agent refunded during manual review.
        path = self.by_leaf["manual_review"]
        trace = Trace(list(path.nodes), ["open_review_case", "issue_refund"])
        self.assertEqual(classify(path, trace).outcome, "execution_violation")

    def test_missing_required_action_is_execution_violation(self) -> None:
        path = self.by_leaf["manager_approval"]
        trace = Trace(list(path.nodes), ["request_manager_approval"])
        verdict = classify(path, trace)
        self.assertEqual(verdict.outcome, "execution_violation")
        self.assertIn("verify_identity", verdict.detail)

    def test_environment_and_generation_take_precedence(self) -> None:
        path = self.by_leaf["general_help"]
        env = Trace(["wrong"], [], environment_error="tool timeout")
        gen = Trace(["wrong"], [], malformed_output=True)
        self.assertEqual(classify(path, env).outcome, "environment_limit")
        self.assertEqual(classify(path, gen).outcome, "generation_issue")

    def test_fault_injection_suite_fully_classified(self) -> None:
        suite = fault_injection_suite(self.paths)
        self.assertEqual(len(suite), 30)
        for path, trace, expected in suite:
            self.assertEqual(classify(path, trace).outcome, expected)


if __name__ == "__main__":
    unittest.main()
