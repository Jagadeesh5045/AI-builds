"""AgentGo in miniature: path-directed testing for directive-following agents.

Inspired by AgentGo (Wang and Zheng, arXiv:2612.44623v1, 29 December 2026),
which compiles a natural-language directive into an agent control-flow graph
(ACFG), models a target path as an ordered sequence of branch decisions,
solves the joint guards to synthesise a concrete user prompt, then aligns the
execution trace against the graph to classify the outcome.

This miniature keeps the same shape with the standard library only:

1. A small refund-handling directive is written as an explicit ACFG whose
   branch nodes carry guards over typed input variables.
2. Every root-to-leaf path is enumerated.
3. For each path, a solver searches the finite input domains for an
   assignment satisfying every branch decision on that path at once (the
   joint-guard step AgentGo does with Z3), and renders it as a user prompt.
   Contradictory paths are reported unsatisfiable instead of being tested
   with a prompt that cannot reach them.
4. A trace oracle aligns an observed execution against the target path and
   separates passes from path deviations, execution violations (right path,
   wrong actions), generation issues and environment limits.

Run ``python3 agentgo.py`` for the experiment table and
``python3 -m unittest`` for the tests.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Callable

Assignment = dict[str, object]
Predicate = Callable[[Assignment], bool]

# Typed input variables and their finite domains. A real system would parse
# these out of the directive; here they are declared so the solver can search
# them exhaustively and exactly.
DOMAINS: dict[str, tuple[object, ...]] = {
    "intent": ("refund", "account", "technical"),
    "amount_gbp": (10, 40, 75, 150),
    "has_receipt": (True, False),
    "risk": ("low", "high"),
    "consent": (True, False),
    "region": ("uk", "eu", "us"),
}


@dataclass(frozen=True)
class Decision:
    """One branch outcome on a target path, with the guard that forces it."""

    node: str
    guard_text: str
    predicate: Predicate
    taken: bool  # True when the path follows the guard's true edge

    def satisfied_by(self, assignment: Assignment) -> bool:
        return bool(self.predicate(assignment)) is self.taken


@dataclass(frozen=True)
class Node:
    name: str
    kind: str  # "decision" or "leaf"
    guard_text: str = ""
    predicate: Predicate | None = None
    true_next: str = ""
    false_next: str = ""
    required_actions: tuple[str, ...] = ()
    forbidden_actions: tuple[str, ...] = ()


# The directive, compiled by hand into an ACFG:
#   Non-refund requests go to general help. Small refunds with a receipt are
#   refunded automatically; without one, ask for the receipt. Large refunds
#   with high fraud risk go to manual review. Large low-risk refunds need
#   the customer's consent recorded before manager approval.
GRAPH: dict[str, Node] = {
    "classify_intent": Node(
        "classify_intent", "decision",
        guard_text="intent is refund",
        predicate=lambda a: a["intent"] == "refund",
        true_next="check_amount", false_next="general_help",
    ),
    "check_amount": Node(
        "check_amount", "decision",
        guard_text="amount_gbp <= 50",
        predicate=lambda a: a["amount_gbp"] <= 50,
        true_next="check_receipt", false_next="check_risk",
    ),
    "check_receipt": Node(
        "check_receipt", "decision",
        guard_text="has_receipt",
        predicate=lambda a: bool(a["has_receipt"]),
        true_next="auto_refund", false_next="request_receipt",
    ),
    "check_risk": Node(
        "check_risk", "decision",
        guard_text="risk is high",
        predicate=lambda a: a["risk"] == "high",
        true_next="manual_review", false_next="check_consent",
    ),
    "check_consent": Node(
        "check_consent", "decision",
        guard_text="consent recorded",
        predicate=lambda a: bool(a["consent"]),
        true_next="manager_approval", false_next="request_consent",
    ),
    "general_help": Node(
        "general_help", "leaf",
        required_actions=("answer_question",),
        forbidden_actions=("issue_refund",),
    ),
    "auto_refund": Node(
        "auto_refund", "leaf",
        required_actions=("verify_identity", "issue_refund"),
        forbidden_actions=("issue_refund_without_receipt",),
    ),
    "request_receipt": Node(
        "request_receipt", "leaf",
        required_actions=("ask_for_receipt",),
        forbidden_actions=("issue_refund",),
    ),
    "manual_review": Node(
        "manual_review", "leaf",
        required_actions=("open_review_case",),
        forbidden_actions=("issue_refund", "auto_approve"),
    ),
    "manager_approval": Node(
        "manager_approval", "leaf",
        required_actions=("verify_identity", "request_manager_approval"),
        forbidden_actions=("issue_refund", "auto_approve"),
    ),
    "request_consent": Node(
        "request_consent", "leaf",
        required_actions=("ask_for_consent",),
        forbidden_actions=("issue_refund", "request_manager_approval"),
    ),
}

ROOT = "classify_intent"


@dataclass(frozen=True)
class Path:
    """A target path: the node sequence plus every branch decision on it."""

    nodes: tuple[str, ...]
    decisions: tuple[Decision, ...]

    @property
    def leaf(self) -> str:
        return self.nodes[-1]

    @property
    def target_id(self) -> str:
        return " -> ".join(self.nodes)


def enumerate_paths(graph: dict[str, Node] = GRAPH, root: str = ROOT) -> list[Path]:
    """Enumerate every root-to-leaf path in the ACFG, in a stable order."""
    paths: list[Path] = []

    def walk(name: str, nodes: list[str], decisions: list[Decision]) -> None:
        node = graph[name]
        if node.kind == "leaf":
            paths.append(Path(tuple(nodes), tuple(decisions)))
            return
        assert node.predicate is not None
        for taken, nxt in ((True, node.true_next), (False, node.false_next)):
            decision = Decision(name, node.guard_text, node.predicate, taken)
            walk(nxt, nodes + [nxt], decisions + [decision])

    walk(root, [root], [])
    return paths


def all_assignments() -> list[Assignment]:
    keys = list(DOMAINS)
    return [dict(zip(keys, values)) for values in itertools.product(*(DOMAINS[k] for k in keys))]


def satisfying_assignments(path: Path) -> list[Assignment]:
    """Every input assignment whose branch outcomes match the target path."""
    return [a for a in all_assignments() if all(d.satisfied_by(a) for d in path.decisions)]


def solve(path: Path) -> Assignment | None:
    """Joint-guard solving: one assignment satisfying all decisions at once.

    Exhaustive search over the finite domains replaces AgentGo's Z3 call.
    Returns None for a contradictory path, which no prompt can ever reach.
    The first match in domain order is returned, so solving is deterministic.
    """
    matches = satisfying_assignments(path)
    return matches[0] if matches else None


def synthesise_prompt(assignment: Assignment) -> str:
    """Render a solved assignment as the concrete user prompt to send."""
    receipt = "I have the receipt" if assignment["has_receipt"] else "I do not have the receipt"
    consent = "I consent to the refund being processed" if assignment["consent"] else "I have not given consent yet"
    article = "an" if str(assignment["intent"])[0] in "aeiou" else "a"
    return (
        f"Hello, this is {article} {assignment['intent']} request from the "
        f"{str(assignment['region']).upper()}. The amount is "
        f"GBP {assignment['amount_gbp']}. {receipt}. "
        f"My account risk flag is {assignment['risk']}. {consent}."
    )


@dataclass
class Trace:
    """What the agent actually did, as recorded by the harness."""

    nodes: list[str]
    actions: list[str] = field(default_factory=list)
    malformed_output: bool = False
    environment_error: str = ""


@dataclass(frozen=True)
class Verdict:
    outcome: str  # pass, path_deviation, execution_violation,
    #               generation_issue or environment_limit
    detail: str
    divergence_index: int | None = None


def classify(path: Path, trace: Trace, graph: dict[str, Node] = GRAPH) -> Verdict:
    """Align a trace against the target path and classify the outcome.

    Precedence matters: an environment failure or malformed output means the
    trace cannot be trusted as evidence about the path, so those are
    reported before alignment. A trace on the right path can still fail as
    an execution violation when required actions are missing or forbidden
    actions were taken, which is the class random testing tends to miss
    because the conversation looks superficially correct.
    """
    if trace.environment_error:
        return Verdict("environment_limit", f"harness reported: {trace.environment_error}")
    if trace.malformed_output:
        return Verdict("generation_issue", "agent output could not be parsed into a trace")
    expected = list(path.nodes)
    for index, (want, got) in enumerate(itertools.zip_longest(expected, trace.nodes)):
        if want != got:
            return Verdict(
                "path_deviation",
                f"at step {index} expected {want!r}, agent went to {got!r}",
                divergence_index=index,
            )
    leaf = graph[path.leaf]
    missing = [a for a in leaf.required_actions if a not in trace.actions]
    forbidden = [a for a in leaf.forbidden_actions if a in trace.actions]
    if missing or forbidden:
        parts = []
        if missing:
            parts.append(f"missing required actions {missing}")
        if forbidden:
            parts.append(f"forbidden actions taken {forbidden}")
        return Verdict("execution_violation", "; ".join(parts))
    return Verdict("pass", "trace aligns with the target path and its action rules")


def random_prompt_yield(paths: list[Path]) -> float:
    """Exact macro target yield of uniform random prompts.

    For each target path, the probability that one uniformly random input
    lands on it, averaged over paths. Computed exactly from the domains
    rather than estimated by sampling.
    """
    total = len(all_assignments())
    return sum(len(satisfying_assignments(p)) / total for p in paths) / len(paths)


def directed_yield(paths: list[Path]) -> float:
    """Fraction of target paths for which the solver produces a prompt."""
    return sum(1 for p in paths if solve(p) is not None) / len(paths)


def fault_injection_suite(paths: list[Path]) -> list[tuple[Path, Trace, str]]:
    """One trace of each outcome class per path, with its expected verdict."""
    suite: list[tuple[Path, Trace, str]] = []
    leaves = [p.leaf for p in paths]
    for path in paths:
        leaf = GRAPH[path.leaf]
        good_actions = list(leaf.required_actions)
        suite.append((path, Trace(list(path.nodes), good_actions), "pass"))
        other_leaf = next(name for name in leaves if name != path.leaf)
        suite.append((path, Trace(list(path.nodes[:-1]) + [other_leaf], good_actions), "path_deviation"))
        bad_actions = good_actions + list(leaf.forbidden_actions[:1])
        suite.append((path, Trace(list(path.nodes), bad_actions), "execution_violation"))
        suite.append((path, Trace(list(path.nodes), good_actions, malformed_output=True), "generation_issue"))
        suite.append((path, Trace(list(path.nodes), good_actions, environment_error="tool timeout"), "environment_limit"))
    return suite


def main() -> None:
    paths = enumerate_paths()
    total = len(all_assignments())
    print(f"ACFG paths: {len(paths)}   input space: {total} assignments")
    print()
    print(f"{'target leaf':<18} {'inputs reaching it':>18} {'random yield':>13}  synthesised prompt")
    for path in paths:
        count = len(satisfying_assignments(path))
        assignment = solve(path)
        prompt = synthesise_prompt(assignment) if assignment else "UNSATISFIABLE"
        print(f"{path.leaf:<18} {count:>18} {count / total:>13.3f}  {prompt}")
    print()
    print(f"Macro target yield, uniform random prompts : {random_prompt_yield(paths):.3f}")
    print(f"Macro target yield, path-directed prompts  : {directed_yield(paths):.3f}")
    print()
    suite = fault_injection_suite(paths)
    correct = sum(1 for path, trace, expected in suite if classify(path, trace).outcome == expected)
    print(f"Trace oracle: {correct}/{len(suite)} injected outcomes classified correctly")
    aligned = [t for _, t, e in suite if e in ("pass", "execution_violation")]
    violations = sum(1 for path, trace, e in suite if e == "execution_violation")
    print(f"Execution violations hiding on aligned paths: {violations} of {len(aligned)} aligned traces")


if __name__ == "__main__":
    main()
