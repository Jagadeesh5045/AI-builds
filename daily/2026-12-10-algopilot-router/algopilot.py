"""AlgoPilot miniature: steer a problem to the right solver, guide its
formulation, then execute the solver - instead of forcing one method on
every problem.

Inspired by AlgoPilot (MIT / Harvard / MIT-IBM, reported by MIT News on
10 Dec 2026): SteerLLM picks one of five solving paradigms, GuideLLM
formulates the problem for that paradigm when formulation help is needed,
and ExecuteLLM runs it. This is a deterministic, standard-library-only
analogue: the "steer" step is a transparent feature scorer (not a trained
model), and each paradigm is a small exact solver.

Paradigms
---------
natural_language : keyword / counting reasoning over text
code_generation  : safe AST evaluation of an arithmetic expression
optimisation     : exhaustive integer search over a bounded objective
planning         : breadth-first search over a grid world
constraint       : backtracking constraint satisfaction
"""
from __future__ import annotations

import ast
import itertools
import operator
from collections import deque
from dataclasses import dataclass, field

PARADIGMS = ("natural_language", "code_generation", "optimisation",
             "planning", "constraint")


# ---------------------------------------------------------------- steer
@dataclass
class SteerDecision:
    paradigm: str
    needs_guide: bool
    scores: dict = field(default_factory=dict)
    reason: str = ""


# Feature cues per paradigm. Deliberately transparent: every score can be
# explained by the cues that fired.
_CUES = {
    "natural_language": ("summarise", "summarize", "how many times", "count the",
                         "sentiment", "positive words", "negative words", "text"),
    "code_generation": ("compute the expression", "evaluate", "expression",
                        "calculate exactly", "arithmetic"),
    "optimisation": ("maximise", "maximize", "minimise", "minimize", "budget",
                     "at most", "choose", "knapsack", "allocate"),
    "planning": ("grid", "obstacle", "shortest path", "route", "navigate",
                 "start", "goal cell"),
    "constraint": ("assign", "no two", "all different", "schedule", "constraint",
                   "must not share", "colour", "color"),
}


def steer(problem: dict) -> SteerDecision:
    """Pick the paradigm whose cues best match the problem statement.

    needs_guide mirrors AlgoPilot's design choice: guidance is requested
    only when the formulation is non-trivial (structured payload present),
    because guidance on easy problems adds cost and can derail reasoning.
    """
    text = (problem.get("statement") or "").lower()
    scores = {p: sum(1 for cue in cues if cue in text)
              for p, cues in _CUES.items()}
    # A structured payload is stronger evidence than wording alone.
    payload_kind = problem.get("kind")
    if payload_kind in scores:
        scores[payload_kind] += 3
    best = max(scores, key=lambda p: (scores[p], -PARADIGMS.index(p)))
    needs_guide = bool(problem.get("payload")) and problem.get("hard", False)
    return SteerDecision(
        paradigm=best, needs_guide=needs_guide, scores=scores,
        reason=f"top cues for {best}: score {scores[best]} of {scores}")


# ---------------------------------------------------------------- guide
def guide(problem: dict, decision: SteerDecision) -> dict:
    """Formulate the problem for its paradigm: variables, objective, limits.

    Without guidance the raw payload is passed through unchanged; with
    guidance the formulation is made explicit (and validated) so the
    executor never has to guess an implicit constraint.
    """
    payload = problem.get("payload") or {}
    if not decision.needs_guide:
        return {"formulated": False, "data": payload}
    data = dict(payload)
    if decision.paradigm == "optimisation":
        assert "items" in data and "capacity" in data, "missing knapsack fields"
        data.setdefault("objective", "maximise value subject to weight <= capacity")
    elif decision.paradigm == "constraint":
        assert "variables" in data and "domain" in data, "missing CSP fields"
        data.setdefault("rule", "all_different")
    elif decision.paradigm == "planning":
        assert "grid" in data and "start" in data and "goal" in data
    return {"formulated": True, "data": data}


# -------------------------------------------------------------- execute
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.Mod: operator.mod}


def _eval_expr(node):
    if isinstance(node, ast.Expression):
        return _eval_expr(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_expr(node.left), _eval_expr(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_expr(node.operand))
    raise ValueError("unsupported expression node")


def _exec_natural_language(data):
    text = data["text"].lower()
    if "positive" in data.get("ask", ""):
        pos = {"good", "great", "fast", "reliable", "love", "excellent"}
        neg = {"bad", "slow", "broken", "hate", "poor", "awful"}
        words = [w.strip(".,!") for w in text.split()]
        return sum(w in pos for w in words) - sum(w in neg for w in words)
    word = data["count_word"].lower()
    return sum(1 for w in text.split() if w.strip(".,!,") == word)


def _exec_code_generation(data):
    return _eval_expr(ast.parse(data["expression"], mode="eval"))


def _exec_optimisation(data):
    items, cap = data["items"], data["capacity"]
    best_value, best_pick = -1, ()
    for r in range(len(items) + 1):
        for pick in itertools.combinations(range(len(items)), r):
            weight = sum(items[i][1] for i in pick)
            value = sum(items[i][0] for i in pick)
            if weight <= cap and value > best_value:
                best_value, best_pick = value, pick
    return {"value": best_value, "pick": list(best_pick)}


def _exec_planning(data):
    grid, start, goal = data["grid"], tuple(data["start"]), tuple(data["goal"])
    rows, cols = len(grid), len(grid[0])
    queue, seen = deque([(start, 0)]), {start}
    while queue:
        (r, c), dist = queue.popleft()
        if (r, c) == goal:
            return dist
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] != "#" \
                    and (nr, nc) not in seen:
                seen.add((nr, nc))
                queue.append(((nr, nc), dist + 1))
    return None  # honestly unreachable


def _exec_constraint(data):
    variables, domain = data["variables"], data["domain"]
    assignment = {}

    def consistent(var, val):
        return all(assignment.get(other) != val for other in variables
                   if other != var)

    def backtrack(i):
        if i == len(variables):
            return dict(assignment)
        var = variables[i]
        for val in domain:
            if consistent(var, val):
                assignment[var] = val
                out = backtrack(i + 1)
                if out is not None:
                    return out
                del assignment[var]
        return None

    return backtrack(0)


_EXECUTORS = {"natural_language": _exec_natural_language,
              "code_generation": _exec_code_generation,
              "optimisation": _exec_optimisation,
              "planning": _exec_planning,
              "constraint": _exec_constraint}


def solve(problem: dict) -> dict:
    """Full AlgoPilot pipeline: steer -> (guide if needed) -> execute."""
    decision = steer(problem)
    formulation = guide(problem, decision)
    answer = _EXECUTORS[decision.paradigm](formulation["data"])
    return {"paradigm": decision.paradigm, "guided": formulation["formulated"],
            "answer": answer, "scores": decision.scores}


# ------------------------------------------------------------- baseline
def greedy_baseline(problem: dict):
    """One-method-fits-all baseline: a greedy / first-fit heuristic.

    This is the analogue of asking one LLM to answer everything in prose:
    it is fast and sometimes right, but it never optimises, never searches,
    and never backtracks, so structured problems expose it.
    """
    kind = problem.get("kind")
    data = problem.get("payload") or {}
    if kind == "optimisation":  # greedy by value density, no lookahead
        order = sorted(range(len(data["items"])),
                       key=lambda i: -data["items"][i][0] / data["items"][i][1])
        cap, total = data["capacity"], 0
        for i in order:
            if data["items"][i][1] <= cap:
                cap -= data["items"][i][1]
                total += data["items"][i][0]
        return {"value": total}
    if kind == "planning":  # Manhattan distance ignores walls entirely
        (r1, c1), (r2, c2) = data["start"], data["goal"]
        return abs(r1 - r2) + abs(c1 - c2)
    if kind == "constraint":  # first-fit, never backtracks
        out = {}
        for var in data["variables"]:
            for val in data["domain"]:
                if val not in out.values():
                    out[var] = val
                    break
            else:
                return None
        return out
    return solve(problem)["answer"]  # prose/code suit the baseline fine
