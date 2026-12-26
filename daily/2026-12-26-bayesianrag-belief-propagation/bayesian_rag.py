"""BayesianRAG miniature: belief propagation over a multi-hop query tree.

Trending source (23 Dec 2026, covered in 25 Dec AI briefs):
  Mu, Zhao and Xu, "BayesianRAG: Community-Grounded Belief Propagation for
  Adaptive Multi-Hop Retrieval-Augmented Generation", arXiv:2612.38516.
  The authors model multi-hop RAG as adaptive answerability estimation over
  a query tree: graph communities guide decomposition and retrieval, each
  node carries a local answerability belief and a root-level contribution,
  beliefs propagate to a root posterior, and Expected Posterior Improvement
  (EPI) selects the node whose further retrieval is globally most useful,
  instead of expanding by local confidence alone. They report better answer
  quality and evidence recall than strong RAG baselines on four multi-hop
  QA benchmarks (their figures, not reproduced here).

This stdlib-only miniature isolates the selection rule, which is the part
that transfers to any RAG stack:

  * A root question decomposes into required sub-questions (hops). The root
    posterior is a weighted noisy-AND of hop beliefs: one weak hop caps
    the whole answer, however confident the other hops look.
  * Each hop also has distractor candidates: passages with high local
    retrieval confidence but low root contribution and a mismatched graph
    community. Expanding them feels locally good and helps the root
    almost not at all.
  * Greedy expansion picks the highest local confidence next (the failure
    mode the paper names: local confidence-based expansion).
  * EPI expansion picks the candidate with the largest expected increase
    in the *root* posterior, where the expected belief after retrieval is
    discounted by community coherence: evidence from the question's own
    community is expected to land, cross-community evidence mostly is not.

Both strategies get the same expansion budget on the same synthetic
questions. All data is synthetic and labelled as such; nothing here
measures a real corpus or a real LLM.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

EPS = 1e-9


def clip(p: float) -> float:
    return min(1.0 - EPS, max(EPS, p))


@dataclass
class Node:
    """One query-tree node: a required hop, or a distractor candidate."""

    name: str
    community: str
    belief: float            # current P(this node is answerable)
    contribution: float      # root-level weight w in the noisy-AND
    local_confidence: float  # retrieval score a greedy expander would see
    ceiling: float           # belief if retrieval fully succeeds (hidden)
    is_gold_hop: bool        # True if the root genuinely needs this node
    estimated_contribution: float = 0.0  # what the estimator believes w is
    expanded: bool = False

    def __post_init__(self):
        if not self.estimated_contribution:
            self.estimated_contribution = self.contribution


@dataclass
class Question:
    root: str
    community: str
    nodes: list[Node] = field(default_factory=list)

    def gold_hops(self) -> list[Node]:
        return [n for n in self.nodes if n.is_gold_hop]


def root_posterior(nodes: list[Node]) -> float:
    """Weighted noisy-AND over the required hops only.

    P(root) = prod_i p_i ** w_i, with weights normalised to sum to 1.
    Distractors never enter: they are not part of the decomposition, so
    no amount of confidence in them can raise the root.
    """
    hops = [n for n in nodes if n.is_gold_hop]
    total_w = sum(n.contribution for n in hops)
    log_p = sum(n.contribution * math.log(clip(n.belief)) for n in hops)
    return math.exp(log_p / total_w)


def community_coherence(question: Question, node: Node) -> float:
    """How much retrieved evidence is expected to actually land.

    Same-community evidence is grounded in the question's graph community;
    cross-community evidence is usually about a different entity cluster,
    so only a fraction of its apparent promise is expected to convert.
    """
    return 0.9 if node.community == question.community else 0.25


def expected_belief_after(question: Question, node: Node) -> float:
    """E[belief] after one retrieval round, before seeing the result.

    The estimator cannot see the hidden ceiling. It expects retrieval to
    close a coherence-discounted share of the remaining gap to certainty,
    scaled by how promising the local retrieval score looks.
    """
    gap = 1.0 - node.belief
    promise = 0.35 + 0.65 * node.local_confidence
    return clip(node.belief + gap * promise * community_coherence(question, node))


def expected_posterior_improvement(question: Question, node: Node) -> float:
    """EPI: expected gain in the root posterior from expanding this node.

    For a distractor the gain is small however confident it looks locally,
    because its estimated root contribution is small. For a gold hop the
    gain is largest where belief is low and contribution is high: the
    bottleneck hop, which is precisely what local confidence ignores.
    """
    # The estimator does not know the true decomposition: it propagates
    # beliefs over estimated contributions for every candidate, so a
    # distractor it half-believes in gets a small positive EPI, not zero.
    # The realised root posterior still only counts true hops.
    def estimated_root() -> float:
        total_w = sum(n.estimated_contribution for n in question.nodes)
        log_p = sum(
            n.estimated_contribution * math.log(clip(n.belief))
            for n in question.nodes
        )
        return math.exp(log_p / total_w)

    before = estimated_root()
    saved = node.belief
    node.belief = expected_belief_after(question, node)
    after = estimated_root()
    node.belief = saved
    return after - before


def expand(node: Node) -> None:
    """Run one retrieval round: belief moves toward its hidden ceiling.

    Realised movement is partial (retrieval rarely settles a hop fully),
    and cross-community distractors barely move at all, which is the
    noise the community grounding is meant to avoid paying for.
    """
    node.expanded = True
    step = 0.85 if node.is_gold_hop else 0.3
    node.belief = clip(node.belief + step * (node.ceiling - node.belief))


def run_strategy(question: Question, budget: int, strategy: str) -> dict:
    """Expand up to `budget` nodes under one selection rule."""
    picked: list[str] = []
    for _ in range(budget):
        candidates = [n for n in question.nodes if not n.expanded]
        if not candidates:
            break
        if strategy == "greedy":
            choice = max(candidates, key=lambda n: n.local_confidence)
        elif strategy == "epi":
            choice = max(
                candidates,
                key=lambda n: expected_posterior_improvement(question, n),
            )
        else:
            raise ValueError(f"unknown strategy: {strategy}")
        expand(choice)
        picked.append(choice.name)
    gold = {n.name for n in question.gold_hops()}
    return {
        "picked": picked,
        "root_posterior": root_posterior(question.nodes),
        "gold_selected": sum(1 for name in picked if name in gold),
        "wasted": sum(1 for name in picked if name not in gold),
    }


COMMUNITIES = ["payments", "identity", "shipping", "support", "billing"]


def make_question(rng: random.Random, index: int) -> Question:
    """One synthetic multi-hop question with a bottleneck and distractors.

    Four required hops: two already well evidenced, one middling, and one
    bottleneck with low belief but a middling local score. Two
    distractors carry high local confidence, sit in
    other communities, and contribute nothing to the root. That asymmetry
    is the paper's named failure mode, built in on purpose and labelled.
    """
    community = COMMUNITIES[index % len(COMMUNITIES)]
    others = [c for c in COMMUNITIES if c != community]
    hops = [
        Node(f"q{index}-hop-a", community, belief=rng.uniform(0.85, 0.95),
             contribution=1.0, local_confidence=rng.uniform(0.80, 0.90),
             ceiling=0.98, is_gold_hop=True),
        Node(f"q{index}-hop-b", community, belief=rng.uniform(0.80, 0.92),
             contribution=1.0, local_confidence=rng.uniform(0.78, 0.88),
             ceiling=0.97, is_gold_hop=True),
        Node(f"q{index}-hop-c", community, belief=rng.uniform(0.45, 0.65),
             contribution=1.2, local_confidence=rng.uniform(0.55, 0.70),
             ceiling=0.95, is_gold_hop=True),
        Node(f"q{index}-hop-d", community, belief=rng.uniform(0.15, 0.35),
             contribution=1.5, local_confidence=rng.uniform(0.45, 0.60),
             ceiling=0.94, is_gold_hop=True),
    ]
    distractors = [
        Node(f"q{index}-distractor-{i}", others[i % len(others)],
             belief=rng.uniform(0.70, 0.90), contribution=0.0,
             local_confidence=rng.uniform(0.80, 0.96),
             ceiling=0.95, is_gold_hop=False,
             estimated_contribution=rng.uniform(0.05, 0.35))
        for i in range(2)
    ]
    nodes = hops + distractors
    rng.shuffle(nodes)
    return Question(root=f"q{index}", community=community, nodes=nodes)


def fresh_copy(question: Question) -> Question:
    """Deep-enough copy so both strategies face identical starting beliefs."""
    return Question(
        root=question.root,
        community=question.community,
        nodes=[Node(**vars(n)) for n in question.nodes],
    )


def run_experiment(n_questions: int = 60, budget: int = 2, seed: int = 20261226) -> dict:
    rng = random.Random(seed)
    questions = [make_question(rng, i) for i in range(n_questions)]
    results = {}
    for strategy in ("greedy", "epi"):
        runs = [run_strategy(fresh_copy(q), budget, strategy) for q in questions]
        results[strategy] = {
            "mean_root_posterior": sum(r["root_posterior"] for r in runs) / n_questions,
            "gold_selected": sum(r["gold_selected"] for r in runs),
            "wasted": sum(r["wasted"] for r in runs),
            "expansions": n_questions * budget,
        }
    results["n_questions"] = n_questions
    results["budget"] = budget
    results["initial_root_posterior"] = (
        sum(root_posterior(q.nodes) for q in questions) / n_questions
    )
    return results


def main() -> None:
    results = run_experiment()
    print("BayesianRAG miniature: greedy local confidence vs Expected Posterior Improvement")
    print(f"synthetic questions: {results['n_questions']}, expansion budget per question: {results['budget']}")
    print(f"mean root posterior before any expansion: {results['initial_root_posterior']:.3f}")
    print()
    print(f"{'strategy':<10} {'root posterior':>15} {'gold hops picked':>17} {'wasted expansions':>18}")
    for strategy in ("greedy", "epi"):
        r = results[strategy]
        print(
            f"{strategy:<10} {r['mean_root_posterior']:>15.3f} "
            f"{r['gold_selected']:>10}/{r['expansions']:<6} {r['wasted']:>18}"
        )
    print()
    print("Reading: greedy spends its budget on the most locally confident")
    print("passages, which are cross-community distractors that cannot raise")
    print("the root. EPI spends it on the bottleneck hop, where the expected")
    print("root gain is largest. Synthetic data: this isolates the selection")
    print("rule, it does not measure a real corpus or reproduce the paper.")


if __name__ == "__main__":
    main()
