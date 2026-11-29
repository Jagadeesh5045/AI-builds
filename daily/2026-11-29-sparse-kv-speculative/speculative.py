"""
Sparse-KV speculative decoding, in miniature.

Trending context (28 Nov 2026): Tencent's Hunyuan infrastructure team
open-sourced DFly2, a 0.85B-parameter speculative-decoding drafter that
reuses the *target* model's sparse KV cache instead of building its own
full cache: each draft token attends to at most 2,048 positions of the
target cache. Reported figures (theirs, not measured here): up to 4.2x
generation speedup on long-context and agentic work, and up to 81% more
throughput on DeepSeek-V4.1-Flash at a 64K SWE context.

This toy isolates the two ideas that make that work:

1. Speculative decoding itself. A cheap draft model proposes gamma
   tokens; the expensive target model verifies all of them in ONE
   parallel forward pass. Under greedy verification the output is
   *exactly* the target model's own greedy output - speculation changes
   the cost, never the result. The win depends only on the acceptance
   rate alpha and the draft/target cost ratio.

2. Sparse KV reuse for the drafter. At a 64K context a drafter with its
   own full attention pays 64K positions per draft token. Selecting the
   top-k cache positions by query-key similarity (k capped, 2,048 in
   DFly2) cuts that by 32x at 64K, at the price of occasionally missing
   a position the full cache would have used.

Everything is stdlib-only. The "models" are seeded bigram-style
transition tables over a 32-token vocabulary: the target is sharp, the
draft is a noised, smoothed copy of it, so acceptance is realistic
(neither 0 nor 1) and tunable via the noise level.
"""

import math
import random

VOCAB = 32


def make_models(seed=7, draft_noise=0.35):
    """Return (target, draft) transition tables: list of rows, each a
    probability distribution over the next token given the current one.

    The target row is a sparse, sharp distribution. The draft row mixes
    the target row with a perturbed copy, mimicking a smaller model that
    mostly agrees with the target but is less certain.
    """
    rng = random.Random(seed)
    target = []
    for _ in range(VOCAB):
        weights = [rng.random() ** 8 for _ in range(VOCAB)]  # sharp
        total = sum(weights)
        target.append([w / total for w in weights])
    draft = []
    for row in target:
        noisy = [max(p + rng.uniform(-draft_noise, draft_noise) * p, 1e-4)
                 for p in row]
        total = sum(noisy)
        draft.append([w / total for w in noisy])
    return target, draft


def greedy_next(dist):
    return max(range(len(dist)), key=lambda i: dist[i])


def autoregressive(target, start, n_tokens):
    """Plain greedy decoding with the target model: one target forward
    per token. This is the ground truth speculative decoding must match.
    """
    out, cur = [], start
    for _ in range(n_tokens):
        cur = greedy_next(target[cur])
        out.append(cur)
    return out


def expected_tokens_per_step(alpha, gamma):
    """Closed form: expected tokens emitted per verification step when
    each drafted token is independently accepted with prob. alpha.
    Sum_{i=0}^{gamma} alpha^i  (i accepted drafts + 1 target token)."""
    return sum(alpha ** i for i in range(gamma + 1))


def speculative_decode(target, draft, start, n_tokens, gamma=4):
    """Greedy speculative decoding.

    Per step: the draft proposes gamma tokens (gamma cheap forwards),
    the target verifies them in one parallel forward (costed as one
    target forward). Accepted drafts are kept; at the first mismatch
    the target's own token replaces the draft and the rest are dropped;
    if all gamma are accepted, the target also emits one bonus token.

    Returns (tokens, stats) where tokens == autoregressive(target, ...)
    exactly, and stats counts forwards and acceptances.
    """
    out, cur = [], start
    stats = {"target_forwards": 0, "draft_forwards": 0,
             "drafted": 0, "accepted": 0, "steps": 0}
    while len(out) < n_tokens:
        stats["steps"] += 1
        # Draft phase: gamma proposals chained through the draft model.
        proposals, dcur = [], cur
        for _ in range(gamma):
            dcur = greedy_next(draft[dcur])
            proposals.append(dcur)
            stats["draft_forwards"] += 1
            stats["drafted"] += 1
        # Verify phase: one parallel target pass over the proposals.
        stats["target_forwards"] += 1
        tcur, accepted_here = cur, 0
        for prop in proposals:
            t_next = greedy_next(target[tcur])
            if t_next == prop:
                out.append(prop)
                tcur = prop
                accepted_here += 1
            else:
                out.append(t_next)  # target corrects the draft
                tcur = t_next
                break
        else:
            # All drafts accepted: the same target pass yields a bonus.
            out.append(greedy_next(target[tcur]))
        stats["accepted"] += accepted_here
        cur = out[-1]
    return out[:n_tokens], stats


def speedup_model(alpha, gamma, draft_cost_ratio):
    """Wall-clock speedup of speculative decoding vs autoregressive,
    in units where one target forward costs 1 and one draft forward
    costs draft_cost_ratio. Tokens per step / cost per step."""
    tokens = expected_tokens_per_step(alpha, gamma)
    cost = 1.0 + gamma * draft_cost_ratio
    return tokens / cost


# ---------------------------------------------------------------------
# Sparse KV reuse: the DFly2 half of the demo.
# ---------------------------------------------------------------------

def make_kv_cache(n_positions, dim=16, seed=11):
    """Synthetic keys: most positions are background noise, a few are
    'relevant' spikes aligned with a planted query direction."""
    rng = random.Random(seed)
    query = [rng.gauss(0, 1) for _ in range(dim)]
    keys = []
    relevant = set(rng.sample(range(n_positions), max(1, n_positions // 50)))
    for i in range(n_positions):
        if i in relevant:
            keys.append([q + rng.gauss(0, 0.3) for q in query])
        else:
            keys.append([rng.gauss(0, 1) for _ in range(dim)])
    return query, keys, relevant


def sparse_select(query, keys, cap):
    """Top-cap positions by query-key dot product: the sparse subset a
    DFly2-style drafter would attend to, instead of the full cache."""
    scored = sorted(range(len(keys)),
                    key=lambda i: sum(q * k for q, k in zip(query, keys[i])),
                    reverse=True)
    return set(scored[:cap])


def main():
    target, draft = make_models()
    n, gamma = 200, 4
    truth = autoregressive(target, start=3, n_tokens=n)
    tokens, stats = speculative_decode(target, draft, start=3,
                                       n_tokens=n, gamma=gamma)
    assert tokens == truth, "speculative output must match target greedy"
    alpha = stats["accepted"] / stats["drafted"]
    print(f"tokens generated          : {n} (identical to target-only greedy)")
    print(f"verification steps        : {stats['steps']}")
    print(f"target forwards           : {stats['target_forwards']} "
          f"(vs {n} autoregressive)")
    print(f"draft forwards            : {stats['draft_forwards']}")
    print(f"draft acceptance rate     : {alpha:.3f}")
    print(f"tokens per target forward : {n / stats['target_forwards']:.2f}")
    print(f"modelled speedup (draft cost 0.05x target): "
          f"{speedup_model(alpha, gamma, 0.05):.2f}x")
    print(f"modelled speedup (draft cost 0.20x target): "
          f"{speedup_model(alpha, gamma, 0.20):.2f}x")

    print()
    for ctx in (4096, 65536):
        query, keys, relevant = make_kv_cache(ctx)
        for cap in (2048,):
            if cap >= ctx:
                continue
            picked = sparse_select(query, keys, cap)
            recall = len(picked & relevant) / len(relevant)
            print(f"context {ctx:>6}: drafter attends to {cap} of {ctx} "
                  f"positions ({ctx / cap:.0f}x less KV work), "
                  f"relevant-position recall {recall:.3f}")


if __name__ == "__main__":
    main()
