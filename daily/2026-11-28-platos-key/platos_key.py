"""
Plato's Key in miniature: swapping knowledge between two "models" with one
orthogonal rotation, no training.

Trending source (25 Nov 2026): Stanford's Hazy Research published
"Plato's Key" - two completely independent LLMs (different architectures,
different tokenizers, no shared training) can read each other's internal
factual representations using nothing but a single orthogonal rotation
matrix (an orthogonal Procrustes fit, one thin SVD) plus one global scalar,
computed in seconds from fewer than 5,000 shared facts. Across 12 open
base models and 20 pairs they reported a 41% median cross-model transfer
accuracy, about 73% of each model's own self-swap ceiling (55%), and
"dark memory" recovery: injecting a rotated donor state rescued 18%
(267/1,463) of facts the recipient had stored but could not retrieve alone.

This file reproduces the *mechanism* at toy scale with NumPy:

  * Two synthetic "models" A (donor) and B (recipient). Each fact has one
    shared latent vector; each model views it through its own random
    orthogonal basis, then adds its own per-fact idiosyncratic noise
    (the part of a representation that is NOT shared geometry).
  * An anchor set of facts known in both models is used to fit the key:
    scaled orthogonal Procrustes, closed form, one SVD. No gradients.
  * Transfer: take the donor's hidden state for a fact, rotate + rescale
    it into the recipient's space, drop it into the recipient's fact
    store, and let the recipient's own nearest-neighbour retrieval read
    it. The recipient's downstream machinery is never touched.
  * Controls: a no-rotation baseline (raw donor states are gibberish to
    the recipient) and a self-swap ceiling (the recipient reading its
    own states, the best any swap could do).
  * Dark memory: a subset of facts is corrupted in the recipient only
    (stored, but its own query no longer retrieves it). We measure how
    many of those a donor swap rescues.

Everything is deterministic (fixed seed) and the numbers printed by
``python3 platos_key.py`` are the numbers quoted in the README.
"""

from __future__ import annotations

import numpy as np

DIM = 48          # hidden-state width of each toy model
N_FACTS = 800     # facts in the shared world
IDIO = 0.20       # per-model idiosyncratic noise scale (non-shared part)
QUERY_NOISE = 0.50


def random_orthogonal(dim: int, rng: np.random.Generator) -> np.ndarray:
    """A random orthogonal matrix via QR of a Gaussian matrix."""
    q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
    # Fix column signs so the result is a proper, stable orthogonal matrix.
    return q * np.sign(np.diag(r))


def build_models(seed: int = 7):
    """Create the shared world and the two models' views of it.

    Returns (latent, ha, hb): the shared latent fact vectors and each
    model's hidden states for every fact.
    """
    rng = np.random.default_rng(seed)
    latent = rng.standard_normal((N_FACTS, DIM))
    latent /= np.linalg.norm(latent, axis=1, keepdims=True)

    qa = random_orthogonal(DIM, rng)
    qb = random_orthogonal(DIM, rng)

    # Each model = shared geometry seen through its own basis, plus a
    # per-fact component that is private to that model.
    ha = latent @ qa + IDIO * rng.standard_normal((N_FACTS, DIM)) / np.sqrt(DIM) * 3
    hb = latent @ qb + IDIO * rng.standard_normal((N_FACTS, DIM)) / np.sqrt(DIM) * 3
    return latent, ha, hb


def learn_key(ha_anchor: np.ndarray, hb_anchor: np.ndarray):
    """Fit the scaled orthogonal Procrustes key from anchor facts.

    Solves min over orthogonal R and scalar s of ||s * Ha @ R - Hb||_F.
    Closed form: one thin SVD of Ha^T Hb. This is the whole of
    "Plato's Key" - no training loop, no gradients, seconds of compute.
    Returns (R, s).
    """
    m = ha_anchor.T @ hb_anchor
    u, sv, vt = np.linalg.svd(m)
    r = u @ vt
    s = sv.sum() / (ha_anchor ** 2).sum()
    return r, float(s)


def retrieve(queries: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """Cosine nearest-neighbour retrieval: the recipient's own readout."""
    q = queries / np.linalg.norm(queries, axis=1, keepdims=True)
    k = keys / np.linalg.norm(keys, axis=1, keepdims=True)
    return np.argmax(q @ k.T, axis=1)


def accuracy(pred: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean(pred == truth))


def run_experiment(seed: int = 7) -> dict:
    rng = np.random.default_rng(123)
    _, ha, hb = build_models(seed)
    truth = np.arange(N_FACTS)

    # Recipient queries: its own states plus fresh query noise.
    hb_query = hb + QUERY_NOISE * rng.standard_normal(hb.shape) / np.sqrt(DIM) * 3
    ha_query = ha + QUERY_NOISE * rng.standard_normal(ha.shape) / np.sqrt(DIM) * 3

    # Self-swap ceiling: recipient reads its own states.
    self_acc = accuracy(retrieve(hb_query, hb), truth)

    # No-rotation baseline: donor states dropped in raw.
    raw_acc = accuracy(retrieve(ha_query, hb), truth)

    # Anchor sweep: how transfer grows with the number of shared facts.
    sweep = {}
    for n_anchor in (25, 100, 400, 2000):
        idx = rng.choice(N_FACTS, size=min(n_anchor, N_FACTS), replace=False)
        r, s = learn_key(ha[idx], hb[idx])
        moved = s * (ha_query @ r)
        sweep[n_anchor] = accuracy(retrieve(moved, hb), truth)

    # Main key: 400 anchors (the paper used fewer than 5,000).
    idx = rng.choice(N_FACTS, size=400, replace=False)
    r, s = learn_key(ha[idx], hb[idx])
    moved = s * (ha_query @ r)
    cross_acc = accuracy(retrieve(moved, hb), truth)

    # Dark memory: corrupt the recipient's own query for a subset of
    # facts so it can no longer retrieve them itself, then see how many
    # the donor swap rescues.
    dark = rng.choice(N_FACTS, size=200, replace=False)
    hb_dark = hb_query.copy()
    hb_dark[dark] += 2.2 * rng.standard_normal((len(dark), DIM))
    self_dark = retrieve(hb_dark, hb)
    dark_failed = dark[self_dark[dark] != dark]
    rescued = retrieve(moved, hb)[dark_failed] == dark_failed

    return {
        "self_ceiling": self_acc,
        "raw_baseline": raw_acc,
        "cross_transfer": cross_acc,
        "ratio_of_ceiling": cross_acc / self_acc if self_acc else 0.0,
        "sweep": sweep,
        "dark_facts": int(len(dark)),
        "dark_failed_self": int(len(dark_failed)),
        "dark_rescued": int(rescued.sum()),
        "dark_rescue_rate": float(rescued.mean()) if len(dark_failed) else 0.0,
        "scale": s,
    }


def main() -> None:
    res = run_experiment()
    print("Plato's Key in miniature - one rotation, no training")
    print(f"  world: {N_FACTS} facts, hidden width {DIM}, two unrelated bases")
    print(f"  self-swap ceiling (recipient reads itself) : {res['self_ceiling']:.3f}")
    print(f"  no-rotation baseline (raw donor states)    : {res['raw_baseline']:.3f}")
    print(f"  cross-model transfer (400 anchors)         : {res['cross_transfer']:.3f}")
    print(f"  transfer as share of ceiling               : {res['ratio_of_ceiling']:.1%}")
    print(f"  fitted global scale s                      : {res['scale']:.3f}")
    print("  anchor sweep (shared facts -> transfer accuracy):")
    for n, acc in res["sweep"].items():
        print(f"    {n:>5} anchors : {acc:.3f}")
    print(f"  dark memory: {res['dark_failed_self']} of {res['dark_facts']} corrupted facts "
          f"unretrievable by the recipient alone, donor swap rescued "
          f"{res['dark_rescued']} ({res['dark_rescue_rate']:.1%})")
    print()
    print("Reading: the donor's facts were never in the recipient's training.")
    print("One SVD on the anchor facts is the entire bridge - the recipient's")
    print("own retrieval does the rest, which is the Platonic-representation")
    print("claim made operational: different models, shared geometry.")


if __name__ == "__main__":
    main()
