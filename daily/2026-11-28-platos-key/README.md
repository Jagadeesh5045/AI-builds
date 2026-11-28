# Plato's Key in miniature: one rotation swaps knowledge between two models

**Trending, 25 Nov 2026:** Stanford's Hazy Research published *Plato's Key*:
two completely independent LLMs, different architectures, different
tokenizers, zero shared training, can read each other's internal factual
representations using nothing more than a single orthogonal rotation matrix
plus one global scalar. The key is a closed-form orthogonal Procrustes fit
(one thin SVD) from fewer than 5,000 shared facts, computed in seconds, with
no fine-tuning and no weight changes. Reported results across 12 open base
models and 20 pairs: 41% median cross-model transfer accuracy, about 73% of
each model's own self-swap ceiling (55%), and "dark memory" recovery, where a
rotated donor state rescued 18% (267 of 1,463) of facts the recipient had
stored in its weights but could not retrieve on its own.

## What this demo does

`platos_key.py` rebuilds the mechanism at toy scale with NumPy only:

- A shared world of 800 facts, each a latent vector of width 48.
- Two "models" that never share anything: each views the world through its
  own random orthogonal basis and adds its own per-fact idiosyncratic noise,
  the part of a representation that is not shared geometry.
- The key: scaled orthogonal Procrustes on anchor facts known to both
  models. One SVD of `Ha^T Hb`, a rotation `R = U Vt`, and one scalar `s`.
- Transfer: rotate and rescale a donor hidden state, drop it into the
  recipient's fact store, and let the recipient's own cosine
  nearest-neighbour retrieval read it. Nothing downstream is touched.
- Controls: a no-rotation baseline and a self-swap ceiling, plus a dark
  memory test where the recipient's own query for 200 facts is corrupted
  and we count how many the donor swap rescues.

## Verified results (fixed seed, `python3 platos_key.py`)

| Measure | Accuracy |
|---|---|
| Self-swap ceiling (recipient reads its own states) | 0.949 |
| No-rotation baseline (raw donor states dropped in) | 0.000 |
| Cross-model transfer, key fitted on 400 anchors | 0.569 |
| Transfer as a share of the ceiling | 59.9% |

Anchor sweep (transfer accuracy as the shared-fact set grows):
25 anchors 0.049, 100 anchors 0.388, 400 anchors 0.552, 2,000 anchors 0.579.
The key saturates fast: a few hundred shared facts buy almost all of the
transfer the geometry allows, which matches the paper's "fewer than 5,000
facts" finding at real scale.

Dark memory: 199 of the 200 corrupted facts were unretrievable by the
recipient alone; the donor swap rescued 114 of them (57.3%). The toy rescue
rate is higher than the paper's 18% because the toy donor is clean where the
recipient is corrupted; the point is the direction, a fact can be present in
a model's weights, unreachable by its own query, and still recoverable
through another model's geometry.

## Why it matters

If independently trained models converge on shared geometry (the Platonic
Representation Hypothesis), then representations become portable: knowledge
audits, model merging, and cross-model interpretability stop needing
per-pair trained adapters. The engineering version is blunt: before
training a translator between two models' latent spaces, fit the rotation.
It costs one SVD.

## Run it

```bash
python3 platos_key.py          # prints the full scoreboard above
python3 -m unittest test_platos_key -v   # 6 tests, all passing
```

Tests cover: the fitted key is exactly orthogonal, the noiseless case
recovers the true rotation to numerical precision, transfer beats the raw
baseline by a wide margin while staying below the self ceiling, more
anchors do not hurt, and dark-memory rescue is real but partial.

Pure NumPy, deterministic, no downloads, no API keys.
