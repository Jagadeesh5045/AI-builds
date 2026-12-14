# Nanolize miniature: rewrite it smaller, prove nothing changed

**Trending:** Nvidia Research introduced Nanolize on 14 December 2026, a
harness in which AI coding agents rewrite whole open-source libraries from
scratch into compact "nano" versions. The reported results: rewrites with
45 to 59 percent less code (one summary measured 45.3 percent fewer tokens)
that still pass every one of 715 frozen behaviour checks. The vendor numbers
are theirs; the discipline is the interesting part, and it transfers to any
codebase: freeze behaviour first, shrink second, and let the checks, not
confidence, decide whether the rewrite is safe.

## What this demo does

A small TF-IDF retrieval library (tokenise, stopwords, TF-IDF vectors,
cosine search, text chunking, top terms) is included twice:

- `original_lib.py`: written longhand, explicit loops everywhere (145
  non-empty lines).
- `nano_lib.py`: the same public API rewritten compactly with `Counter`,
  comprehensions and shared work done once (56 non-empty lines).

`checks.py` is the freeze: 10 golden literal checks plus a 91-case
equivalence battery (fixed documents, queries, chunk settings) comparing
the two implementations, floats to 1e-12. `nanolize.py` measures both
files and only returns PASS if the rewrite is smaller on every metric AND
every frozen check passes.

## Verified results (run locally, Python standard library only)

```text
metric        original      nano   reduction
lines              145        56       61.4%
chars             4885      2666       45.4%
ast_nodes          991       589       40.6%
tokens            1111       678       39.0%
frozen checks: 101/101 passed
verdict: PASS
```

Unit tests: 7/7 passing (`python3 -m unittest`).

## Two honest findings from building it

1. **A compact rewrite can change chunking silently.** The first nano
   `chunk_text` used a plain `range` of starts and produced an extra tail
   chunk the original never emitted, because the original stops as soon as
   a chunk reaches the end of the text. The frozen battery caught it before
   anything shipped. This is exactly the failure mode the freeze exists for.
2. **"Same behaviour" needs a tolerance.** The rewrite's search scores are
   not bit-identical to the original's: summation order differs, and float
   addition is not associative. Rankings and scores agree to 1e-12, so the
   checks compare with that tolerance rather than pretending floats are
   exact.

## Run it

```bash
python3 nanolize.py        # size table + frozen checks + verdict
python3 checks.py          # frozen checks only
python3 -m unittest -v     # unit tests
```

## Why it matters for real work

Library rewrites, LLM refactors and "let the agent tidy this up" changes
all share one risk: the new code looks cleaner while doing something
slightly different. Freezing golden behaviour before the rewrite, and
gating on it afterwards, turns that risk into a checkable claim. The same
pattern works for data pipelines: record the original's outputs on fixed
inputs, refactor, compare.
