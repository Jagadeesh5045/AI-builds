# AutoFA-style agent trace failure mining

Daily build, 17 Dec 2026.

## Trending topic

On 17 Dec 2026 NVIDIA unveiled AutoFA, an open-source research preview
that analyses agent traces, surfaces recurring failure patterns, and
turns them into checks you can rerun after a fix (reported in the
17 Dec 2026 AI digest at ai.jenquist.com). LangChain's raven-1 landed
the same day on the neighbouring problem, grading every production
agent run cheaply. The shared thesis: agent failures are no longer a
reading problem, they are a mining problem. Nobody can eyeball ten
thousand traces, but the failure modes repeat.

This is a deterministic, stdlib-only miniature of the AutoFA loop.
There is no model in it: pattern mining plus lift scoring does the work.

## What the code shows

`trace_mining.py`:

1. **Traces** are sequences of `(tool, outcome)` steps with a
   success/failure label.
2. **Mining**: contiguous step n-grams (length 2 to 3) scored by
   support, confidence `P(fail | pattern)`, and lift over the base
   failure rate. Lift is what separates a real failure signature from
   a step that appears in most traces either way.
3. **De-duplication**: a 3-gram and its own sub-2-gram usually cover
   the same failing traces, so near-duplicates are dropped by Jaccard
   overlap of their failing-trace sets, preferring the shorter pattern.
4. **Checks**: each surviving pattern becomes a rerunnable check,
   "this exact step sequence must not appear". Rerun after a fix; a
   check that fires again means the failure mode has regressed.

`generate_traces` plants three failure modes in 400 seeded traces,
each with a healthy contrast behaviour (same first bad step, handled
correctly), which forces the miner to learn sequences rather than
single steps:

- empty search retried unchanged, vs empty search then reformulate
- auth expired retried without refresh, vs refresh then retry
- upload timeout retried whole, vs chunked upload

The miner never sees the planted labels; they exist only to score it.

## Measured results (seed 17, `python3 demo.py`)

- 400 traces, 149 failures (37.2% base rate). Planted: 57 empty-search
  loops, 45 timeout whole-retries, 36 auth retries, 11 signature-less
  noise failures.
- Mined exactly the three planted patterns, each at confidence 1.00
  and lift 2.68x, covering 38.3%, 30.2% and 24.2% of all failures.
- Generated checks as a failure predictor: precision 1.000,
  recall 0.926. The 11 false negatives are exactly the noise failures,
  which no pattern check can catch, and the demo says so.
- After simulating the three fixes, failures drop 149 to 11 and no
  check fires. That quiet rerun is the regression gate.

## Run it

```bash
python3 demo.py
python3 -m unittest   # 9 tests
```

## Limits, stated plainly

Synthetic traces with clean planted signatures flatter the miner:
real traces have paraphrased tool names, interleaved sub-agents and
partial labels, which is presumably why AutoFA is a research preview
with a model in the loop rather than a regex. What transfers is the
loop shape: mine, score by lift, dedupe, emit checks, rerun after
the fix.
