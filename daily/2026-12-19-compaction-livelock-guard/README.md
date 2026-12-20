# Compaction livelock guard

Daily build, 19 December 2026. A pure-Python (stdlib only) miniature of
self-induced livelock in LLM agent harnesses: the failure where context
compaction keeps evicting files the agent still needs, so it re-reads
them forever and never writes.

## Why this, today

Xu, Liu, Liu and Lu posted "Self-Induced Livelock in LLM Agent
Harnesses" (arXiv:2612.29384) on 17 December 2026; it surfaced in the
19 December arXiv digest. Their setup is the clever part: replace the
model with a cooperative script that reads whatever file is missing and
acts the moment all inputs are present. If even that script loops, the
harness alone is at fault. Paper-reported figures (theirs, not ours):
loops reproduced in six open-source harnesses; one pi run made 2,731
compactions and 2,730 repeated reads in 180 seconds without a single
write; one Hermes run sent 132 million input tokens with no result;
onset predictions from harness source plus one calibration run matched
60 of 62 pre-registered outcomes; and a governor counting compaction
epochs without externally visible progress stopped all 48 held-out
scripted loops, let all 48 control runs finish, and forwarded 86.8% to
99.8% fewer tokens on the loops.

## The mechanism

Five sizes decide everything: the floor `p` (content in every request:
system prompt, tool definitions), the summary `S` compaction leaves
behind, the tail `k` of recent tokens kept verbatim, the trigger
`theta` at which the harness compacts (below the window, to leave room
for a reply), and the working set `w` of inputs the next subgoal needs
visible together. The paper's lemma splits into three cases:

1. `w <= k` and `p + S + k + g <= theta`: every compaction keeps the
   working set. The subgoal completes.
2. `w > k` but `p + S + w + g <= theta`: a compaction may evict an
   input, but it also clears old history, so one reload finishes.
3. `w > k` and `p + S + w + g > theta`: after any compaction, no
   request ever holds the whole working set again. Livelock, even
   though the files fit the window the whole time.

## What the code does

`compaction_livelock.py` implements the lemma (`classify`), the
minimum trigger that can assemble a working set (`min_trigger`), a
simulation of the cooperative script against a compacting harness
(`run_harness`), and two defences: a progress `Governor` (the paper's
proxy monitor) and pinning the declared working set so compaction
evicts anything else first. `demo.py` runs one scaled-down pi-shaped
configuration (floor 2,000, summary 1,500, tail 6,000 holding two of
three 3,000-token files, trigger 9,000) four ways, plus two controls.

Measured here:

| run | outcome | reads | compactions | tokens forwarded |
| --- | --- | ---: | ---: | ---: |
| unguarded (60-step cap) | livelock-capped | 60 | 57 | 556,500 |
| with progress governor | governor-stop | 6 | 4 | 43,500 |
| working set pinned | wrote | 3 | 1 | 27,500 |
| trigger raised to minimum (12,500) | wrote | 3 | 0 | 26,000 |
| control: small files, roomy trigger | wrote | 3 | 0 | 17,000 |
| control: reloads case, old history | wrote | 4 | 1 | 52,000 |

The unguarded eviction cycle rotates `a.py -> b.py -> c.py` exactly as
the lemma predicts: each re-read pushes the context over the trigger
and the next compaction evicts a different file. The governor forwarded
92.2% fewer tokens than the capped unguarded run (in the same range as
the paper's 86.8% to 99.8%, though this is a toy, not a replication).
The boundary is sharp in the tests: at the computed minimum trigger
the classification flips from livelock to reloads, and one token below
it still livelocks.

## Takeaway for agent builders

A governor bounds the damage, but the structural fixes are cheap once
you can compute them: size the trigger from the working set
(`p + S + w + g`), pin declared inputs against eviction, or shrink
the summary. The dangerous configurations are the ones where every
individual piece looks reasonable (a modest tail, a cautious trigger,
a thorough summary) and only the sum is impossible.

## Run it

```bash
python3 demo.py
python3 -m unittest test_compaction_livelock -v   # 12 tests
```

Source: https://arxiv.org/abs/2612.29384 (submitted 17 Dec 2026).
