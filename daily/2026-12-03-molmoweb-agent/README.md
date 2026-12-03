# MolmoWeb-style agent: one action at a time, grounded in the viewport

**Trending topic (2 December 2026):** Ai2 released MolmoWeb 2, an
open-weight family of autonomous web browsing agents (4B, 9B and 27B,
Apache 2.0, fine-tuned from Alibaba's Qwen3.5). The agents take a page
screenshot plus a natural-language task and output a single structured
navigation action per step: click, type or scroll. Ai2 reported, in its
own evaluations on live websites, a 75.3% task success rate for the 27B
model on Online-Mind2Web, ahead of Anthropic's Claude Opus 4.6 at 65.8%
on the same benchmark. Those figures are Ai2's, not this demo's.

## What this code shows

The interesting design constraint is not browsing itself, it is
*grounding*: naming the right control is useless if the agent cannot
tell where it is, or whether it is on screen at all. This stdlib-only
demo rebuilds that loop:

- `Browser`: a simulated page of elements with real bounding boxes, a
  600px viewport and a scroll offset. A click only lands if the point is
  inside an element's box and the box intersects the viewport. Typing
  into an off-screen input misses too.
- `GroundedAgent`: scores what a screenshot would show (label overlap,
  control kind, viewport status), fills a required input first, scrolls
  when the best match is below the fold, and otherwise clicks the
  element's centre as a viewport-relative point. Exactly one action per
  step, like MolmoWeb.
- `TextOnlyAgent`: identical label matching, but no coordinates and no
  viewport. It clicks off-screen controls by identity, forever.
- `RandomAgent`: seeded random clicking, as a floor.

## Results (measured here, 40 seeded tasks, 10-step budget)

| Agent | Success | Avg actions | Missed actions |
|---|---|---|---|
| Grounded | 40/40 = 100% | 1.93 | 0 |
| Text-only | 20/40 = 50% | 5.65 | 196 |
| Random | 13/40 = 32% | 7.92 | 146 |

Every agent shares the same label matching, so the gap is purely the
spatial information: half the generated tasks put the target below the
fold, and the text-only agent has no way to know, so it spends its whole
budget clicking a control that is not on screen. The grounded agent
spends one of its (on average) 1.93 actions scrolling instead.

Honest limits: the simulated pages are far simpler than real websites,
the grounded agent's scoring is hand-written rather than learned, and
100% here says nothing about MolmoWeb 2's real benchmark. What transfers
is the failure mode: in screenshot-driven agents, viewport awareness is
not a detail, it is half the task set.

## Run it

```bash
python3 molmoweb_agent.py
python3 -m unittest test_molmoweb_agent -v   # 15 tests
```

## Files

- `molmoweb_agent.py`: page model, simulated browser, three agents,
  seeded task generator and evaluation harness.
- `test_molmoweb_agent.py`: 15 tests covering click geometry, viewport
  and scroll mechanics, fill-before-click success, the grounded versus
  text-only contrast on below-fold tasks, and evaluation determinism.
