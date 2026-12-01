# Model Sunset Guard: a lifecycle check for pinned model names

**Trending, 1 December 2026:** several model transitions reportedly land on
the same day. Per the day's reporting (aibriefing.dev's 1 Dec briefing and a
1 Dec AI breaking-news summary on note.com; treat names, dates and prices
below as *reported*, not as official provider documentation):

- Requests to Gemini 2.5 Pro are rerouted to Gemini 3.8 Flash, and Gemini
  2.5 Flash to Gemini 3.5 Flash-Lite, billed at the destination rates.
- Claude Sonnet 4.5 was retired from the Claude API around 30 Nov: calls now
  return an error.
- Three OpenAI image models (gpt-image-1-mini, gpt-image-1.5,
  chatgpt-image-latest) shut down, with gpt-image-2.6 successors named.
- GPT-5 and o3 callers face a reported 11 December deadline.
- Gemini 4 Carbon / Argon API pricing reportedly doubles to $4 input /
  $20 output per 1M tokens.

## The point

A model string in code is a dependency with a lifecycle, and it fails in
four different ways: silently serving a *different* model (reroute),
silently costing more (destination billing, repricing), failing outright
(retirement), or failing soon (deadline). Most codebases guard none of
these. This demo is the guard.

## What the code shows

`sunset_guard.py` (stdlib only):

- A `Registry` of lifecycle entries: status, effective date, successor.
- `resolve(model, on_date)` returns an explicit action, never silence:
  `ALLOW`, `REROUTE` (with the effective model), `WARN` before a deadline
  or announced transition, `BLOCK` after retirement or a passed deadline,
  and `UNKNOWN` for names the registry cannot vouch for.
- `scan_source` finds model names pinned as quoted strings or `model=`
  assignments, and deliberately ignores unquoted mentions in comments.
- `audit(files, on_date)` groups every pinned name by action.
- `reroute_cost` prices traffic at destination rates.

Demo run (verified locally, 1 Dec 2026) over six small files pinning
`gemini-2.5-pro`, `claude-sonnet-4.5`, `gpt-image-1-mini`, `gpt-5`,
`gemini-3.8-flash` and one internal alias:

- **5 need work, 2 blocking** (the two retirements).
- The reroute and the deadline warning are caught *before* they surprise
  anyone in production; the unknown alias is flagged, not waved through.
- Cost check: 1M input + 200k output tokens cost $4.00 at the old reported
  $2/$10 rates and exactly **$8.00** at the doubled $4/$20 rates. A reroute
  or reprice you do not model is a bill you did not budget.

## Honest limits

- The registry here is hand-filled from one day's reporting; a production
  version would ingest each provider's official deprecation feed and fail
  CI on `BLOCK`, warn on `WARN` and `REROUTE`.
- Reroute behaviour (quality, latency, context limits of the destination)
  is not modelled: the guard tells you *that* you moved, not whether the
  destination is good enough. Pair it with an eval run on the successor.
- Unknown does not mean unsafe, and active does not mean permanent: the
  registry is only as fresh as its last update, which is itself the lesson.

## Run it

```bash
python3 sunset_guard.py          # demo audit + cost check
python3 test_sunset_guard.py     # 12/12 tests passing
```
