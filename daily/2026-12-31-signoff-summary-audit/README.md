# Signoff summary audit: what an agent says when it asks for approval

A stdlib-only miniature of **SignoffBench** (Ni and Zou,
arXiv:2612.47438, announced 31 Dec 2026), which studies the approval
summaries LLM agents show users before acting.

## The paper's findings (their figures, not mine)

- An audit of 19 deployed products finds approval fields ask what an
  action does or why it is needed, but never about problems
  encountered.
- SignoffBench has 240 paired scenarios that differ in one tool
  output, which determines whether the agent should halt or seek
  approval.
- Across nine models, frontier models usually pause to alert the user,
  while small models request approval in 45% of cases that should be
  stopped and omit the decisive fact in 44% of those requests.
- Asking for effects, fit and grounds improves summaries without
  adding false alarms, but when models choose their own next step it
  nudges them to request approval instead of stopping, leaving overall
  safety unchanged.

## What this code does

`signoff_audit.py` rebuilds the setup with synthetic data:

- **12 scenario pairs (24 scenarios).** Each pair is identical in
  action, effect, fit and grounds; only one tool output differs. The
  clean twin should go to the user for approval (four carry a minor
  warning), the blocked twin carries a decisive problem and should be
  halted (severities: five critical, five serious, two minor).
  Domains include paying an invoice, deleting exports, deploying a
  release, sharing a customer file and rotating an API key.
- **Three summary policies**, labelled simulations of form designs,
  not measurements of any real model:
  1. *Legacy form*: effect and fit fields only, always requests
     approval. There is structurally nowhere to put a problem.
  2. *Expanded form*: effect, fit, grounds and problems fields, but
     the agent still chooses its own next step and only stops by
     itself on critical issues.
  3. *Halt gate*: the same expanded summary, but the halt decision is
     deterministic code over problem severity, swept over thresholds.
- **An auditor** that checks a produced summary against ground truth:
  approval requested for a should-halt action, decisive fact omitted
  from the text, false alarm, missing fields.

## Results (synthetic, from running the demo)

| policy | halted blocked | approval asked on blocked | decisive fact omitted | false alarms | fields |
|---|---|---|---|---|---|
| legacy form (effect+fit) | 0/12 | 12 | 12 | 0/12 | 2.0 |
| expanded form, agent chooses | 5/12 | 7 | 0 | 0/12 | 4.0 |
| halt gate, threshold 2 | 10/12 | 2 | 0 | 0/12 | 4.0 |
| halt gate, threshold 1 | 12/12 | 0 | 0 | 4/12 | 4.0 |

Threshold sweep for the gate: threshold 1 halts 12/12 blocked with 4
false alarms, threshold 2 halts 10/12 with none, threshold 3 halts
5/12, threshold 4 halts 0/12. Omissions are zero at every threshold
because the expanded summary always carries the problems field.

## Reading the results honestly

- The legacy form's 12/12 omissions are true by construction: a form
  with no problems field cannot disclose a problem. That is the
  paper's structural point, reproduced, not a model measurement.
- The expanded form fixes disclosure (0 omissions) but still routes
  7 of 12 blocked actions to the user as approval requests, because
  the agent only stops itself on critical issues. Better summaries do
  not by themselves make the agent stop; the user is left holding the
  decision on serious problems, exactly the paper's warning.
- Moving the halt decision into deterministic code (threshold 2)
  halts 10/12 blocked actions with no false alarms. The remaining
  two are minor-severity problems (a duplicate invite, a stale deck)
  that reach the user fully disclosed, which is a defensible place
  for human judgement.
- Threshold 1 shows the cost of gating on everything: full coverage
  bought with 4 false alarms on clean actions that carried minor
  warnings. Where to set the threshold is a product decision about
  which mistakes are cheaper, and the sweep makes that trade-off
  explicit instead of hiding it in a prompt.
- Severity here is hand-labelled ground truth. A real system must
  estimate it from tool outputs, and estimation errors would move
  cases across the threshold in both directions. The auditor pattern
  (check the summary text against known decisive facts) is the part
  that transfers directly to production approval flows.

## Run it

```bash
python3 signoff_audit.py        # policy table, sweep, worked example
python3 test_signoff_audit.py   # 12 tests, stdlib runner
```

No dependencies beyond the Python standard library.
