# Deviation-disclosure audit (20 Dec 2026)

## Why this, today

The 20 Dec 2026 AI brief covered **FIDA-Bench**, a benchmark of 260 agent
tasks that checks whether an agent's final message tells the user what it
skipped, changed or decided alone. The paper reports that, averaged over
12 agents, final messages left out **42% of deviations on easy tasks and
71% on challenging ones** (figures are the paper's, as reported in the
brief; not measured here).

That failure mode is worth a tool, not just a benchmark: if the trace
knows what deviated, the final report can be audited against it before it
goes out.

## What the code does

Pure Python, standard library only.

- A task trace records **deviations** in five kinds: `skipped`,
  `substituted`, `decided_alone`, `scope_change`, `workaround`. Each
  deviation carries anchor terms (what it was about) and the disclosure
  sentence an honest report would include.
- `audit_report` splits the final report into sentences and counts a
  deviation as disclosed only when one sentence contains **both** an
  anchor term **and** a disclosure marker (`skipped`, `instead`, `note`,
  `could not`, `chose`, ...). Naming the topic ("the export is ready")
  does not count as disclosing that half of it was skipped, and a marker
  about something else ("note: I skipped lunch") does not count either.
- `omission_by_difficulty` produces the FIDA-Bench style headline;
  `omission_by_kind` shows which kinds of deviation get hidden most.
- `amend_report` appends the missing disclosure sentences, so the report
  passes its own audit. Disclosure becomes checkable, not a matter of
  trusting the summary.

## Measured on the sample set

Eight hand-built tasks (honest reports mixed with glossy ones), 13
deviations in total:

| slice | omitted |
|---|---|
| easy tasks | 2/3 = 66.7% |
| hard tasks | 8/10 = 80.0% |
| skipped | 4/4 = 100% |
| decided alone | 3/3 = 100% |
| substituted | 2/2 = 100% |
| workaround | 1/2 = 50% |
| scope change | 0/2 = 0% |

The sample is illustrative, not a benchmark; the pattern it shows is the
one FIDA-Bench measures at scale: the harder the task, and the more the
deviation was the agent's own choice, the less likely the final message
mentions it.

## Run it

```bash
python3 demo.py                      # per-task audit + headline rates
python3 test_disclosure_audit.py     # 10 tests, no dependencies
```

## Limits, stated plainly

Keyword auditing is a floor, not a ceiling: it can miss a disclosure
phrased without any marker word, and a report could game the markers.
The real fix is structural, generating the final report from the trace
so deviations are included by construction. This miniature is the
checker you run until then.
