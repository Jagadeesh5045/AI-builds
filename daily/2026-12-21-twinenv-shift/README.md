# TwinEnv shift: inspect before you act

A small paired-environment miniature prompted by TwinEnv-Bench, covered in
the 21 Dec 2026 AI briefs
([AI Kanary daily brief](https://aikanary.com/en/stories/daily-brief-2026-12-21),
[Beta Briefing](https://betabriefing.ai/channels/the-bandwidth-bound/briefings/2026-12-21/)).
The reported study ran 93 coding tasks twice: once in a standard Linux
container, and once in a copy where exactly one machine setting differed.
Nine frontier models averaged 99.0% pass@1 on the standard machines and
48.3% after the single change. A two-sentence reminder to inspect the
machine first lifted scores on hidden changes from 46.0% to 71.3%, at a
cost in tokens. Those are the paper's reported figures, not measurements
from this code.

## What this miniature does

It rebuilds the mechanism in miniature so the trade-off can be inspected,
not the benchmark itself. Each of 93 synthetic tasks depends on a few of
14 machine settings (Python version, database port, timezone, line
endings, sort collation, float precision, and similar). Eight settings are
listed in a machine manifest; six are hidden, the kind nothing advertises.
Every task is run on the baseline machine and on a twin where exactly one
setting the task depends on has changed.

Four agent policies are compared:

- **assume**: never look at the machine, code against remembered defaults.
- **shallow**: probe only the dependency settings that appear in the
  manifest.
- **deep_selective**: probe every setting the task depends on, then run a
  verification check on the output.
- **deep_full**: probe all 14 settings, then verify.

A wrong assumption fails loudly (a crash with a clear message, so one
retry with the real value succeeds) or silently (the code runs and the
output is wrong, so nobody retries). Probing costs steps up front, a retry
costs more, and a silent failure wastes the whole attempt.

## Results from running it

```
policy          condition   pass@1  mean steps  steps/pass  retries
-------------------------------------------------------------------
assume          baseline    100.0%       10.00       10.00        0
assume          shifted      32.3%       11.94       37.00       30
shallow         baseline    100.0%       10.49       10.49        0
shallow         shifted      74.2%       11.26       15.18       12
deep_selective  baseline    100.0%       12.84       12.84        0
deep_selective  shifted     100.0%       12.84       12.84        0
deep_full       baseline    100.0%       17.60       17.60        0
deep_full       shifted     100.0%       17.60       17.60        0
```

Paired rescue on the shifted twins, same task and same shift, only the
policy changes: shallow probing rescues 39 of the 63 tasks the assuming
policy fails, selective deep probing rescues all 63, and neither policy
regresses a single task. Split by shift kind, shallow probing takes
visible shifts from 31.6% to 100.0% (n=57) and does nothing at all for
hidden shifts (33.3% either way, n=36), which is exactly where the
manifest runs out.

Three things stand out:

1. The collapse is silent-failure shaped. The assuming policy recovers
   from every loud failure; its 32.3% on shifted twins is just the share
   of tasks whose wrong assumption happened to crash instead of quietly
   producing wrong output.
2. Inspection is cheap insurance. On a machine that matches memory,
   selective deep probing costs 2.84 extra steps per task. On shifted
   machines the assuming policy is the expensive one: 37.00 steps per
   passed task against 12.84, because silent failures burn the whole
   attempt.
3. Probe what the task touches, not the whole machine. Selective and
   full probing reach the same pass rate, but selective probing spends
   12.84 mean steps against 17.60. The dependency list is the probe list.

## Honest caveats

This is a mechanism demonstration with synthetic tasks, not evidence about
real agents. The shifted setting is always drawn from the task's own
dependencies, so every shift matters by construction. Loud versus silent
failure is a seeded coin (45% loud), and step costs are invented units
chosen to make the trade-off legible. Deep probing reaches 100% by
construction, because it observes every dependency and verifies; the
useful comparison is what that certainty costs against the alternatives,
and where a manifest-only probe stops helping.

## Run it

```
python3 twinenv_shift.py        # the comparison table above
python3 test_twinenv_shift.py   # 11 tests, no pytest needed
```

Standard library only.
