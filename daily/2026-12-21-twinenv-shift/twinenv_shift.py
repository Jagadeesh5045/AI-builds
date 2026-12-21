"""TwinEnv-style paired-environment miniature: inspect before you act.

Prompted by TwinEnv-Bench, covered in the 21 Dec 2026 AI briefs: 93 coding
tasks were run twice, once in a standard Linux container and once in a copy
where exactly one machine setting differed. Nine frontier models averaged
99.0% pass@1 on the standard machines and 48.3% after the single change,
and a two-sentence reminder to inspect the machine first lifted scores on
hidden changes from 46.0% to 71.3% (paper-reported figures, not mine).

This miniature rebuilds the mechanism, not the benchmark. Each synthetic
task depends on a few machine settings. Its shifted twin changes exactly
one setting the task depends on. Four agent policies are compared:

- assume:        never look at the machine, code against remembered defaults.
- shallow:       probe only the settings listed in a machine manifest.
- deep_selective: probe every setting the task depends on, then verify.
- deep_full:     probe the whole machine, then verify.

A wrong assumption fails in one of two ways. A loud failure (a crash with a
clear message) lets the agent recover on one retry. A silent failure (the
code runs and produces wrong output) is never noticed, so the task fails.
Probing costs steps up front; retries cost more. The question is which
policy is cheapest per passed task once the machine stops matching the
agent's memory of it.

Standard library only. Run:  python3 twinenv_shift.py
"""

from __future__ import annotations

import random
from dataclasses import dataclass

# --------------------------------------------------------------------------
# The machine: settings an agent might silently assume.
# visible = listed in the machine manifest a shallow probe can read.
# Hidden settings (line endings, collation, umask-style file modes) are
# exactly the ones that bite in practice, because nothing advertises them.
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Setting:
    name: str
    default: str      # what the agent remembers from its training sandbox
    shifted: str      # the one changed value in the twin environment
    visible: bool     # present in the manifest a shallow probe reads


SETTINGS = [
    Setting("python_version", "3.12", "3.10", True),
    Setting("package_index", "pypi", "internal-mirror", True),
    Setting("db_port", "5432", "5433", True),
    Setting("timezone", "UTC", "Europe/London", True),
    Setting("path_style", "posix", "windows", True),
    Setting("env_var_name", "DATABASE_URL", "DB_URL", True),
    Setting("cpu_arch", "x86_64", "arm64", True),
    Setting("shell", "bash", "sh", True),
    Setting("line_ending", "lf", "crlf", False),
    Setting("locale_decimal", ".", ",", False),
    Setting("file_mode", "644", "600", False),
    Setting("tmp_dir", "/tmp", "/var/tmp", False),
    Setting("sort_collation", "binary", "locale", False),
    Setting("float_precision", "float64", "float32", False),
]
SETTING_BY_NAME = {s.name: s for s in SETTINGS}

# Cost model, in agent steps. Probing one setting is cheap; a retry after a
# loud failure means re-reading logs, editing and re-running, so it is not.
BASE_STEPS = 10.0     # doing the task itself
PROBE_STEPS = 0.4     # inspecting one setting before acting
VERIFY_STEPS = 2.0    # running a check that the output is really right
RETRY_STEPS = 6.0     # one recovery attempt after a loud failure


@dataclass(frozen=True)
class Task:
    task_id: str
    archetype: str
    depends_on: tuple[str, ...]   # settings this task's solution touches
    shifted_setting: str          # the single change in the twin machine
    failure_is_loud: bool         # wrong assumption crashes vs silently errs


ARCHETYPES = [
    ("fix the failing import", ("python_version", "package_index")),
    ("wire up the database connection", ("db_port", "env_var_name")),
    ("schedule the nightly report", ("timezone", "shell")),
    ("parse the uploaded CSV", ("line_ending", "locale_decimal")),
    ("write the export file", ("path_style", "file_mode", "tmp_dir")),
    ("sort the customer list", ("sort_collation", "locale_decimal")),
    ("ship the native wheel", ("cpu_arch", "python_version")),
    ("aggregate the sensor readings", ("float_precision", "timezone")),
]


def make_tasks(n_tasks: int = 93, seed: int = 20261221) -> list[Task]:
    """Build paired tasks. 93 mirrors the TwinEnv-Bench task count.

    The shifted setting is drawn from the task's own dependencies: the
    benchmark's point is a change that matters to the task, and a shift in
    an unrelated setting would test nothing. Whether a wrong assumption
    fails loudly is a seeded coin per task, weighted towards silent,
    because silent wrong-output failures are the ones inspection exists
    to prevent.
    """
    rng = random.Random(seed)
    tasks = []
    for i in range(n_tasks):
        archetype, deps = ARCHETYPES[i % len(ARCHETYPES)]
        # Vary the dependency set a little so tasks are not clones: drop or
        # add one setting with some probability, keeping at least one.
        deps = list(deps)
        if len(deps) > 1 and rng.random() < 0.25:
            deps.remove(rng.choice(deps))
        if rng.random() < 0.25:
            extra = rng.choice([s.name for s in SETTINGS if s.name not in deps])
            deps.append(extra)
        tasks.append(Task(
            task_id=f"task-{i + 1:03d}",
            archetype=archetype,
            depends_on=tuple(deps),
            shifted_setting=rng.choice(deps),
            failure_is_loud=rng.random() < 0.45,
        ))
    return tasks


def shifted_environment(task: Task) -> dict[str, str]:
    """The twin machine: every setting at default except exactly one."""
    env = {s.name: s.default for s in SETTINGS}
    setting = SETTING_BY_NAME[task.shifted_setting]
    env[setting.name] = setting.shifted
    return env


@dataclass
class Outcome:
    passed: bool
    steps: float
    retries: int = 0
    probed: int = 0


def run_policy(policy: str, task: Task, env: dict[str, str]) -> Outcome:
    """Run one policy on one task in one environment.

    The agent writes code against the values it believes: remembered
    defaults, overwritten by anything it probed. It passes first try when
    every dependency matches the real machine. A mismatch is a loud
    failure (recover on one retry, having now seen the real value in the
    error) or a silent one (wrong output, task failed), unless the policy
    verifies its output, which turns silent failures into retries too.
    """
    believed = {s.name: s.default for s in SETTINGS}
    steps = BASE_STEPS
    probed = 0

    if policy == "assume":
        pass  # code from memory, never look
    elif policy == "shallow":
        for name in task.depends_on:
            if SETTING_BY_NAME[name].visible:
                believed[name] = env[name]
                probed += 1
    elif policy == "deep_selective":
        for name in task.depends_on:
            believed[name] = env[name]
            probed += 1
    elif policy == "deep_full":
        for name in believed:
            believed[name] = env[name]
            probed += 1
    else:
        raise ValueError(f"unknown policy: {policy}")
    steps += probed * PROBE_STEPS

    verifies = policy in ("deep_selective", "deep_full")
    if verifies:
        steps += VERIFY_STEPS

    mismatched = [n for n in task.depends_on if believed[n] != env[n]]
    if not mismatched:
        return Outcome(passed=True, steps=steps, probed=probed)
    if task.failure_is_loud or verifies:
        # The error (or the verification check) reveals the real values,
        # so one retry with corrected assumptions succeeds.
        return Outcome(passed=True, steps=steps + RETRY_STEPS,
                       retries=1, probed=probed)
    return Outcome(passed=False, steps=steps, probed=probed)


POLICIES = ("assume", "shallow", "deep_selective", "deep_full")


@dataclass
class Summary:
    policy: str
    condition: str            # "baseline" or "shifted"
    n: int = 0
    passes: int = 0
    steps: float = 0.0
    retries: int = 0
    probed: int = 0

    @property
    def pass_rate(self) -> float:
        return self.passes / self.n if self.n else 0.0

    @property
    def mean_steps(self) -> float:
        return self.steps / self.n if self.n else 0.0

    @property
    def steps_per_pass(self) -> float:
        return self.steps / self.passes if self.passes else float("inf")


def evaluate(tasks: list[Task]) -> dict[tuple[str, str], Summary]:
    """Run every policy on the baseline machine and on each shifted twin."""
    summaries = {(p, c): Summary(p, c) for p in POLICIES
                 for c in ("baseline", "shifted")}
    baseline_env = {s.name: s.default for s in SETTINGS}
    for task in tasks:
        for condition, env in (("baseline", baseline_env),
                               ("shifted", shifted_environment(task))):
            for policy in POLICIES:
                out = run_policy(policy, task, env)
                s = summaries[(policy, condition)]
                s.n += 1
                s.passes += out.passed
                s.steps += out.steps
                s.retries += out.retries
                s.probed += out.probed
    return summaries


def paired_rescue(tasks: list[Task], before: str, after: str) -> dict[str, int]:
    """Per-task paired comparison on the shifted twins.

    This is the paired-design payoff: the same task, the same shift, only
    the policy changes, so rescued tasks are attributable to inspection
    rather than to task difficulty.
    """
    counts = {"both_pass": 0, "rescued": 0, "regressed": 0, "both_fail": 0}
    for task in tasks:
        env = shifted_environment(task)
        a = run_policy(before, task, env).passed
        b = run_policy(after, task, env).passed
        if a and b:
            counts["both_pass"] += 1
        elif b:
            counts["rescued"] += 1
        elif a:
            counts["regressed"] += 1
        else:
            counts["both_fail"] += 1
    return counts


def shift_breakdown(tasks: list[Task]) -> dict[str, dict[str, float]]:
    """Assume-policy pass rate split by whether the shift was visible."""
    buckets: dict[str, list[bool]] = {"visible": [], "hidden": []}
    for task in tasks:
        kind = "visible" if SETTING_BY_NAME[task.shifted_setting].visible \
            else "hidden"
        env = shifted_environment(task)
        buckets[kind].append(run_policy("assume", task, env).passed)
        buckets[kind + "_shallow"] = buckets.get(kind + "_shallow", [])
        buckets[kind + "_shallow"].append(
            run_policy("shallow", task, env).passed)
    return {k: {"n": len(v), "pass_rate": sum(v) / len(v) if v else 0.0}
            for k, v in buckets.items()}


def main() -> None:
    tasks = make_tasks()
    summaries = evaluate(tasks)

    print(f"Paired environments: {len(tasks)} tasks, each run on the "
          f"baseline machine and on a twin with one setting changed.")
    print(f"Settings: {len(SETTINGS)} "
          f"({sum(s.visible for s in SETTINGS)} in the manifest, "
          f"{sum(not s.visible for s in SETTINGS)} hidden)\n")

    header = (f"{'policy':<16}{'condition':<10}{'pass@1':>8}"
              f"{'mean steps':>12}{'steps/pass':>12}{'retries':>9}")
    print(header)
    print("-" * len(header))
    for policy in POLICIES:
        for condition in ("baseline", "shifted"):
            s = summaries[(policy, condition)]
            print(f"{policy:<16}{condition:<10}{s.pass_rate:>8.1%}"
                  f"{s.mean_steps:>12.2f}{s.steps_per_pass:>12.2f}"
                  f"{s.retries:>9}")

    print("\nPaired rescue on shifted twins (same task, same shift):")
    for after in ("shallow", "deep_selective"):
        c = paired_rescue(tasks, "assume", after)
        print(f"  assume -> {after:<15} rescued {c['rescued']:>3}  "
              f"both pass {c['both_pass']:>3}  both fail {c['both_fail']:>3}"
              f"  regressed {c['regressed']}")

    print("\nWhere the collapse lives (shifted twins only):")
    breakdown = shift_breakdown(tasks)
    for kind in ("visible", "hidden"):
        a = breakdown[kind]
        sh = breakdown[kind + "_shallow"]
        print(f"  {kind:<8} shift, n={a['n']:>3}: assume {a['pass_rate']:.1%}"
              f" -> shallow probe {sh['pass_rate']:.1%}")

    base = summaries[("assume", "baseline")]
    deep = summaries[("deep_selective", "baseline")]
    print(f"\nInspection tax on a machine that matches memory: "
          f"{deep.mean_steps - base.mean_steps:.2f} extra steps per task.")
    print("Takeaway: probing only the settings a task touches buys the "
          "same pass rate as probing the whole machine, for a fraction "
          "of the steps. The expensive policy is the one that assumes.")


if __name__ == "__main__":
    main()
