"""
Model sunset guard: what happens to your code when a provider retires,
reroutes or reprices a model name you hard-coded?

Trending, 1 Dec 2026 (reported, see README): several model transitions land
on the same day. Requests to Gemini 2.5 Pro / Flash are reported to be
automatically rerouted to newer Gemini models and billed at the destination
rates; Claude Sonnet 4.5 API calls are reported to now return an error;
three OpenAI image models are reported shut down with named successors;
GPT-5 / o3 callers are reported to face a 11 Dec deadline.

The engineering lesson is not any single name. It is that a model string in
code is a dependency with a lifecycle, and most codebases have no guard for
it. This module is that guard, in stdlib-only Python:

  * a Registry of lifecycle entries (active, rerouted, retired, deadline),
  * resolve(model, on_date) -> an explicit Action, never a silent surprise,
  * scan_source(text) -> finds model names pinned in source code,
  * audit(files, on_date) -> a migration report grouped by action,
  * reroute_cost(...) -> the bill changes when billing follows the
    destination model, not the name you asked for.

Dates and successor names below are the reported ones from the README
sources and are labelled as reported data, not official provider docs.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

# ---------------------------------------------------------------- registry

ALLOW = "ALLOW"
REROUTE = "REROUTE"          # request still works, but lands elsewhere
WARN_DEADLINE = "WARN"       # still works today, hard deadline ahead
BLOCK_RETIRED = "BLOCK"      # request now fails; a successor may exist
UNKNOWN = "UNKNOWN"          # not in the registry: treat as unverified


@dataclass(frozen=True)
class Lifecycle:
    model: str
    status: str                # active | rerouted | retired | deadline
    effective: date            # when the status takes effect
    successor: str | None = None
    note: str = ""


# Reported transitions, effective around 30 Nov - 1 Dec 2026 (see README).
REGISTRY: dict[str, Lifecycle] = {
    "gemini-2.5-pro": Lifecycle(
        "gemini-2.5-pro", "rerouted", date(2026, 12, 1),
        successor="gemini-3.8-flash",
        note="Requests rerouted; billed at destination rates (reported)."),
    "gemini-2.5-flash": Lifecycle(
        "gemini-2.5-flash", "rerouted", date(2026, 12, 1),
        successor="gemini-3.5-flash-lite",
        note="Requests rerouted; billed at destination rates (reported)."),
    "claude-sonnet-4.5": Lifecycle(
        "claude-sonnet-4.5", "retired", date(2026, 11, 30),
        successor=None,
        note="API calls reported to return an error after retirement."),
    "gpt-image-1-mini": Lifecycle(
        "gpt-image-1-mini", "retired", date(2026, 12, 1),
        successor="gpt-image-2.6-sunburst",
        note="Image model shut down; named successor reported."),
    "gpt-image-1.5": Lifecycle(
        "gpt-image-1.5", "retired", date(2026, 12, 1),
        successor="gpt-image-2.6-flare",
        note="Image model shut down; named successor reported."),
    "chatgpt-image-latest": Lifecycle(
        "chatgpt-image-latest", "retired", date(2026, 12, 1),
        successor="gpt-image-2.6-sunburst",
        note="Floating alias shut down; pin a versioned successor."),
    "gpt-5": Lifecycle(
        "gpt-5", "deadline", date(2026, 12, 11),
        successor="gpt-6.1-sol",
        note="Reported deadline 11 Dec; migrate before it, do not wait."),
    "o3": Lifecycle(
        "o3", "deadline", date(2026, 12, 11),
        successor="gpt-6.1-sol",
        note="Reported deadline 11 Dec; migrate before it, do not wait."),
    "gemini-3.8-flash": Lifecycle(
        "gemini-3.8-flash", "active", date(2026, 12, 1)),
    "gemini-3.5-flash-lite": Lifecycle(
        "gemini-3.5-flash-lite", "active", date(2026, 12, 1)),
    "gpt-6.1-sol": Lifecycle(
        "gpt-6.1-sol", "active", date(2026, 12, 1)),
}


@dataclass(frozen=True)
class Resolution:
    model: str
    action: str
    effective_model: str | None   # the model that would actually serve
    entry: Lifecycle | None
    reason: str


def resolve(model: str, on: date, registry: dict[str, Lifecycle] = REGISTRY) -> Resolution:
    """Resolve one pinned model name on a given date. Never silent."""
    entry = registry.get(model)
    if entry is None:
        return Resolution(model, UNKNOWN, None, None,
                          "Not in the registry: unverified, check the provider.")
    if entry.status == "active":
        return Resolution(model, ALLOW, model, entry, "Active.")
    if on < entry.effective:
        # Transition announced but not yet in force: warn with the date.
        return Resolution(model, WARN_DEADLINE, model, entry,
                          f"{entry.status} takes effect {entry.effective.isoformat()}: "
                          f"{entry.note}")
    if entry.status == "rerouted":
        return Resolution(model, REROUTE, entry.successor, entry,
                          f"Rerouted to {entry.successor} since "
                          f"{entry.effective.isoformat()}. {entry.note}")
    if entry.status == "retired":
        nxt = f" Successor: {entry.successor}." if entry.successor else " No successor named."
        return Resolution(model, BLOCK_RETIRED, None, entry,
                          f"Retired {entry.effective.isoformat()}.{nxt} {entry.note}")
    if entry.status == "deadline":
        return Resolution(model, BLOCK_RETIRED, None, entry,
                          f"Deadline {entry.effective.isoformat()} passed. "
                          f"Successor: {entry.successor}. {entry.note}")
    raise ValueError(f"unknown lifecycle status {entry.status!r}")


# ---------------------------------------------------------------- scanning

# Model names are pinned as quoted strings; scan for registry names and for
# anything that *looks* like a model id near a `model=` assignment.
_MODEL_ASSIGN = re.compile(r"""model\s*=\s*["']([^"']+)["']""")


def scan_source(text: str, registry: dict[str, Lifecycle] = REGISTRY) -> list[str]:
    """Return model names found in source text, in first-seen order."""
    found: list[str] = []

    def add(name: str) -> None:
        if name not in found:
            found.append(name)

    for name in registry:
        if re.search(rf"""["']{re.escape(name)}["']""", text):
            add(name)
    for match in _MODEL_ASSIGN.finditer(text):
        add(match.group(1))
    return found


@dataclass
class Audit:
    on: date
    by_action: dict[str, list[Resolution]] = field(default_factory=dict)

    @property
    def blocking(self) -> int:
        return len(self.by_action.get(BLOCK_RETIRED, []))

    @property
    def needs_work(self) -> int:
        return sum(len(v) for k, v in self.by_action.items() if k != ALLOW)


def audit(files: dict[str, str], on: date,
          registry: dict[str, Lifecycle] = REGISTRY) -> Audit:
    """Audit {filename: source} and group every pinned model by action."""
    seen: dict[str, Resolution] = {}
    for _fname, text in files.items():
        for name in scan_source(text, registry):
            if name not in seen:
                seen[name] = resolve(name, on, registry)
    out = Audit(on=on)
    for res in seen.values():
        out.by_action.setdefault(res.action, []).append(res)
    return out


# ------------------------------------------------------------------- costs

def reroute_cost(input_tokens: int, output_tokens: int,
                 price_in_per_m: float, price_out_per_m: float) -> float:
    """Cost in dollars when billing follows the *destination* model."""
    return (input_tokens / 1_000_000) * price_in_per_m + \
           (output_tokens / 1_000_000) * price_out_per_m


def demo() -> None:
    today = date(2026, 12, 1)
    files = {
        "chat.py": 'client.chat(model="gemini-2.5-pro", prompt=question)\n',
        "summarise.py": 'MODEL = "claude-sonnet-4.5"\n',
        "images.py": 'gen(model="gpt-image-1-mini")\n',
        "legacy.py": 'resp = call(model="gpt-5")\n',
        "current.py": 'resp = call(model="gemini-3.8-flash")\n',
        "mystery.py": 'resp = call(model="some-internal-alias")\n',
    }
    report = audit(files, today)
    print(f"Audit on {today.isoformat()}: {report.needs_work} need work, "
          f"{report.blocking} blocking")
    for action in (BLOCK_RETIRED, REROUTE, WARN_DEADLINE, UNKNOWN, ALLOW):
        for res in report.by_action.get(action, []):
            eff = f" -> {res.effective_model}" if res.effective_model else ""
            print(f"  [{action:7}] {res.model}{eff}: {res.reason}")
    # Billing follows the destination: reported Gemini 4 Carbon/Argon price
    # doubling to $4 in / $20 out per 1M tokens is the same lesson in reverse.
    before = reroute_cost(1_000_000, 200_000, 2.00, 10.00)
    after = reroute_cost(1_000_000, 200_000, 4.00, 20.00)
    print(f"1M in + 200k out: ${before:.2f} at old reported rates, "
          f"${after:.2f} at doubled reported rates")


if __name__ == "__main__":
    demo()
