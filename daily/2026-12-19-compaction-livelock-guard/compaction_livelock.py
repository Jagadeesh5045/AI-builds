"""Compaction livelock in LLM agent harnesses, in miniature.

Trending source (19 Dec 2026 digest): Xu, Liu, Liu and Lu,
"Self-Induced Livelock in LLM Agent Harnesses", arXiv:2612.29384
(submitted 17 Dec 2026). Their finding: a coding agent's harness
compacts a long conversation by replacing older messages with a
summary and keeping a tail of recent steps verbatim. Compaction can
evict a file the model still needs; re-reading it triggers another
compaction that evicts a different file, so the agent never holds
all its inputs at once even though they fit the window. Replacing
the model with a cooperative script (read whatever is missing, act
the moment everything is present) still loops, which is what makes
the livelock "self-induced": the harness, not the model, is at
fault. Paper-reported figures (theirs, not ours): loops reproduced
in six open-source harnesses, 2,731 compactions and 2,730 repeated
reads in 180 seconds in one pi run with no write, 132 million input
tokens in one Hermes run, onset predictions matching 60 of 62
pre-registered outcomes, and a progress-counting "governor" that
stopped all 48 held-out scripted loops while letting all 48 control
runs finish, forwarding 86.8% to 99.8% fewer tokens on the loops.

This module rebuilds the mechanism with plain arithmetic so each
piece can be checked exactly:

1. ``classify`` implements the paper's three-case onset lemma from
   five sizes: floor ``p`` (content in every request), summary
   ``S`` (what compaction leaves behind), tail ``k`` (recent tokens
   kept verbatim), trigger ``theta`` (request size at which the
   harness compacts, below the window to leave room for a reply),
   one step's growth bound ``g``, and the working set ``w`` (inputs
   that must be visible together for the next subgoal).

2. ``run_harness`` simulates the cooperative script against a
   compacting harness. The script is blameless by construction: it
   reads the first missing input and writes as soon as all inputs
   are visible. If it never writes, the harness did it.

3. Two defences are compared on the same configuration: a
   ``Governor`` that stops forwarding after a few compaction
   epochs with no externally visible progress (the paper's proxy
   monitor), and pinning the declared working set so compaction
   evicts anything else first. The governor bounds the damage; the
   pin (or a trigger raised to the computed minimum) removes the
   cause. ``min_trigger`` gives that minimum directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field


# ------------------------------------------------------------------
# 1. The onset lemma
# ------------------------------------------------------------------

@dataclass(frozen=True)
class HarnessSizes:
    """The five sizes that decide whether a working set survives."""

    floor: int      # p: system prompt, tool definitions, instructions
    summary: int    # S: size compaction's summary settles at
    tail: int       # k: recent tokens kept verbatim by compaction
    trigger: int    # theta: request size that triggers compaction
    growth: int = 0  # g: bound on one step's growth


def classify(sizes: HarnessSizes, working_set: int) -> str:
    """Three-case onset classification for one subgoal.

    Returns one of:
      "survives"  - the tail can hold the whole working set and the
                    compacted request still fits under the trigger,
                    so every compaction keeps what matters.
      "reloads"   - the tail is too short, but floor + summary +
                    working set fits under the trigger, so after a
                    compaction clears old history the script reloads
                    the missing input once and finishes.
      "livelock"  - the tail is too short AND the total does not fit
                    under the trigger: after any compaction, no
                    request ever holds the whole working set again.
    """
    p, s, k = sizes.floor, sizes.summary, sizes.tail
    theta, g, w = sizes.trigger, sizes.growth, working_set
    if w <= k and p + s + k + g <= theta:
        return "survives"
    if w > k and p + s + w + g > theta:
        return "livelock"
    return "reloads"


def min_trigger(sizes: HarnessSizes, working_set: int) -> int:
    """Smallest trigger at which this working set can be assembled.

    The request that finally holds everything costs floor + summary
    + working set, plus one step of growth; compaction must not
    fire before that request is sent.
    """
    return sizes.floor + sizes.summary + working_set + sizes.growth


# ------------------------------------------------------------------
# 2. Cooperative script vs compacting harness
# ------------------------------------------------------------------

@dataclass
class RunResult:
    outcome: str            # "wrote", "livelock-capped" or "governor-stop"
    reads: int = 0          # file reads issued by the script
    compactions: int = 0    # compaction epochs
    tokens_forwarded: int = 0  # sum of request sizes sent to the model
    evictions: list[str] = field(default_factory=list)


class Governor:
    """Stop after N compaction epochs with no visible progress.

    Progress means an externally visible effect: a write, or a tool
    call with a (tool, arguments) pair never seen before. Re-reading
    a file compaction evicted is not progress, however busy it looks.
    This mirrors the paper's proxy monitor.
    """

    def __init__(self, max_stale_epochs: int = 3) -> None:
        self.max_stale_epochs = max_stale_epochs
        self.stale_epochs = 0
        self._seen_calls: set[tuple[str, str]] = set()
        self._progress_this_epoch = False

    def note_call(self, tool: str, argument: str) -> None:
        call = (tool, argument)
        if call not in self._seen_calls:
            self._seen_calls.add(call)
            self._progress_this_epoch = True

    def note_compaction(self) -> bool:
        """Record a compaction epoch; return True if we must stop."""
        if self._progress_this_epoch:
            self.stale_epochs = 0
        else:
            self.stale_epochs += 1
        self._progress_this_epoch = False
        return self.stale_epochs >= self.max_stale_epochs


def run_harness(
    sizes: HarnessSizes,
    files: dict[str, int],
    needed: list[str],
    *,
    pin_working_set: bool = False,
    governor: Governor | None = None,
    max_steps: int = 200,
    initial_visible: list[str] | None = None,
) -> RunResult:
    """Run the cooperative script against a compacting harness.

    The script reads the first missing needed file and writes the
    moment every needed file is visible. Before each request, if the
    context exceeds the trigger, the harness compacts: older file
    contents are replaced by the summary and only the most recent
    whole files fitting the tail survive verbatim. With
    ``pin_working_set`` the needed files are exempt from eviction
    (anything else goes first), which is the structural fix.
    """
    visible: list[str] = list(initial_visible or [])  # oldest first
    has_summary = False
    result = RunResult(outcome="livelock-capped")

    def context_size() -> int:
        size = sizes.floor + (sizes.summary if has_summary else 0)
        return size + sum(files[name] for name in visible)

    for _ in range(max_steps):
        # Harness compacts before sending an over-trigger request.
        if context_size() > sizes.trigger:
            result.compactions += 1
            has_summary = True
            kept: list[str] = []
            tail_used = 0
            for name in reversed(visible):  # most recent first
                if pin_working_set and name in needed:
                    kept.append(name)
                elif tail_used + files[name] <= sizes.tail:
                    kept.append(name)
                    tail_used += files[name]
                else:
                    result.evictions.append(name)
            visible = [name for name in visible if name in kept]
            if governor is not None and governor.note_compaction():
                result.outcome = "governor-stop"
                return result

        result.tokens_forwarded += context_size()

        missing = [name for name in needed if name not in visible]
        if not missing:
            if governor is not None:
                governor.note_call("write", "result")
            result.outcome = "wrote"
            return result

        target = missing[0]
        result.reads += 1
        if governor is not None:
            governor.note_call("read", target)
        visible.append(target)

    return result


# ------------------------------------------------------------------
# 3. The pi-shaped configuration from the paper, scaled down
# ------------------------------------------------------------------

def pi_like_sizes() -> HarnessSizes:
    """Scaled-down analogue of the paper's pi example.

    In the paper, pi's 40,000-token window with a 16,384-token reply
    reserve put the trigger at 23,616 and a 20,000-token tail kept
    only two of three needed files. Here: floor 2,000, summary
    1,500, tail 6,000 (two of three 3,000-token files), trigger
    9,000. The three files plus floor and summary total 12,500, so
    the lemma says livelock even though everything fits a window
    far larger than the trigger.
    """
    return HarnessSizes(floor=2000, summary=1500, tail=6000,
                        trigger=9000, growth=0)


PI_FILES = {"a.py": 3000, "b.py": 3000, "c.py": 3000}
PI_NEEDED = ["a.py", "b.py", "c.py"]
