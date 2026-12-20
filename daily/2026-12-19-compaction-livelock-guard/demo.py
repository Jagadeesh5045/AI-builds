"""Demo: one configuration, four harness behaviours.

Run: python3 demo.py
"""

from compaction_livelock import (
    PI_FILES,
    PI_NEEDED,
    Governor,
    HarnessSizes,
    classify,
    min_trigger,
    pi_like_sizes,
    run_harness,
)


def show(label: str, result) -> None:
    print(
        f"{label:<34} outcome={result.outcome:<16} "
        f"reads={result.reads:<4} compactions={result.compactions:<4} "
        f"tokens forwarded={result.tokens_forwarded:,}"
    )


def main() -> None:
    sizes = pi_like_sizes()
    working_set = sum(PI_FILES[name] for name in PI_NEEDED)
    print("Configuration (scaled-down pi analogue from arXiv:2612.29384)")
    print(
        f"  floor={sizes.floor:,} summary={sizes.summary:,} "
        f"tail={sizes.tail:,} trigger={sizes.trigger:,} "
        f"working set={working_set:,} (three 3,000-token files)"
    )
    print(f"  onset lemma classification: {classify(sizes, working_set)}")
    print(f"  minimum trigger that can assemble it: "
          f"{min_trigger(sizes, working_set):,}")
    print()

    unguarded = run_harness(sizes, PI_FILES, PI_NEEDED, max_steps=60)
    show("unguarded (60-step cap)", unguarded)
    print(f"  eviction cycle: {' -> '.join(unguarded.evictions[:6])} ...")

    governed = run_harness(sizes, PI_FILES, PI_NEEDED,
                           governor=Governor(max_stale_epochs=3),
                           max_steps=60)
    show("with progress governor", governed)
    saved = 1 - governed.tokens_forwarded / unguarded.tokens_forwarded
    print(f"  governor forwarded {saved:.1%} fewer tokens than the "
          f"capped unguarded run, and stopped with a diagnosis "
          f"instead of burning until a timer")

    pinned = run_harness(sizes, PI_FILES, PI_NEEDED,
                         pin_working_set=True)
    show("working set pinned", pinned)

    raised = HarnessSizes(floor=sizes.floor, summary=sizes.summary,
                          tail=sizes.tail,
                          trigger=min_trigger(sizes, working_set))
    show("trigger raised to the minimum",
         run_harness(raised, PI_FILES, PI_NEEDED))

    print()
    print("Controls (same script, friendlier sizes)")
    roomy = HarnessSizes(floor=2000, summary=1500, tail=6000,
                         trigger=10000)
    small = {"a.py": 1500, "b.py": 1500, "c.py": 1500}
    print(f"  small files classify as: "
          f"{classify(roomy, sum(small.values()))}")
    show("  small files, roomy trigger",
         run_harness(roomy, small, PI_NEEDED))

    reload_sizes = HarnessSizes(floor=2000, summary=1500, tail=6000,
                                trigger=13000)
    files = dict(PI_FILES, **{"history.log": 5000})
    print(f"  big files + old history classify as: "
          f"{classify(reload_sizes, working_set)}")
    show("  compaction evicts, one reload, done",
         run_harness(reload_sizes, files, PI_NEEDED,
                     initial_visible=["history.log"]))


if __name__ == "__main__":
    main()
