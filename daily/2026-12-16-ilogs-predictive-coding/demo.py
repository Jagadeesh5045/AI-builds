"""Demo: predictive (ilogs-style) lossless compression, measured.

Builds a synthetic agent log, a block-shuffled copy of it (same byte
histogram, no local predictability) and a slice of plain English,
then for each one reports the raw size, the zlib size, the
arithmetic-coded size from predictive_codec, the model's estimated
bits per byte, and checks the round trip is bit-exact.

Run:  python3 demo.py
"""

from __future__ import annotations

import zlib

from predictive_codec import (
    compress,
    decompress,
    estimated_bits_per_byte,
    make_agent_log,
    make_high_entropy,
)

PROSE = (
    b"The quick brown fox jumps over the lazy dog. " * 40
    + b"Compression works when the next symbol is predictable. " * 40
)


def report(name: str, data: bytes) -> None:
    blob = compress(data)
    ok = decompress(blob) == data
    z = zlib.compress(data, level=9)
    print(
        "%-22s raw %6d  zlib %6d (%.2fx)  arithmetic %6d (%.2fx)  "
        "model %.2f bits/byte  round-trip %s"
        % (
            name,
            len(data),
            len(z),
            len(data) / max(1, len(z)),
            len(blob),
            len(data) / max(1, len(blob)),
            estimated_bits_per_byte(data),
            "BIT-EXACT" if ok else "FAILED",
        )
    )
    assert ok, "lossless round trip failed for " + name


def main() -> None:
    log = make_agent_log()
    report("agent log", log)
    report("agent log, shuffled", make_high_entropy(log))
    report("plain prose", PROSE)
    print()
    print("Reading the table:")
    print("- The arithmetic coder tracks its own model's cross-entropy:")
    print("  coded bits/byte is always close to the estimated bits/byte.")
    print("- Shuffling keeps every byte count identical but destroys")
    print("  predictability, and the coded size collapses toward (or past)")
    print("  the raw size. Prediction, not coding, does the work.")
    print("- zlib is a strong classical baseline and beats this tiny")
    print("  order-1 model on the log; ilogs closes that gap with a real")
    print("  language model as the predictor (vendor-reported 12.7x on")
    print("  its agent-log mix), at GPU cost zlib never pays.")


if __name__ == "__main__":
    main()
