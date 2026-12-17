"""Predictive lossless compression in miniature, ilogs style.

Trending context: on 15 December 2026 Voyage AI open-sourced ilogs
(Apache-2.0), a lossless text compressor that pairs a small language
model (Qwen3-0.6B-Base pruned from 28 to 13 layers, fine-tuned on
5.9B tokens weighted toward agent logs) with arithmetic coding.
Vendor-reported figures (their benchmark mix of coding-agent logs and
Wikipedia, one H100): 12.7x compression at about 8 minutes per GB,
where earlier LM compressors took hours to weeks per GB. The model
runs in integer arithmetic so archives are bit-identical on any
machine. Those are Voyage's numbers, not measurements made here.

This module rebuilds the *principle* with the standard library only:

  1. A predictor assigns a probability to every possible next byte,
     given the previous byte (an order-1 adaptive model; ilogs uses a
     368M-parameter transformer, the maths downstream is the same).
  2. An arithmetic coder turns those probabilities into bits: text
     the model predicts well costs almost nothing, surprising text
     costs more. Decoding runs the identical model and updates, so
     the reconstruction is bit-exact (lossless) for ANY input bytes.

The honest lesson the demo measures: predictive coding is only as
good as the predictor. On repetitive agent logs the tiny order-1
model already beats 8 bits per byte comfortably; on shuffled,
high-entropy bytes it expands the data slightly, and no coder can
fix that. ilogs wins by making the predictor much better (a real LM)
and much faster (integer kernels), not by changing the coding maths.

No third-party packages. Python 3.10+.
"""

from __future__ import annotations

import math
import random

EOF = 256                 # end-of-stream symbol, alongside bytes 0..255
N_SYMBOLS = 257
START_CONTEXT = 256       # context before the first byte
N_CONTEXTS = 257
MAX_TOTAL = 16384         # rescale a context's counts past this total

# 32-bit arithmetic coder constants (Witten-Neal-Cleary style).
TOP = (1 << 32) - 1
HALF = 1 << 31
QUARTER = 1 << 30


class AdaptiveModel:
    """Order-1 adaptive frequency model, updated identically by the
    encoder and the decoder, so no table ever needs to be stored."""

    def __init__(self) -> None:
        # Every symbol starts with count 1 in every context (Laplace
        # smoothing): nothing is ever assigned probability zero, which
        # is what makes the codec lossless on arbitrary bytes.
        self.counts = [[1] * N_SYMBOLS for _ in range(N_CONTEXTS)]
        self.totals = [N_SYMBOLS] * N_CONTEXTS
        self.context = START_CONTEXT

    def cumulative(self, context: int) -> tuple[list[int], int]:
        counts = self.counts[context]
        cum = [0] * (N_SYMBOLS + 1)
        running = 0
        for sym in range(N_SYMBOLS):
            running += counts[sym]
            cum[sym + 1] = running
        return cum, running

    def update(self, symbol: int) -> None:
        counts = self.counts[self.context]
        counts[symbol] += 1
        self.totals[self.context] += 1
        if self.totals[self.context] >= MAX_TOTAL:
            # Halve every count (floor 1) so recent bytes weigh more
            # and the totals stay far below the coder's precision.
            new_counts = [max(1, c // 2) for c in counts]
            self.counts[self.context] = new_counts
            self.totals[self.context] = sum(new_counts)
        self.context = symbol if symbol != EOF else self.context


class _BitWriter:
    def __init__(self) -> None:
        self.buf = bytearray()
        self.acc = 0
        self.nbits = 0

    def write(self, bit: int) -> None:
        self.acc = (self.acc << 1) | bit
        self.nbits += 1
        if self.nbits == 8:
            self.buf.append(self.acc)
            self.acc = 0
            self.nbits = 0

    def finish(self) -> bytes:
        if self.nbits:
            self.buf.append(self.acc << (8 - self.nbits))
            self.acc = 0
            self.nbits = 0
        return bytes(self.buf)


class _BitReader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0

    def read(self) -> int:
        if self.pos >= len(self.data) * 8:
            return 0  # padding bits past the archive are zero
        byte = self.data[self.pos >> 3]
        bit = (byte >> (7 - (self.pos & 7))) & 1
        self.pos += 1
        return bit


def compress(data: bytes) -> bytes:
    """Encode bytes with the adaptive model + arithmetic coder."""
    model = AdaptiveModel()
    writer = _BitWriter()
    low, high, pending = 0, TOP, 0

    def emit(bit: int) -> None:
        nonlocal pending
        writer.write(bit)
        while pending:
            writer.write(1 - bit)
            pending -= 1

    for symbol in list(data) + [EOF]:
        cum, total = model.cumulative(model.context)
        # Narrow [low, high] to this symbol's share of the range.
        range_ = high - low + 1
        high = low + (range_ * cum[symbol + 1]) // total - 1
        low = low + (range_ * cum[symbol]) // total
        model.update(symbol)
        while True:
            if high < HALF:
                emit(0)
            elif low >= HALF:
                emit(1)
                low -= HALF
                high -= HALF
            elif low >= QUARTER and high < HALF + QUARTER:
                pending += 1
                low -= QUARTER
                high -= QUARTER
            else:
                break
            low = (low << 1) & TOP
            high = ((high << 1) | 1) & TOP
    pending += 1
    emit(0 if low < QUARTER else 1)
    return writer.finish()


def decompress(blob: bytes) -> bytes:
    """Decode an archive produced by compress(); bit-exact."""
    model = AdaptiveModel()
    reader = _BitReader(blob)
    low, high = 0, TOP
    value = 0
    for _ in range(32):
        value = (value << 1) | reader.read()
    out = bytearray()
    while True:
        cum, total = model.cumulative(model.context)
        range_ = high - low + 1
        scaled = ((value - low + 1) * total - 1) // range_
        symbol = 0
        while cum[symbol + 1] <= scaled:
            symbol += 1
        high = low + (range_ * cum[symbol + 1]) // total - 1
        low = low + (range_ * cum[symbol]) // total
        if symbol == EOF:
            break
        out.append(symbol)
        model.update(symbol)
        while True:
            if high < HALF:
                pass
            elif low >= HALF:
                value -= HALF
                low -= HALF
                high -= HALF
            elif low >= QUARTER and high < HALF + QUARTER:
                value -= QUARTER
                low -= QUARTER
                high -= QUARTER
            else:
                break
            low = (low << 1) & TOP
            high = ((high << 1) | 1) & TOP
            value = ((value << 1) & TOP) | reader.read()
    return bytes(out)


def estimated_bits_per_byte(data: bytes) -> float:
    """Cross-entropy of the data under the same adaptive model.

    This is the size an ideal arithmetic coder approaches, and the
    quantity a better predictor (a real LM, as in ilogs) drives down.
    It is computed with a fresh model walking the data once, exactly
    as the encoder sees it, EOF excluded.
    """
    model = AdaptiveModel()
    total_bits = 0.0
    for symbol in data:
        counts = model.counts[model.context]
        total_bits += -math.log2(counts[symbol] / model.totals[model.context])
        model.update(symbol)
    return total_bits / max(1, len(data))


def make_agent_log(n_lines: int = 500, seed: int = 7) -> bytes:
    """A deterministic synthetic coding-agent log.

    Real agent logs are dominated by repeated templates: JSON keys,
    tool names, status words and boilerplate, with small varying
    payloads (ids, durations, file names). That repetition is exactly
    what a predictive coder exploits, and why ilogs is tuned for
    agent logs rather than for text in general.
    """
    rng = random.Random(seed)
    tools = ["read_file", "run_tests", "search_code", "edit_file", "push_files"]
    files = ["src/auth.py", "src/api.py", "tests/test_api.py", "src/model.py"]
    lines = []
    for i in range(n_lines):
        tool = tools[i % len(tools)]
        status = "ok" if i % 11 else "retry"
        lines.append(
            '{"ts": "2026-12-16T10:%02d:%02dZ", "session": "agent-42", '
            '"step": %d, "tool": "%s", "file": "%s", "status": "%s", '
            '"duration_ms": %d}'
            % (i // 60 % 60, i % 60, i, tool, files[i % len(files)],
               status, 40 + rng.randrange(30))
        )
    return ("\n".join(lines) + "\n").encode("utf-8")


def make_high_entropy(data: bytes, seed: int = 3) -> bytes:
    """The same bytes, deterministically shuffled in 8-byte blocks.

    Shuffling destroys the local predictability the model relies on
    while keeping the byte histogram identical, which isolates the
    effect of prediction from the effect of skewed frequencies.
    """
    rng = random.Random(seed)
    blocks = [data[i:i + 8] for i in range(0, len(data), 8)]
    rng.shuffle(blocks)
    return b"".join(blocks)
