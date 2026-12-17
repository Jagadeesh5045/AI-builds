"""Tests for the ilogs-style predictive codec. Stdlib unittest only."""

import random
import unittest

from predictive_codec import (
    compress,
    decompress,
    estimated_bits_per_byte,
    make_agent_log,
    make_high_entropy,
)


class RoundTripTests(unittest.TestCase):
    def check(self, data: bytes) -> bytes:
        blob = compress(data)
        self.assertEqual(decompress(blob), data)
        return blob

    def test_empty(self):
        self.check(b"")

    def test_single_byte(self):
        self.check(b"a")

    def test_all_byte_values(self):
        self.check(bytes(range(256)) * 3)

    def test_unicode_text(self):
        self.check("Lossless means every byte back, café ☃ 42.".encode("utf-8") * 20)

    def test_random_bytes_are_still_lossless(self):
        rng = random.Random(11)
        data = bytes(rng.randrange(256) for _ in range(1500))
        self.check(data)  # may expand slightly; must never lose a byte

    def test_agent_log(self):
        self.check(make_agent_log(120))


class CompressionBehaviourTests(unittest.TestCase):
    def test_agent_log_compresses_below_raw(self):
        log = make_agent_log()
        self.assertLess(len(compress(log)), len(log))

    def test_prediction_beats_no_prediction(self):
        # Same bytes, same histogram: shuffling away the local
        # structure must make the archive clearly larger.
        log = make_agent_log()
        self.assertGreater(
            len(compress(make_high_entropy(log))),
            len(compress(log)),
        )

    def test_model_entropy_orders_the_corpora(self):
        log = make_agent_log()
        self.assertLess(estimated_bits_per_byte(log), 8.0)
        self.assertGreater(
            estimated_bits_per_byte(make_high_entropy(log)),
            estimated_bits_per_byte(log),
        )

    def test_repetition_is_nearly_free(self):
        data = b"predictable " * 400
        self.assertLess(len(compress(data)), len(data) // 2)


if __name__ == "__main__":
    unittest.main()
