# ilogs-style predictive coding: a predictor plus an arithmetic coder

A standard-library miniature of the idea behind Voyage AI's ilogs,
open-sourced on 15 December 2026 (Apache-2.0): lossless compression
where a model predicts the next token and an arithmetic coder turns
those predictions into bits.

## The trending item

Voyage AI released ilogs on 15 December 2026: a lossless text
compressor aimed at coding-agent logs, pairing a pruned language
model (Qwen3-0.6B-Base cut from 28 to 13 layers, 368M parameters,
fine-tuned on 5.9B tokens weighted toward agent logs) with arithmetic
coding, running in integer arithmetic so archives are bit-identical
on any machine. Vendor-reported figures, on Voyage's own benchmark
mix of coding-agent logs and Wikipedia on one H100: 12.7x
compression at about 8 minutes per GB to compress, where earlier
LM compressors took hours to weeks per GB; a slower long variant
reaches 14.6x. Voyage also notes the limits itself: still far slower
than gzip, and the model weights are not counted in the ratio. All
figures in this paragraph are Voyage's, not measurements made here.

Sources: Voyage AI, "Way faster lossless compression with LLMs"
(15 Dec 2026); the voyage-ai/ilogs repository and the
imodels/ilogs-lm model card on Hugging Face.

## What this miniature does

`predictive_codec.py` keeps the coding maths and shrinks the
predictor to the smallest thing that still predicts:

- An order-1 adaptive model: the probability of each next byte is
  estimated from counts of what followed the previous byte, updated
  after every byte, with Laplace smoothing so no byte ever gets
  probability zero. That is what keeps the codec lossless on any
  input, including random bytes.
- A 32-bit arithmetic coder (Witten-Neal-Cleary style, with E1/E2/E3
  scaling) that narrows a range by each symbol's probability share.
  The decoder runs the identical model and updates, so no frequency
  table is ever stored in the archive.
- `estimated_bits_per_byte` reports the model's cross-entropy, the
  size an ideal coder approaches and the number a better predictor
  drives down.

## Measured here (stdlib, this machine)

| corpus | raw | zlib 9 | arithmetic | model bits/byte | round trip |
|---|---|---|---|---|---|
| synthetic agent log, 500 lines | 74,078 | 4,232 (17.50x) | 22,949 (3.23x) | 2.48 | bit-exact |
| same log, block-shuffled | 74,078 | 20,756 (3.57x) | 29,016 (2.55x) | 3.13 | bit-exact |
| plain prose | 4,000 | 118 (33.90x) | 2,086 (1.92x) | 4.17 | bit-exact |

Three honest readings:

1. The coder is faithful: coded bits per byte matches the model's
   estimated cross-entropy (2.48 on the log) almost exactly.
   Arithmetic coding is solved; prediction is the variable.
2. Shuffling keeps every byte count identical but breaks local
   predictability, and both coders get worse. Prediction, not
   coding, does the work.
3. zlib beats this tiny model easily, because a dictionary coder
   exploits the log's long repeated templates while an order-1 model
   sees one byte of context. ilogs exists precisely to close that
   gap with a real language model as the predictor, at GPU cost
   zlib never pays. Whether that trade is worth it depends on how
   much agent log you store and for how long, which is the real
   engineering question the release raises.

## Run it

```bash
python3 demo.py                  # the table above, with checks
python3 -m unittest test_predictive_codec -v   # 10 tests
```

Tests cover round trips on empty, single-byte, all-byte-values,
unicode and random inputs (random data may expand slightly and must
never lose a byte), plus the behavioural claims: the log compresses
below raw, shuffling makes the archive larger, and repetition is
nearly free.
