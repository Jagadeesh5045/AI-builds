# Diffusion block decoding, in miniature

**Trending topic (11 Dec 2026):** News round-ups on 11 Dec 2026 reported
Black Forest Labs releasing Flung 8B, described as its first text model and
a diffusion language model that denoises 128-token blocks instead of
writing one token at a time, producing up to 6.5 tokens per pass, and
Zyphra's ZAYA1.5-8B-Diffusion, described as drafting a block of tokens with
diffusion and verifying it autoregressively with the same weights. Those
speed and size figures are the companies' own reported numbers, quoted
here as context, not as results of this demo.

## What this code shows

`diffusion_block_decode.py` is a stdlib-only teaching model of the
*decoding schedule*, not a neural network:

- A smoothed bigram model is learned from a tiny built-in corpus, with
  counts in both directions so a position can be scored from its left
  neighbour, its right neighbour, or both.
- **Autoregressive baseline:** greedy left-to-right decoding commits
  exactly one token per pass by construction.
- **Block diffusion:** the output starts as a fully masked block of 10
  positions. Each pass scores every masked position in parallel using
  whichever neighbours are already committed, and commits only positions
  whose confidence (the softmax-style gap between the best and runner-up
  candidate) clears a threshold that relaxes pass by pass. The final
  threshold is zero, so the block always completes.

## What to look at in the output

- Passes and tokens per pass for both schedules on the same model.
- The committed-per-pass list: early passes fix the high-context
  positions, later passes fill the ambiguous middle.
- The two texts can differ. Bidirectional context lets the block decoder
  use a right-hand neighbour that the left-to-right decoder has not
  produced yet.

## The honest caveat

Fewer passes is not free speed. Each diffusion pass scores the whole
block, so the real win depends on parallel hardware and block size,
which is exactly the trade-off behind the vendor figures above. This
demo measures the schedule (passes, tokens per pass), not wall-clock
time, and makes no speed claim of its own.

## Run it

```bash
python3 diffusion_block_decode.py
python3 -m unittest test_diffusion_block_decode -v
```

No dependencies beyond the Python standard library.
