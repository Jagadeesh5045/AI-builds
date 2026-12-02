# Subquadratic context: block-routed sparse attention vs dense attention

**Trending, 2 Dec 2026:** Subquadratic released Savant, its first generally
available model, combining a 4-million-token context window with sparse
attention instead of dense attention (SiliconANGLE, 2 Dec 2026). Dense
attention weighs every token against every other token, so doubling the
context quadruples the work. Savant's figures, as reported from the company
in the launch coverage: 92.6% across the 13 RULER benchmarks at the full
4M-token length, pricing of $0.10 per million input tokens, $0.50 per
million output tokens and $0.01 per million cached tokens, and availability
via Subquadratic's own platform, SageMaker JumpStart and BaseTen, with
OpenRouter distribution being sought.

This demo is not Savant's architecture. Subquadratic does not publish its
exact scheme in the launch coverage, only that it uses sparse attention.
The code here demonstrates the underlying idea honestly, with exact counts:
split the document into blocks, summarise each block, route a query to the
few blocks worth reading in full, and never pay the dense price.

## What the code does

`subquadratic.py` (stdlib only) builds a synthetic long document of topic
blocks (64 tokens per block, 512 topics, 24-dim unit vectors) with 20
planted needle key to value pairs, then compares three retrievers:

- **Dense:** score the query against every token.
- **Block-routed:** score every block summary (n/64 scores), read all tokens
  in the top-k blocks plus a 128-token local window.
- **Two-level:** score superblock summaries (means of 16 block summaries)
  first, then block summaries only inside the best superblocks.

## Measured results (seeded, reproducible)

| tokens | dense recall | dense comparisons/query | block k=4 recall | block k=4 comparisons/query | two-level k=4 recall | two-level comparisons/query |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 1.00 | 4,096 | 1.00 | 435 | 1.00 | 439 |
| 16,384 | 1.00 | 16,384 | 1.00 | 636 | 0.55 | 464 |
| 65,536 | 0.95 | 65,536 | 0.95 | 1,408 | 0.30 | 512 |

Findings:

1. **Block routing keeps dense-level recall for a fraction of the work:**
   at 65,536 tokens it matches dense recall (0.95) with 1,408 comparisons
   per query instead of 65,536, about 47x fewer, and the advantage grows
   with length (about 9x at 4k, 26x at 16k).
2. **Routing width is the quality knob:** k=1 recall falls as the document
   grows (0.90, 0.60, 0.40), because same-topic distractor blocks crowd the
   single slot. k=4 restores it at every length tested.
3. **The honest failure: two-level routing collapses at scale.** It is the
   cheapest scheme (512 comparisons per query at 65k) and the worst
   (recall 0.30). Mean-pooling 16 block summaries into one superblock
   summary dilutes a single needle's topic until the router cannot find
   its superblock. Saving comparisons is easy; routing fidelity is the
   hard part, which is why real long-context systems use learned routing
   or approximate indexes rather than plain mean summaries.
4. **Full-sequence arithmetic:** charging every token its fixed attended
   set (window 128 + 4 blocks of 64) plus one block-summary scan per block,
   a 4M-token pass needs about 5.44 billion pair scores against dense
   attention's 16 trillion, about 2,940x fewer. The summary scan is the
   remaining growth term and is stated openly in the code, not hidden.

## Pricing check

At Savant's launch pricing, one full uncached 4M-token input costs exactly
$0.40 (4M x $0.10/M), matching the figure worked out in the launch
coverage. A 4M input with 100k output tokens and half the input cached
costs $0.27 in the demo's `savant_cost` function.

## Run it

```bash
python3 subquadratic.py        # experiment table plus pricing check
python3 test_subquadratic.py   # 13/13 tests
```

## Limits

Synthetic vectors, not a trained model: block topics are random unit
vectors, needle keys equal their block topic exactly, and recall numbers
describe this toy, not Savant or any production system. The full-sequence
figures are pair-score arithmetic for the stated scheme, not wall-clock
benchmarks. Company benchmark and pricing figures are labelled as reported
in the launch coverage throughout.
