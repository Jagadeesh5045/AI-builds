# Retrieval Layers miniature: latent lookup vs prefill RAG

Trending source, 30 December 2026: Agrawal et al., "Retrieval Layers: Fast
End-to-End Retrieval with Sparse Attention", arXiv:2612.44477. Instead of
retrieving text and prefilling it into the context (standard RAG, a post-hoc
scaffold around the model), the paper inserts end-to-end learnable sparse
cross-attention layers into the model itself, so lookup over external text
happens in latent space. The authors report, with a Qwen3-4B backbone
(ReLay-LM), higher multi-hop QA accuracy than vanilla and post-trained RAG,
over 3x lower time to first token, and needle-in-a-haystack retrieval
extended to 32M tokens. Those are the paper's figures; nothing here
reproduces the model.

This is a stdlib-only miniature of the mechanism, with synthetic data and
deterministic seeds. It asks three questions:

1. What does each design pay per query?
2. What does the cheaper slot buy in multi-hop recall?
3. Where does the latent path lose?

## Cost: context stays at prompt length

Prompt 256 tokens, chunks of 512 tokens, corpus of 1,000,000 chunks. The
index scan (one score per corpus chunk) is charged to both systems.

| system | context | attention pairs | KV tokens |
| --- | ---: | ---: | ---: |
| prefill RAG k=4 | 2,304 | 5,308,416 | 2,304 |
| prefill RAG k=8 | 4,352 | 18,939,904 | 4,352 |
| prefill RAG k=16 | 8,448 | 71,368,704 | 8,448 |
| retrieval layer m=16 | 256 | 69,632 | 272 |
| retrieval layer m=64 | 256 | 81,920 | 320 |
| retrieval layer m=256 | 256 | 131,072 | 512 |

Prefill self-attention is quadratic in prompt plus retrieved text, and the
KV cache grows by every retrieved token. The retrieval layer self-attends
over the prompt only, then cross-attends over m latent slots, so its cost
grows linearly in m. Under the same attention-pair budget as prefill k=8,
the layer could afford 73,728 latent slots in pair-count terms. That number
is an upper bound from pair counting only: it ignores per-slot width,
memory bandwidth, and the index scan, which at 1M chunks dominates the
layer's own attention cost. The honest summary is that candidate slots stop
being the scarce resource; the index and the latent representation become
the bottleneck instead.

## Recall: cheap slots hold both hops

A two-hop question needs two fact chunks. Both systems use the same scorer
here, so the only difference is how many candidates each can afford to hold.
Synthetic corpus: 4,000 chunks, 128 topics, 10% near-duplicate distractors,
300 trials, both facts must land inside the slot count.

| slots | two-hop recall |
| ---: | ---: |
| 2 | 0.000 |
| 4 | 0.007 |
| 8 | 0.057 |
| 16 | 0.327 |
| 32 | 0.807 |

Near-duplicates of each hop's topic crowd small slot counts: a system that
can only afford 8 candidates (the prefill k=8 row above) holds both hops
about 6% of the time in this corpus, while 32 latent slots, still far
cheaper than prefill k=8 in pairs and KV, reach about 81%. This is the
structural reason a latent lookup can beat prefill RAG on multi-hop
questions even with an identical scorer: it can afford to look at more.

## Failure mode: pooled latents dilute exact detail

Chunk-level recall is not the whole story. If a chunk is compressed into a
pooled latent slot, an exact value buried in it (a date, a price, an ID)
carries signal that shrinks like 1/sqrt(chunk length) under mean pooling,
while prefilled text keeps the token itself. Modelling readout as a noisy
choice among 8 candidates:

| readout path | exact-value accuracy |
| --- | ---: |
| prefilled text | 0.900 |
| pooled latent, 16-token chunk | 0.287 |
| pooled latent, 64-token chunk | 0.198 |
| pooled latent, 256-token chunk | 0.161 |
| pooled latent, 1,024-token chunk | 0.137 |

Chance is 0.125, so a long pooled chunk is barely readable for exact
values even when retrieval found the right chunk. The real architecture
attends sparsely over token-level latents rather than one pooled vector per
chunk, which is exactly the design pressure this failure mode creates: the
sparser and more compressed the latent lookup, the more fine detail it must
work to preserve.

## Run it

```bash
python3 retrieval_layers.py        # cost table, recall curve, readout
python3 test_retrieval_layers.py   # 10 tests, no dependencies
```

## Takeaway for RAG systems work

Moving retrieval inside the model changes which resource is scarce. Context
tokens and KV cache stop scaling with retrieved text, so candidate count
can grow by orders of magnitude, which is what multi-hop recall needs. In
exchange, the index scan and the fidelity of the latent representation
become the limits, and exact-value questions are where compressed latents
are most exposed. A practical hybrid follows: latent lookup for breadth,
then prefill the few chunks whose exact wording the answer depends on.
