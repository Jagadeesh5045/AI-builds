"""E-LongRAG in miniature: retrieve long, prompt short.

Trending hook (27 Dec 2026 coverage): E-LongRAG (arXiv:2612.39410,
posted 23 Dec 2026) decouples coarse long-chunk retrieval from prompt
assembly. It retrieves roughly 4,000-token chunks with hybrid search
(multi-passage pooled dense indexing plus Okapi BM25, fused with
Reciprocal Rank Fusion), slices the chunks into paragraphs, scores each
paragraph against the query with a small cross-encoder, then prunes with
a query-adaptive threshold tau(q) = max(tau_min, mu - alpha * sigma)
plus cosine deduplication. The paper reports, on 200 HotpotQA queries
with a 1.5B reader, about 70 percent prompt reduction and 1.8x lower
latency while preserving exact match. Those are the paper's figures,
not reproduced here.

This stdlib-only miniature rebuilds the mechanism, not the models:

1. Hybrid long-chunk retrieval: BM25 plus a hashed bag-of-words dense
   index, fused with Reciprocal Rank Fusion (RRF).
2. Paragraph slicing: retrieved chunks are split back into paragraphs.
3. Paragraph scoring: a cross-encoder stand-in combining TF cosine with
   exact query-term coverage. It sees query and paragraph together,
   which is the property that matters here, not its accuracy.
4. Adaptive pruning: tau(q) = max(tau_min, mu - alpha * sigma) over the
   paragraph scores for that query, then cosine deduplication so a
   near-copy of a kept paragraph cannot spend prompt budget twice.

The synthetic corpus is built so the trade-off is visible: each query
has two gold paragraphs buried inside long chunks full of topical
filler, plus near-duplicate copies of the gold text. Four prompt
strategies are compared on identical retrieved chunks: no filtering,
fixed top-k paragraphs, a fixed score threshold, and the adaptive
threshold with deduplication. Metrics are prompt tokens, gold recall,
paragraph precision, and an extractive answer-token F1 proxy (the
fraction of gold answer tokens present in the assembled prompt,
penalised by prompt size through precision). No LLM is run and no
real corpus is measured; the point is the shape of the trade-off.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
import statistics
from functools import lru_cache
from collections import Counter
from dataclasses import dataclass, field

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOP = {"the", "a", "an", "of", "in", "on", "for", "and", "to", "is", "was", "with", "by", "at", "from"}


def tokens(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOP]


# ---------------------------------------------------------------- corpus

@dataclass
class Paragraph:
    pid: int
    text: str
    gold_for: int = -1          # query id this paragraph answers, or -1
    duplicate_of: int = -1      # pid of the paragraph this near-copies

    @property
    def n_tokens(self) -> int:
        return len(self.text.split())


@dataclass
class Chunk:
    cid: int
    paragraphs: list[Paragraph] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n\n".join(p.text for p in self.paragraphs)

    @property
    def n_tokens(self) -> int:
        return sum(p.n_tokens for p in self.paragraphs)


@dataclass
class Query:
    qid: int
    text: str
    answer_tokens: set[str]


ENTITIES = [
    ("harbour", "ferry", "timetable"), ("orchard", "apple", "harvest"),
    ("glacier", "meltwater", "survey"), ("library", "archive", "catalogue"),
    ("railway", "signal", "maintenance"), ("vineyard", "grape", "pruning"),
    ("observatory", "telescope", "calibration"), ("bakery", "sourdough", "starter"),
    ("wetland", "reed", "restoration"), ("foundry", "furnace", "casting"),
    ("lighthouse", "lens", "rotation"), ("apiary", "hive", "inspection"),
]
FILLER = (
    "committee reviewed seasonal staffing budgets and noted routine "
    "correspondence about venues catering transport signage printing "
    "insurance renewals volunteer rotas community notices workshop "
    "schedules equipment storage cleaning contracts visitor parking "
    "newsletter deadlines membership forms grant paperwork audit trails"
).split()


def build_corpus(n_queries: int = 60, paras_per_chunk: int = 8, seed: int = 27):
    """Long chunks: gold paragraphs buried in topical filler.

    Each query asks about one entity pair. Its two gold paragraphs each
    carry half the answer tokens. A near-duplicate of one gold paragraph
    is planted in a different chunk, so deduplication has something to
    remove. Filler paragraphs mention the entity words (so chunk-level
    retrieval likes them) but carry no answer tokens.
    """
    rng = random.Random(seed)
    paragraphs: list[Paragraph] = []
    queries: list[Query] = []

    def add(text: str, gold_for: int = -1, duplicate_of: int = -1) -> Paragraph:
        p = Paragraph(pid=len(paragraphs), text=text, gold_for=gold_for,
                      duplicate_of=duplicate_of)
        paragraphs.append(p)
        return p

    gold: dict[int, list[Paragraph]] = {}
    for qid in range(n_queries):
        a, b, c = ENTITIES[qid % len(ENTITIES)]
        tag = f"sector{qid}"
        ans_a = {f"{a}metric{qid}", f"{b}rate{qid}"}
        ans_b = {f"{c}window{qid}", f"{a}limit{qid}"}
        queries.append(Query(
            qid=qid,
            text=f"What are the {a} {b} {c} figures for {tag}?",
            answer_tokens=ans_a | ans_b,
        ))
        g1 = add(f"The {a} {b} {c} report for {tag} records "
                 f"{sorted(ans_a)[0]} and {sorted(ans_a)[1]} after the "
                 f"annual {a} inspection of the {b} {c} programme.",
                 gold_for=qid)
        g2 = add(f"For {tag}, the {a} {b} {c} appendix lists "
                 f"{sorted(ans_b)[0]} alongside {sorted(ans_b)[1]} in the "
                 f"closing {c} summary for the {a} {b} team.",
                 gold_for=qid)
        # Near-duplicate: same content words, shuffled filler framing.
        dup = add(f"Summary copy: {tag} {a} {b} {c} report records "
                  f"{sorted(ans_a)[0]} and {sorted(ans_a)[1]} after the "
                  f"annual {a} inspection of the {b} {c} programme.",
                  gold_for=qid, duplicate_of=g1.pid)
        gold[qid] = [g1, g2, dup]

    filler: list[Paragraph] = []
    n_filler = n_queries * paras_per_chunk * 2
    for i in range(n_filler):
        a, b, c = ENTITIES[i % len(ENTITIES)]
        words = rng.sample(FILLER, 14)
        filler.append(add(f"Notes on {a} {b} {c} administration: " +
                          " ".join(words) + f" reference item{i}."))

    # Assemble chunks: shuffle everything, then chunk sequentially. Gold
    # paragraphs therefore sit inside long chunks dominated by filler.
    pool = paragraphs[:]
    rng.shuffle(pool)
    chunks = [Chunk(cid=i, paragraphs=pool[i:i + paras_per_chunk])
              for i in range(0, len(pool) - paras_per_chunk + 1, paras_per_chunk)]
    return queries, chunks, gold


# ------------------------------------------------------- hybrid retrieval

class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokens(d)) for d in docs]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avg_len = statistics.mean(self.lens) if self.lens else 0.0
        df = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5))
                    for t, d in df.items()}

    def score(self, query: str, idx: int) -> float:
        tf, length = self.tfs[idx], self.lens[idx]
        total = 0.0
        for term in tokens(query):
            f = tf.get(term, 0)
            if not f:
                continue
            denom = f + self.k1 * (1 - self.b + self.b * length / self.avg_len)
            total += self.idf.get(term, 0.0) * f * (self.k1 + 1) / denom
        return total


@lru_cache(maxsize=None)
def hashed_embedding(text: str, dim: int = 128) -> list[float]:
    vec = [0.0] * dim
    for tok in tokens(text):
        h = int(hashlib.md5(tok.encode()).hexdigest()[:8], 16)
        vec[h % dim] += 1.0 if (h >> 8) % 2 == 0 else -1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def rrf_fuse(rankings: list[list[int]], k: int = 60) -> list[int]:
    scores: Counter[int] = Counter()
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            scores[idx] += 1.0 / (k + rank + 1)
    return [idx for idx, _ in scores.most_common()]


_RETRIEVE_CACHE: dict = {}


def retrieve_chunks(query: str, chunks: list[Chunk], top_n: int = 5) -> list[Chunk]:
    key = (query, len(chunks), top_n)
    if key in _RETRIEVE_CACHE:
        return _RETRIEVE_CACHE[key]
    bm25 = BM25([c.text for c in chunks])
    q_emb = hashed_embedding(query)
    by_bm25 = sorted(range(len(chunks)),
                     key=lambda i: bm25.score(query, i), reverse=True)
    by_dense = sorted(range(len(chunks)),
                      key=lambda i: cosine(q_emb, hashed_embedding(chunks[i].text)),
                      reverse=True)
    fused = rrf_fuse([by_bm25[:20], by_dense[:20]])
    result = [chunks[i] for i in fused[:top_n]]
    _RETRIEVE_CACHE[key] = result
    return result


# ----------------------------------------------------- paragraph pruning

def paragraph_score(query: str, paragraph: Paragraph) -> float:
    """Cross-encoder stand-in: query and paragraph scored together."""
    q_toks = tokens(query)
    p_toks = tokens(paragraph.text)
    if not q_toks or not p_toks:
        return 0.0
    q_tf, p_tf = Counter(q_toks), Counter(p_toks)
    dot = sum(q_tf[t] * p_tf.get(t, 0) for t in q_tf)
    cos = dot / (math.sqrt(sum(v * v for v in q_tf.values())) *
                 math.sqrt(sum(v * v for v in p_tf.values())))
    coverage = sum(1 for t in set(q_toks) if t in p_tf) / len(set(q_toks))
    return 0.6 * cos + 0.4 * coverage


def adaptive_threshold(scores: list[float], tau_min: float = 0.40,
                       alpha: float = 0.5) -> float:
    """tau(q) = max(tau_min, mu - alpha * sigma), as in E-LongRAG."""
    if not scores:
        return tau_min
    mu = statistics.mean(scores)
    sigma = statistics.pstdev(scores) if len(scores) > 1 else 0.0
    return max(tau_min, mu - alpha * sigma)


def deduplicate(scored: list[tuple[Paragraph, float]],
                sim_threshold: float = 0.85) -> list[Paragraph]:
    """Keep highest-scored first; drop near-copies of anything kept."""
    kept: list[Paragraph] = []
    kept_embs: list[list[float]] = []
    for para, _ in sorted(scored, key=lambda x: x[1], reverse=True):
        emb = hashed_embedding(para.text, dim=256)
        if any(cosine(emb, e) >= sim_threshold for e in kept_embs):
            continue
        kept.append(para)
        kept_embs.append(emb)
    return kept


def select_paragraphs(query: str, chunks: list[Chunk], strategy: str,
                      top_k: int = 6, fixed_tau: float = 0.35) -> list[Paragraph]:
    paras = [p for c in chunks for p in c.paragraphs]
    if strategy == "none":
        return paras
    scored = [(p, paragraph_score(query, p)) for p in paras]
    if strategy == "topk":
        return [p for p, _ in sorted(scored, key=lambda x: x[1], reverse=True)[:top_k]]
    if strategy == "fixed":
        return [p for p, s in scored if s >= fixed_tau]
    if strategy == "adaptive":
        tau = adaptive_threshold([s for _, s in scored])
        return deduplicate([(p, s) for p, s in scored if s >= tau])
    raise ValueError(f"unknown strategy: {strategy}")


# -------------------------------------------------------------- experiment

def evaluate(strategy: str, queries, chunks) -> dict:
    tot_tokens = tot_recall = tot_precision = tot_f1 = 0.0
    for q in queries:
        retrieved = retrieve_chunks(q.text, chunks, top_n=5)
        kept = select_paragraphs(q.text, retrieved, strategy)
        kept_tokens = sum(p.n_tokens for p in kept)
        gold_kept = {p.pid for p in kept if p.gold_for == q.qid
                     and p.duplicate_of == -1}
        recall = len(gold_kept) / 2.0
        precision = (sum(1 for p in kept if p.gold_for == q.qid) /
                     len(kept)) if kept else 0.0
        present = set()
        for p in kept:
            present |= set(tokens(p.text)) & q.answer_tokens
        ans_recall = len(present) / len(q.answer_tokens)
        # Answer-token F1 proxy: recall of answer tokens against the
        # share of prompt tokens that are answer tokens.
        ans_precision = len(present) / kept_tokens if kept_tokens else 0.0
        f1 = (2 * ans_precision * ans_recall /
              (ans_precision + ans_recall)) if (ans_precision + ans_recall) else 0.0
        tot_tokens += kept_tokens
        tot_recall += recall
        tot_precision += precision
        tot_f1 += f1
    n = len(queries)
    return {"strategy": strategy, "mean_tokens": tot_tokens / n,
            "gold_recall": tot_recall / n, "precision": tot_precision / n,
            "answer_f1_proxy": tot_f1 / n}


def main() -> None:
    queries, chunks, _ = build_corpus()
    print(f"corpus: {len(queries)} queries, {len(chunks)} long chunks, "
          f"mean chunk tokens {statistics.mean(c.n_tokens for c in chunks):.0f}")
    print(f"{'strategy':<10} {'prompt tok':>10} {'gold recall':>11} "
          f"{'precision':>9} {'ans F1*':>8}")
    base = None
    for strategy in ("none", "topk", "fixed", "adaptive"):
        r = evaluate(strategy, queries, chunks)
        if base is None:
            base = r["mean_tokens"]
        cut = 100 * (1 - r["mean_tokens"] / base)
        print(f"{strategy:<10} {r['mean_tokens']:>10.0f} "
              f"{r['gold_recall']:>11.3f} {r['precision']:>9.3f} "
              f"{r['answer_f1_proxy']:>8.3f}   ({cut:.0f}% smaller than none)")
    print("* extractive proxy, not an LLM score. Synthetic corpus; "
          "the shape of the trade-off is the result, not the numbers.")


if __name__ == "__main__":
    main()
