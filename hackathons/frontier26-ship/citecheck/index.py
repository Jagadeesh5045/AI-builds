"""A tiny TF-IDF index over source chunks, standard library only."""

import math
from collections import Counter

from .text import tokenize


class TfidfIndex:
    """Index a list of source chunks and score text against each chunk."""

    def __init__(self, chunks):
        self.chunks = list(chunks)
        self._doc_tokens = [tokenize(c) for c in self.chunks]
        n_docs = len(self.chunks)
        df = Counter()
        for tokens in self._doc_tokens:
            for term in set(tokens):
                df[term] += 1
        self._idf = {
            term: math.log((1 + n_docs) / (1 + count)) + 1.0
            for term, count in df.items()
        }
        self._vectors = [self._vectorise(tokens) for tokens in self._doc_tokens]

    def _vectorise(self, tokens):
        counts = Counter(tokens)
        total = max(len(tokens), 1)
        return {
            term: (count / total) * self._idf.get(term, 1.0)
            for term, count in counts.items()
        }

    @staticmethod
    def _cosine(vec_a, vec_b):
        if not vec_a or not vec_b:
            return 0.0
        dot = sum(w * vec_b.get(term, 0.0) for term, w in vec_a.items())
        norm_a = math.sqrt(sum(w * w for w in vec_a.values()))
        norm_b = math.sqrt(sum(w * w for w in vec_b.values()))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)

    def score(self, text):
        """Return a support score per chunk: cosine similarity weighted by coverage.

        Pure cosine similarity overstates support for short claims that share
        one common domain word with a chunk. Weighting by coverage, the share
        of the claim's distinct content terms that actually appear in the
        chunk, keeps a single shared word from passing as evidence.
        """
        tokens = tokenize(text)
        query_vec = self._vectorise(tokens)
        query_terms = set(tokens)
        scores = []
        for vec, doc_tokens in zip(self._vectors, self._doc_tokens):
            cosine = self._cosine(query_vec, vec)
            if query_terms:
                coverage = len(query_terms & set(doc_tokens)) / len(query_terms)
            else:
                coverage = 0.0
            scores.append(cosine * coverage)
        return scores
