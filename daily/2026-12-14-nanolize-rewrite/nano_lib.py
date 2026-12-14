"""Compact rewrite of original_lib: identical public API and behaviour.

Written the way a Nanolize-style agent aims to write the second version:
Counter for counting, comprehensions instead of append loops, and shared
work done once. No behaviour changes: the frozen checks in checks.py were
recorded from the original and this module must pass every one.
"""
import math
import re
from collections import Counter

STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "is", "it",
    "for", "on", "as", "are", "was", "with", "by", "at", "from",
}


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def remove_stopwords(tokens):
    return [t for t in tokens if t not in STOPWORDS]


def term_frequencies(tokens):
    counts = Counter(tokens)
    total = len(tokens)
    return {t: (c / total if total else 0.0) for t, c in counts.items()}


def document_frequencies(list_of_token_lists):
    return dict(sum((Counter(set(tokens)) for tokens in list_of_token_lists),
                      Counter()))


def inverse_document_frequencies(list_of_token_lists):
    n = len(list_of_token_lists)
    return {t: math.log(1.0 + n / c)
            for t, c in document_frequencies(list_of_token_lists).items()}


def tfidf_vector(tokens, idf_values):
    return {t: f * idf_values.get(t, 0.0)
            for t, f in term_frequencies(tokens).items()}


def cosine_similarity(first, second):
    dot = sum(v * second.get(t, 0.0) for t, v in first.items())
    na = math.sqrt(sum(v * v for v in first.values()))
    nb = math.sqrt(sum(v * v for v in second.values()))
    return dot / (na * nb) if na and nb else 0.0


def search(query, documents, k=3):
    docs = [remove_stopwords(tokenize(d)) for d in documents]
    idf = inverse_document_frequencies(docs)
    qv = tfidf_vector(remove_stopwords(tokenize(query)), idf)
    scored = [(i, cosine_similarity(qv, tfidf_vector(t, idf)))
              for i, t in enumerate(docs)]
    return sorted((p for p in scored if p[1] > 0.0),
                  key=lambda p: (-p[1], p[0]))[:k]


def chunk_text(text, size=10, overlap=2):
    words = text.split()
    step = size - overlap
    if step <= 0:
        raise ValueError("overlap must be smaller than size")
    # Original stops as soon as a chunk reaches the end, so the last start
    # is the first one whose chunk covers the final word.
    last = len(words) - size + step
    return [" ".join(words[s:s + size]) for s in range(0, max(last, 1) if words else 0, step)] if words else []


def top_terms(text, n=5):
    counts = Counter(remove_stopwords(tokenize(text)))
    return sorted(counts.items(), key=lambda p: (-p[1], p[0]))[:n]
