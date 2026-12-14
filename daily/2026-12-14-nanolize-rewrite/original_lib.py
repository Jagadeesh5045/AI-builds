"""Verbose original: small text retrieval utilities, written longhand.

This is the 'before' library for the Nanolize miniature. Every function is
written in an explicit, step-by-step style: manual loops, manual counting,
helper functions for single operations. It is correct, just bulky.
"""

import math
import re

STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "is", "it",
    "for", "on", "as", "are", "was", "with", "by", "at", "from",
}


def tokenize(text):
    lowered = text.lower()
    raw_tokens = re.findall(r"[a-z0-9]+", lowered)
    tokens = []
    for token in raw_tokens:
        tokens.append(token)
    return tokens


def remove_stopwords(tokens):
    kept = []
    for token in tokens:
        if token not in STOPWORDS:
            kept.append(token)
    return kept


def term_frequencies(tokens):
    frequencies = {}
    for token in tokens:
        if token in frequencies:
            frequencies[token] = frequencies[token] + 1
        else:
            frequencies[token] = 1
    total = len(tokens)
    normalised = {}
    for token in frequencies:
        if total > 0:
            normalised[token] = frequencies[token] / total
        else:
            normalised[token] = 0.0
    return normalised


def document_frequencies(list_of_token_lists):
    frequencies = {}
    for tokens in list_of_token_lists:
        seen_in_this_doc = set()
        for token in tokens:
            seen_in_this_doc.add(token)
        for token in seen_in_this_doc:
            if token in frequencies:
                frequencies[token] = frequencies[token] + 1
            else:
                frequencies[token] = 1
    return frequencies


def inverse_document_frequencies(list_of_token_lists):
    doc_freqs = document_frequencies(list_of_token_lists)
    number_of_docs = len(list_of_token_lists)
    idf_values = {}
    for token in doc_freqs:
        ratio = number_of_docs / doc_freqs[token]
        idf_values[token] = math.log(1.0 + ratio)
    return idf_values


def tfidf_vector(tokens, idf_values):
    term_freqs = term_frequencies(tokens)
    vector = {}
    for token in term_freqs:
        if token in idf_values:
            idf_value = idf_values[token]
        else:
            idf_value = 0.0
        vector[token] = term_freqs[token] * idf_value
    return vector


def cosine_similarity(first, second):
    dot_product = 0.0
    for token in first:
        if token in second:
            dot_product = dot_product + first[token] * second[token]
    first_norm_squared = 0.0
    for token in first:
        first_norm_squared = first_norm_squared + first[token] * first[token]
    second_norm_squared = 0.0
    for token in second:
        second_norm_squared = second_norm_squared + second[token] * second[token]
    first_norm = math.sqrt(first_norm_squared)
    second_norm = math.sqrt(second_norm_squared)
    if first_norm == 0.0 or second_norm == 0.0:
        return 0.0
    similarity = dot_product / (first_norm * second_norm)
    return similarity


def search(query, documents, k=3):
    tokenised_docs = []
    for document in documents:
        tokens = remove_stopwords(tokenize(document))
        tokenised_docs.append(tokens)
    idf_values = inverse_document_frequencies(tokenised_docs)
    query_tokens = remove_stopwords(tokenize(query))
    query_vector = tfidf_vector(query_tokens, idf_values)
    scored = []
    index = 0
    for tokens in tokenised_docs:
        doc_vector = tfidf_vector(tokens, idf_values)
        score = cosine_similarity(query_vector, doc_vector)
        if score > 0.0:
            scored.append((index, score))
        index = index + 1
    scored.sort(key=lambda pair: (-pair[1], pair[0]))
    results = []
    count = 0
    for pair in scored:
        if count < k:
            results.append(pair)
            count = count + 1
    return results


def chunk_text(text, size=10, overlap=2):
    words = text.split()
    chunks = []
    step = size - overlap
    if step <= 0:
        raise ValueError("overlap must be smaller than size")
    start = 0
    while start < len(words):
        end = start + size
        piece_words = words[start:end]
        piece = " ".join(piece_words)
        chunks.append(piece)
        if end >= len(words):
            break
        start = start + step
    return chunks


def top_terms(text, n=5):
    tokens = remove_stopwords(tokenize(text))
    frequencies = {}
    for token in tokens:
        if token in frequencies:
            frequencies[token] = frequencies[token] + 1
        else:
            frequencies[token] = 1
    pairs = []
    for token in frequencies:
        pairs.append((token, frequencies[token]))
    pairs.sort(key=lambda pair: (-pair[1], pair[0]))
    results = []
    count = 0
    for pair in pairs:
        if count < n:
            results.append(pair)
            count = count + 1
    return results
