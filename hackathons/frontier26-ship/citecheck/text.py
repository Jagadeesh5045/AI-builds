"""Text helpers: tokenisation, stopword removal and sentence splitting."""

import re

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "of", "to", "in", "on", "at", "for", "with", "by", "from", "as",
    "it", "its", "this", "that", "these", "those", "and", "or", "but",
    "if", "then", "so", "such", "into", "over", "under", "per",
    "has", "have", "had", "do", "does", "did", "can", "could", "will",
    "would", "may", "might", "you", "your", "we", "our", "they", "their",
    "he", "she", "his", "her", "i", "me", "my", "am", "pm",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_CITATION_RE = re.compile(r"\[(\d+)\]")


def tokenize(text):
    """Return content tokens for text: lowercase words, stopwords removed."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def split_sentences(text):
    """Split text into trimmed sentences."""
    parts = _SENTENCE_RE.split(text.strip())
    return [p.strip() for p in parts if p.strip()]


def extract_citations(sentence):
    """Return the 1-based source indices cited in a sentence, e.g. [1] or [2]."""
    return [int(m) for m in _CITATION_RE.findall(sentence)]


def strip_citations(sentence):
    """Remove [n] citation markers from a sentence."""
    return _CITATION_RE.sub("", sentence).strip()
