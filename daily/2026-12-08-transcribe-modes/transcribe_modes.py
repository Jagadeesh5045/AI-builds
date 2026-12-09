"""Verbatim vs clean transcription, word timestamps, language ID and
full-vs-nano routing, in the spirit of Cohere Transcribe 2 / 2 Nano
(released 7 Dec 2026, open weights, Apache 2.0).

Cohere's reported figures (labelled as the vendor's, not measured here):
Transcribe 2 (2B) averages 4.39% word error rate on the Open ASR
Leaderboard English sets; Transcribe 2 Nano (450M) averages 5.22%.
Both add word-level timestamps, automatic language detection and a
choice of verbatim or clean output. This module is a stdlib-only toy
that works on already-transcribed word streams: it shows what the two
output modes actually do to a transcript, why timestamps must survive
cleaning, how cheap language ID can be, and when the nano model is the
right trade. No audio and no neural network are involved.
"""
from __future__ import annotations
from dataclasses import dataclass

FILLERS = {"um", "uh", "er", "erm", "hmm"}
# "like" and "you know" are fillers only in some contexts; this toy
# treats a standalone "like" between commas/pauses as a filler when
# the caller marks it, to stay honest about the ambiguity.
REPORTED_WER = {"full": 0.0439, "nano": 0.0522}  # Cohere, English sets
MODEL_PARAMS_B = {"full": 2.0, "nano": 0.45}

@dataclass(frozen=True)
class Word:
    text: str
    start: float
    end: float
    conf: float = 1.0
    def __post_init__(self):
        if self.end < self.start:
            raise ValueError("word ends before it starts")

def clean_transcript(words, drop_marked_like=True):
    """Verbatim -> clean: drop fillers and immediate stutter repeats.

    Timestamps of surviving words are preserved exactly, so a cleaned
    transcript still aligns to the audio; the gaps where fillers were
    removed remain visible as silence between words.
    """
    out = []
    for w in words:
        low = w.text.lower().strip(",.")
        if low in FILLERS:
            continue
        if drop_marked_like and low == "like" and w.conf < 0.5:
            continue  # low-confidence standalone "like" = filler here
        if out and out[-1].text.lower() == w.text.lower():
            continue  # stutter repeat: "the the" -> "the"
        out.append(w)
    return out

def render(words):
    return " ".join(w.text for w in words)

def gaps(words):
    """Silences between consecutive words, in seconds."""
    return [round(b.start - a.end, 3) for a, b in zip(words, words[1:])]

STOPWORDS = {
    "en": {"the", "is", "and", "we", "to", "of", "a", "in", "that", "it"},
    "es": {"el", "la", "es", "y", "de", "los", "una", "en", "que", "los"},
    "fr": {"le", "la", "est", "et", "de", "les", "une", "en", "que", "des"},
    "de": {"der", "die", "ist", "und", "das", "ein", "eine", "in", "zu", "den"},
    "pt": {"o", "a", "é", "e", "de", "um", "uma", "em", "que", "do"},
}

def detect_language(text):
    """Score by stopword hits; return (lang, confidence 0..1)."""
    toks = [t.strip(".,!?").lower() for t in text.split()]
    if not toks:
        return ("unknown", 0.0)
    scores = {lang: sum(t in sw for t in toks) for lang, sw in STOPWORDS.items()}
    best = max(scores, key=scores.get)
    if scores[best] == 0:
        return ("unknown", 0.0)
    return (best, round(scores[best] / len(toks), 3))

def wer(reference: str, hypothesis: str):
    """Word error rate with (substitutions, deletions, insertions)."""
    r, h = reference.lower().split(), hypothesis.lower().split()
    # Levenshtein over words, tracking operation counts on the best path
    import difflib
    sm = difflib.SequenceMatcher(a=r, b=h, autojunk=False)
    subs = dels = ins = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "replace":
            n = min(i2 - i1, j2 - j1); subs += n
            dels += (i2 - i1) - n; ins += (j2 - j1) - n
        elif tag == "delete":
            dels += i2 - i1
        elif tag == "insert":
            ins += j2 - j1
    rate = (subs + dels + ins) / len(r) if r else (0.0 if not h else 1.0)
    return round(rate, 4), (subs, dels, ins)

def route_model(duration_s, lang_conf, needs_best_accuracy, edge_only=False):
    """Pick full vs nano. Nano wins on size/latency; full wins on WER.

    Rule: edge-only or (short clip, confident language, accuracy not
    critical) -> nano; otherwise full. Returns (model, reason, wer).
    """
    if edge_only:
        return ("nano", "edge deployment: 450M fits on device", REPORTED_WER["nano"])
    if needs_best_accuracy:
        return ("full", "best accuracy requested: 4.39% reported WER", REPORTED_WER["full"])
    if duration_s <= 30 and lang_conf >= 0.15:
        return ("nano", "short, language-confident clip: nano WER penalty is small", REPORTED_WER["nano"])
    return ("full", "long or uncertain clip: full model accuracy matters", REPORTED_WER["full"])

def demo():
    raw = [
        Word("Um", 0.00, 0.20, .9), Word("we", 0.25, 0.40), Word("we", 0.41, 0.55),
        Word("need", 0.60, 0.85), Word("the", 0.90, 1.02), Word("report", 1.05, 1.40),
        Word("uh", 1.45, 1.60, .8), Word("by", 1.65, 1.80), Word("Friday", 1.85, 2.20),
        Word("like", 2.25, 2.45, .3), Word("today", 2.50, 2.80),
    ]
    cleaned = clean_transcript(raw)
    print("verbatim :", render(raw))
    print("clean    :", render(cleaned))
    print("gaps after cleaning (s):", gaps(cleaned))
    ref = "we need the report by Friday today"
    print("WER verbatim vs clean reference:", wer(ref, render(raw)))
    print("WER clean    vs clean reference:", wer(ref, render(cleaned)))
    for txt in ["the report is ready and we send it today",
                "el informe está listo y lo enviamos hoy".replace("está","es"),
                "der Bericht ist fertig und wir senden ihn heute".replace("ihn","das")]:
        print("lang:", txt[:28], "->", detect_language(txt))
    print("route 20s confident:", route_model(20, 0.3, False))
    print("route 600s accuracy:", route_model(600, 0.3, True))
    print("route edge:", route_model(600, 0.3, True, edge_only=True))

if __name__ == "__main__":
    demo()
