# Transcribe modes in miniature: verbatim vs clean, timestamps, language ID, full vs nano

Trending: on 7 December 2026 Cohere released Transcribe 2 (2B) and
Transcribe 2 Nano (450M) as open weights under Apache 2.0: speech
recognition for 14 languages with word-level timestamps, automatic
language detection, and a choice of verbatim or clean output. Cohere
reports (vendor figures, not measured here) a 4.39% average word error
rate for Transcribe 2 and 5.22% for Nano on the Open ASR Leaderboard
English sets, with Transcribe 2 leading that leaderboard's open models
in both the English and multilingual categories.

## What this code shows

`transcribe_modes.py` is a stdlib-only toy that works on an already
transcribed word stream (no audio, no neural network), because the
interesting engineering sits around the model:

- **Verbatim vs clean is a real transformation, not a flag.** Clean
  mode drops fillers (um, uh), immediate stutter repeats, and a
  low-confidence standalone "like" marked as a filler, while a
  confident "like" in "I like tea" survives. On the demo sentence,
  WER against a clean reference falls from over 0.30 (verbatim) to
  0.0000 (clean).
- **Timestamps must survive cleaning.** Surviving words keep their
  exact start and end times, so the cleaned transcript still aligns
  to the audio, and the gaps left by removed fillers show up as
  measurable silence between words.
- **Cheap language ID.** A stopword scorer over five languages
  returns a language plus a confidence share; text with no stopword
  hits is honestly reported as unknown rather than guessed.
- **Full vs nano is a routing decision.** Nano (450M) suits edge
  deployment and short, language-confident clips; the full 2B model
  is routed when best accuracy is requested or a clip is long or
  language-uncertain. The reported WER gap (4.39% vs 5.22%) is the
  price written into the routing rule.

## Run it

```
python3 transcribe_modes.py
python3 -m pytest test_transcribe_modes.py -q   # or run each test_* manually
```

## Honest limits

Filler detection in real ASR uses acoustics and context, not a word
list; "like" is genuinely ambiguous, which is why this toy only drops
it when it is explicitly marked low-confidence. The language scorer
covers five languages with short stopword lists, not Cohere's 14.
The WER figures quoted are Cohere's reported leaderboard numbers;
the only WER measured here is the toy's, on synthetic transcripts.
