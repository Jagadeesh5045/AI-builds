# CiteCheck

**Check that a RAG answer's claims are actually supported by the sources it cites.**

Retrieval-augmented generation systems are usually evaluated on whether they retrieve the right passages and sound fluent. The failure that matters to a reader is quieter: an answer sentence that no retrieved source supports, or a citation that points at a passage saying something else. CiteCheck is a small, dependency-free tool that scores every claim in an answer against the source chunks and reports, claim by claim, what is supported, what is weak, and what is unsupported.

Built for the FRONTIER//26 SHIP buildathon track (LovHack, Devpost, 4 to 11 December 2026).

## What it does

- Splits an answer into sentence-length claims.
- Extracts inline citations such as `[2]` and checks them separately.
- Scores each claim against every source chunk using TF-IDF cosine similarity weighted by claim-term coverage (the share of the claim's content terms that appear in the chunk), so one shared domain word cannot pass as evidence.
- Verdicts per claim: `supported`, `weak`, or `unsupported`, plus a `citation_mismatch` flag when the cited chunk does not support the claim but another chunk clearly does.

## Run it

Python 3.10 or newer, no third-party packages.

```bash
python -m citecheck demo                      # bundled labelled demo
python -m citecheck check answer.txt sources.json
python -m unittest discover -s tests          # test suite
```

`sources.json` is a JSON list of source chunk strings. The answer is a plain text file; cite sources inline as `[1]`, `[2]`, matching the list order.

## Results

Measured on this machine (Python 3.12.3) on 4 December 2026:

- Test suite: 10 tests, all passing, covering tokenisation, sentence splitting, citation extraction, scoring, verdicts, mismatch detection and the demo dataset.
- Bundled demo: 8 labelled claims (6 supported, 2 fabricated) across 2 sample answers over 6 source chunks. CiteCheck classified **8 of 8** as labelled (tp=6, tn=2, fp=0, fn=0). Supported claims scored 0.60 to 0.85; the two fabricated claims scored 0.043 and 0.058.

An earlier version using cosine similarity alone misclassified both fabricated claims (0.217 and 0.348) because each shared a common domain word with a source. The coverage weighting described above was added to fix exactly that failure, and the demo and tests now pin the corrected behaviour.

## Limitations, stated plainly

- The method is lexical. It cannot judge paraphrases that share few words with a source, negation, numbers restated in different formats, or claims that need reasoning across several chunks. It is a first-pass tripwire, not a proof of truth.
- The demo data is synthetic and tiny, written for this project to show the mechanics. Real-world accuracy would need a labelled corpus and threshold tuning.
- Verdict thresholds (0.30 supported, 0.15 weak) are defaults chosen for the demo, not universal constants.

## Provenance and disclosure

CiteCheck was written during the FRONTIER//26 challenge window as a new, standalone codebase. It grows out of the author's earlier dissertation and open-source work on evaluating a code RAG assistant (Code Sage AI) and on citation checking in RAG evaluation, but no code was copied from those projects; the FRONTIER//26 rules allow previously developed projects as a starting point only where new work is identified, and here the code, tests and demo data are the new work.

Disclosure, as the FRONTIER//26 rules require: this project was built with AI assistance (Anthropic's Muse) working under the entrant's direction for design decisions, implementation and documentation. No third-party datasets, APIs or open-source components are used; the implementation is Python standard library only, and the demo data is original synthetic text written for this project.

## Licence

MIT. See LICENSE.
