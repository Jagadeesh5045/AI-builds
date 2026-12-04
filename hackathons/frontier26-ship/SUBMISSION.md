# FRONTIER//26 submission pack (prepared, not yet submitted)

Event: FRONTIER//26, LovHack, on Devpost. Track: **SHIP (Buildathon)**.
Deadline: **11 December 2026, AoE**, which is 12:00 midday London time on 12 December 2026.
Status on 4 December 2026: project built and tested locally. Registration and submission are Jagadeeswara's steps (below), because Devpost sign-in and the submission attestation are his to make.

## His steps, in order

1. Go to https://frontier26.devpost.com/ and sign in to Devpost (Google sign-in is offered, which matches his preference), then click Join Hackathon and choose the SHIP track.
2. Publish this project folder as a public GitHub repository under his account (github.com/Jagadeesh5045), for example named `citecheck`, and note the repository URL.
3. On the Devpost project submission form, paste the fields below, add the repository URL, and record a short demo video or screenshots of `python -m citecheck demo` output (the event asks SHIP entries for a demo video or screenshots and an accessible prototype or demo link; the repository plus its README run instructions cover the prototype).
4. Review everything and press Submit himself before the deadline. The submission includes agreeing to the event rules, which is an attestation only he can make.

## Fields to paste

**Project name:** CiteCheck

**Tagline:** Claim-by-claim citation checking for RAG answers: supported, weak, or unsupported.

**Track:** SHIP

**Problem statement:**
RAG systems are judged on retrieval quality and fluency, but readers are hurt by a quieter failure: answer sentences that no retrieved source supports, and citations that point at passages saying something else. Today that is usually checked by eye, or not at all.

**Proposed solution:**
CiteCheck scores every sentence-length claim in an answer against the source chunks, using TF-IDF cosine similarity weighted by claim-term coverage, and reports a verdict per claim (supported, weak, unsupported) plus a flag when a citation points at a chunk that does not support its claim. It runs offline, has no dependencies, and can be dropped into an evaluation pipeline or used by hand before an answer is published.

**Key features and intended impact:**
- Per-claim verdicts with the best-matching source and score, so a human reviewer sees exactly which sentence to distrust.
- Citation mismatch detection: the cited chunk is scored separately from the best chunk.
- Zero dependencies (Python standard library), one command demo, and a test suite that pins the behaviour, including the failure mode that plain cosine similarity gets wrong.
- Intended users: anyone shipping or evaluating RAG assistants, support bots, or research tools who needs a cheap first-pass grounding check before human review.

**Team information:** Solo entry. Jagadeeswara Rao Padala (Birmingham, UK), MSc Artificial Intelligence, Aston University.

**Tools and technologies:** Python 3.12 (standard library only), unittest. AI assistance disclosure: built with Anthropic's Muse under the entrant's direction; demo data is original synthetic text; no third-party datasets, APIs or components.

**Repository link:** https://github.com/Jagadeesh5045/AI-builds/tree/main/hackathons/frontier26-ship

**Demo:** Run `python -m citecheck demo` for the labelled demonstration (8 of 8 claims classified as labelled on the bundled synthetic data), and `python -m unittest discover -s tests` for the 10-test suite, all passing. Full details, including limitations, are in the repository README.
