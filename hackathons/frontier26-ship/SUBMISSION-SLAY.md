# SLAY HACKS 2026 submission pack (prepared, not yet submitted)

Event: SLAY HACKS 2026, global AI hackathon on Devpost, $5,000 in prizes.
Deadline: **7 December 2026** (final project submission deadline as stated on the official page; the page directs entrants to the date, time and timezone shown on the Devpost event page).
Status on 4 December 2026: the CiteCheck build in this folder is complete and tested. Whether to enter the same project here as well as FRONTIER//26 is a choice to confirm: neither event's published rules, as fetched on 4 December 2026, bar entering a project in the other event, and SLAY HACKS issues official digital certificates to all registered participants.

## His steps

1. Sign in to Devpost at https://slayy-hacks.devpost.com/ (Google sign-in is offered) and register for SLAY HACKS 2026.
2. Publish this project as a public GitHub repository (the same repository can serve both entries) and note the URL.
3. Create the project submission using the fields below, add screenshots of the demo output, and press Submit himself before 7 December 2026.

## Fields to paste (SLAY HACKS format)

**Project name:** CiteCheck

**Overview:** CiteCheck verifies, claim by claim, whether the sentences in a retrieval-augmented generation (RAG) answer are supported by the sources the answer cites, and flags citations that point at the wrong passage.

**Problem and solution:** RAG assistants can state things their retrieved sources never said, and attach citations that do not back the claim. CiteCheck splits an answer into claims, scores each claim against every source chunk with TF-IDF cosine similarity weighted by claim-term coverage, and reports supported, weak or unsupported per claim, plus a citation mismatch flag. It is aimed at developers and evaluators of RAG systems, support bots and research assistants.

**AI implementation:** The tool itself is deterministic text analysis (TF-IDF and coverage weighting) rather than a hosted model, chosen so it runs offline and its verdicts are reproducible. AI assistance disclosure: the project was built with Anthropic's Muse under the entrant's direction. No external AI models, APIs or datasets are used at runtime; the demo data is original synthetic text.

**Working demo:** The repository README gives one-command run instructions: `python -m citecheck demo` prints per-claim verdicts on a labelled synthetic example (8 of 8 claims classified as labelled), and the 10-test unittest suite passes.

**Screenshots:** TO ADD: terminal screenshots of the demo and test runs.

**Source code:** https://github.com/Jagadeesh5045/AI-builds/tree/main/hackathons/frontier26-ship

**Demonstration video:** Optional per the event page (recommended, 2 to 4 minutes): a screen recording of the demo run with narration is his to record.
