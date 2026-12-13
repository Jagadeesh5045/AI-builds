# Stateless async tools: submit, ticket, poll (2026-12-13)

## What is trending

In the week of 7-13 December 2026, Anthropic made **stateless async tools**
generally available on the Messages API (and in beta in Managed Agents),
according to the Dec 7-13 weekly recaps. The pattern it formalises: a model
turn no longer has to block while a slow custom tool runs. The application
submits the tool call, receives a ticket, and supplies the result later
when it is ready. "Stateless" is the important word: the API keeps no
session, so the ticket the client carries is the whole handle, and any
process holding the ticket can collect the result.

## What this code shows

`async_tools.py` is a standard-library-only miniature of that pattern,
driven by a deterministic virtual clock so every number below is exact
and reproducible:

- **Submit then collect.** Four tools (web search, database query, PDF
  extraction, image tagging) with latencies of 8, 5, 12 and 3 ticks are
  submitted up front and collected in *completion* order (image, db,
  search, pdf), not submission order.
- **The concurrency win, measured.** Total elapsed time is 12 ticks, the
  slowest single tool, against 28 ticks for a blocking one-at-a-time
  caller running the same four calls.
- **Idempotent submission.** A retry with the same idempotency key returns
  the same ticket and the tool executes once, not twice.
- **Timeouts are a state, not a crash.** Polling a 12-tick tool with a
  4-tick timeout marks the ticket `expired` with no result.
- **Statelessness, demonstrated.** A finished ticket is serialised to JSON
  and restored in a fresh object; id, status and result survive, which is
  all a new process needs to carry on.

## Run it

```bash
python3 async_tools.py     # demo output
python3 -m pytest test_async_tools.py   # 7 tests (or any test runner)
```

## Honest limits

The virtual clock makes latencies exact but unreal: real tools fail,
return partial results, and finish at unpredictable times, and a real
gateway needs authentication, ticket expiry policies and result storage.
What transfers is the shape: submit everything, carry tickets, collect in
completion order, and make retries safe with idempotency keys.
