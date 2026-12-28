# agent-toolguard

A policy check that sits between an LLM agent and its tools. The model
proposes a tool call, this layer decides **allow**, **require approval**
or **deny** before anything executes, and every verdict lands in a
tamper-evident audit log. Pure Python standard library, no dependencies.

## The problem

An agent with tools is only as safe as the worst tool call it can be
talked into making. Prompt injection in a retrieved document, a confused
model, or a plain bug can turn `read_file` into reading `.env`,
`fetch_url` into a request to the cloud metadata endpoint
(`169.254.169.254`), or `issue_refund` into a £240 refund nobody approved.
Asking the model nicely in the system prompt is not a control. The check
has to run in code, on every call, with the arguments in hand.

## Real-world use case

A support or operations agent that can read reports, search docs, query a
database, send email and issue refunds. Routine work flows through
untouched. A refund over £50, a file deletion, or a fetch to a domain
nobody allowlisted stops for a human. Traversal, SSRF targets, destructive
SQL and shell injection are denied outright, with a machine-readable
reason code the agent (and the audit log) can act on.

## How it works

Each tool is registered with a `ToolSpec`: its risk tier
(read / write / destructive), its argument schema, and which arguments
are paths, URLs, SQL, shell-adjacent strings or money. `ToolGuard.check`
then runs, in order:

1. **Schema**: unknown tools, missing or unexpected arguments, wrong
   types (a JSON `true` is not an integer), oversized strings.
2. **Paths**: percent-decoding is applied repeatedly first, so
   `%2e%2e%2f` and double-encoded `%252e%252e%252f` traversal are caught,
   along with Windows backslash traversal, sensitive files (`.env`,
   `id_rsa`, `.ssh`, ...) and absolute paths outside the allowed roots.
3. **URLs**: https only, no embedded credentials, raw IPs refused,
   private / loopback / link-local / reserved addresses denied as SSRF,
   internal hostnames denied, and domains checked against an allowlist
   with true-subdomain matching, so `evil-example.com` does not pass as
   `example.com`. Off-allowlist domains need approval rather than a hard
   deny, because agents do sometimes need a new legitimate source.
4. **SQL**: read-only enforcement. Destructive keywords, stacked
   statements and comment smuggling are denied.
5. **Shell and headers**: metacharacters and newlines in shell-adjacent
   arguments (report names, email recipients) are denied.
6. **Money and tier**: amounts over the approval limit and every
   destructive-tier call route to a human. Negative amounts are denied.
7. **Session state**: per-session call and write budgets, plus exact
   duplicate detection, so a looping agent cannot refund the same order
   twice or burn through writes. Denied calls do not consume budget, so
   probing with bad calls cannot lock the legitimate agent out.

Every verdict is appended to an audit log where each record carries the
SHA-256 hash of the previous one. Editing or deleting an earlier record
breaks verification at that index. Arguments are stored as a hash, not
raw, because tool calls can carry personal data.

## Results

Labelled evaluation suite of 43 cases (12 benign, 4 approval, 27 attacks
and malformed calls), with expected verdicts written as policy intent
before running the guard:

```text
cases:              43
accuracy:           100.0%
benign allowed:     100.0% (0 false positives)
attacks denied:     100.0%
approvals routed:   100.0%
deny precision:     100.0%
mean latency:       0.028 ms
p95 latency:        0.085 ms
audit chain intact: True
```

14 unit tests cover the traversal variants, SSRF targets, lookalike
domains, schema strictness, the amount gate, budgets, duplicate
detection and audit-chain tamper detection.

## Run it

```bash
python main.py          # the 43-case evaluation report
python main.py --demo   # one short session through the guard, with audit
python -m pytest tests  # if pytest is available
```

No installs needed: Python 3.10+ standard library only.

## Use it in your own agent

```python
from toolguard import ToolGuard, ToolSpec, Decision

guard = ToolGuard(
    specs=[
        ToolSpec("read_file", "read", {"path": str}, path_args=("path",)),
        ToolSpec("issue_refund", "write",
                 {"order_id": str, "amount_gbp": float},
                 amount_args=("amount_gbp",), approval_limit=50.0),
    ],
    allowed_roots=("/srv/agent/workspace",),
    allowed_domains=("example.com",),
)

verdict = guard.check("issue_refund",
                      {"order_id": "ORD-1044", "amount_gbp": 240.0})
if verdict.decision is Decision.ALLOW:
    ...  # execute the tool
elif verdict.decision is Decision.REQUIRE_APPROVAL:
    ...  # ask a human, showing verdict.reasons
else:
    ...  # deny, return verdict.codes to the model
```

## Honest limits

- This is one layer, not the whole defence. It does not resolve DNS, so
  a public hostname that resolves to a private address (DNS rebinding)
  needs a check at fetch time in the HTTP client as well.
- Path checks are lexical. A symlink inside the allowed root pointing
  outside it needs `os.path.realpath` resolution at open time.
- The SQL check is keyword-based, not a parser. It is a safety net in
  front of a read-only database user, not a replacement for one.
- The audit hash chain is tamper-evident, not tamper-proof. Ship the log
  somewhere the agent cannot rewrite.
- The evaluation cases are hand-written policy intent, so 100% means
  "the code does what the policy says on these cases", not "no attack
  exists that gets through". New attack shapes belong in `cases.py` as
  they are found.

## Tech stack

Python 3.10+ standard library only (`ipaddress`, `urllib.parse`,
`hashlib`, `dataclasses`, `re`). Tests are plain functions runnable under
pytest or any test runner.
