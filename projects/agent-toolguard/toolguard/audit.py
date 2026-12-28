"""Append-only audit log with a SHA-256 hash chain.

Every verdict is recorded. Each record carries the hash of the previous
one, so editing or deleting an earlier line breaks verification. This is
tamper-evidence, not tamper-proofing: a writer with file access can
rewrite the whole chain, which is why real deployments ship the log
elsewhere. The chain still catches quiet edits and truncation.
"""
from __future__ import annotations

import hashlib
import json
import time


def _record_hash(record: dict) -> str:
    payload = json.dumps(record, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


class AuditLog:
    def __init__(self, path=None):
        self.path = path
        self.records = []
        self._prev = "GENESIS"

    def append(self, verdict, arguments: dict) -> dict:
        record = {
            "ts": round(time.time(), 3),
            "tool": verdict.tool,
            "decision": verdict.decision.value,
            "codes": verdict.codes,
            # Hash the arguments rather than storing them raw: tool calls
            # can carry personal data that does not belong in a log.
            "args_sha256": hashlib.sha256(
                json.dumps(arguments, sort_keys=True,
                           default=str).encode()).hexdigest(),
            "prev": self._prev,
        }
        record["hash"] = _record_hash(record)
        self._prev = record["hash"]
        self.records.append(record)
        if self.path:
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
        return record


def verify_chain(records) -> tuple[bool, int | None]:
    """Return (ok, index_of_first_broken_record_or_None)."""
    prev = "GENESIS"
    for i, record in enumerate(records):
        if record.get("prev") != prev:
            return False, i
        body = {k: v for k, v in record.items() if k != "hash"}
        if _record_hash(body) != record.get("hash"):
            return False, i
        prev = record["hash"]
    return True, None
