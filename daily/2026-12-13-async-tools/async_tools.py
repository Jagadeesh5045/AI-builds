"""Stateless async tool gateway miniature.

Trending context (Dec 2026): Anthropic made stateless async tools generally
available on the Messages API. The pattern: instead of blocking a turn while
a slow custom tool runs, the app submits the call, receives a ticket, and
answers later when the result is ready. The server keeps no session state;
the ticket the client carries is the whole handle.

This module simulates that pattern with a deterministic virtual clock (no
real sleeping): tools declare a latency in ticks, submissions return ticket
ids, and a poll loop advances time, collecting results in completion order.
It also shows the two failure modes that matter in production: timeouts
(the caller gives up, the ticket is marked expired) and duplicate
submissions (an idempotency key makes a retry return the same ticket
instead of running the tool twice).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field


def _ticket_id(idempotency_key: str) -> str:
    return "ticket_" + hashlib.sha256(idempotency_key.encode()).hexdigest()[:12]


@dataclass
class ToolSpec:
    name: str
    latency_ticks: int          # simulated run time
    func: callable              # the actual (instant) computation


@dataclass
class Ticket:
    ticket_id: str
    tool: str
    submitted_at: int
    ready_at: int
    status: str = "pending"     # pending | ready | expired
    result: object = None


class AsyncToolGateway:
    """Stateless gateway: all state lives in the tickets the client holds.

    The gateway object here plays the role of the API surface; the point of
    the demo is that a caller needs nothing but the ticket id to collect a
    result, and a serialised ticket (to_dict/from_dict) is enough to resume
    polling in a brand new process.
    """

    def __init__(self, tools: dict[str, ToolSpec]):
        self.tools = tools
        self.now = 0
        self._tickets: dict[str, Ticket] = {}
        self.executions = 0     # real tool runs, for duplicate detection

    def submit(self, tool: str, payload, idempotency_key: str) -> Ticket:
        tid = _ticket_id(idempotency_key)
        if tid in self._tickets:
            return self._tickets[tid]          # retry: same ticket, no re-run
        spec = self.tools[tool]
        ticket = Ticket(tid, tool, self.now, self.now + spec.latency_ticks)
        self._tickets[tid] = ticket
        return ticket

    def poll(self, ticket: Ticket, timeout_ticks: int) -> Ticket:
        """Advance the clock until this ticket is ready or the timeout hits."""
        deadline = self.now + timeout_ticks
        while ticket.status == "pending":
            if self.now >= ticket.ready_at:
                spec = self.tools[ticket.tool]
                ticket.result = spec.func()
                ticket.status = "ready"
                self.executions += 1
            elif self.now >= deadline:
                ticket.status = "expired"
            else:
                self.now += 1
        return ticket

    def run_all(self, calls: list[tuple[str, object, str]],
                timeout_ticks: int = 100) -> list[Ticket]:
        """Submit everything first, then collect in completion order.

        This is the win over a synchronous loop: total elapsed ticks equal
        the slowest tool, not the sum of all tools.
        """
        tickets = [self.submit(t, p, k) for (t, p, k) in calls]
        pending = list(tickets)
        while pending:
            nxt = min(pending, key=lambda tk: tk.ready_at)
            self.poll(nxt, timeout_ticks)
            pending.remove(nxt)
        return sorted(tickets, key=lambda tk: tk.ready_at)


def ticket_to_dict(ticket: Ticket) -> dict:
    return {"ticket_id": ticket.ticket_id, "tool": ticket.tool,
            "submitted_at": ticket.submitted_at, "ready_at": ticket.ready_at,
            "status": ticket.status, "result": ticket.result}


def ticket_from_dict(d: dict) -> Ticket:
    t = Ticket(d["ticket_id"], d["tool"], d["submitted_at"], d["ready_at"])
    t.status, t.result = d["status"], d["result"]
    return t


def sync_baseline(latencies: list[int]) -> int:
    """Ticks a blocking, one-at-a-time caller would spend."""
    return sum(latencies)


def build_demo_gateway() -> AsyncToolGateway:
    tools = {
        "web_search": ToolSpec("web_search", 8, lambda: "3 results"),
        "db_query": ToolSpec("db_query", 5, lambda: "42 rows"),
        "pdf_extract": ToolSpec("pdf_extract", 12, lambda: "1,204 words"),
        "image_tag": ToolSpec("image_tag", 3, lambda: "cat, indoor"),
    }
    return AsyncToolGateway(tools)


def main() -> None:
    gw = build_demo_gateway()
    calls = [("web_search", None, "job-1-search"),
             ("db_query", None, "job-1-db"),
             ("pdf_extract", None, "job-1-pdf"),
             ("image_tag", None, "job-1-img")]
    done = gw.run_all(calls)
    print("Async collection order (completion order, not submission order):")
    for t in done:
        print(f"  {t.ticket_id}  {t.tool:<12} ready at tick {t.ready_at:>2}  -> {t.result}")
    lat = [gw.tools[name].latency_ticks for name, _, _ in calls]
    print(f"Elapsed ticks async: {gw.now}   sync baseline: {sync_baseline(lat)}")
    print(f"Tool executions: {gw.executions} (4 calls, 0 duplicates)")
    blob = json.dumps(ticket_to_dict(done[0]))
    restored = ticket_from_dict(json.loads(blob))
    print(f"Stateless check: ticket serialised and restored -> {restored.ticket_id} "
          f"status={restored.status} result={restored.result!r}")


if __name__ == "__main__":
    main()
