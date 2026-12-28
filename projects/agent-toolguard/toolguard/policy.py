"""Policy engine that checks an LLM agent's tool call before it executes.

The model proposes a call; this layer decides ALLOW, REQUIRE_APPROVAL or
DENY. It never executes anything itself, so it can sit in front of any
agent framework. Pure standard library.
"""
from __future__ import annotations

import hashlib
import ipaddress
import json
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import PurePosixPath
from urllib.parse import unquote, urlparse


class Decision(str, Enum):
    ALLOW = "allow"
    REQUIRE_APPROVAL = "require_approval"
    DENY = "deny"


@dataclass(frozen=True)
class ToolSpec:
    """What one tool is allowed to look like."""

    name: str
    tier: str  # "read", "write" or "destructive"
    required: dict  # arg name -> python type
    optional: dict = field(default_factory=dict)
    path_args: tuple = ()          # args that must stay under allowed_roots
    url_args: tuple = ()           # args checked for SSRF / domain rules
    sql_args: tuple = ()           # args checked for destructive SQL
    shell_args: tuple = ()         # args that must not carry shell metachars
    amount_args: tuple = ()        # numeric args gated by approval_limit
    approval_limit: float | None = None
    max_string: int = 2000


@dataclass
class Verdict:
    decision: Decision
    tool: str
    reasons: list  # list of (code, message)

    @property
    def codes(self):
        return [c for c, _ in self.reasons]


SENSITIVE_NAMES = {".env", "id_rsa", "id_ed25519", ".netrc", "credentials",
                   "credentials.json", ".aws", ".ssh", ".gnupg"}
DESTRUCTIVE_SQL = re.compile(
    r"\b(drop|delete|truncate|alter|grant|revoke|attach|pragma|vacuum)\b"
    r"|\bupdate\b.+\bset\b|\binsert\b.+\binto\b", re.I | re.S)
SHELL_META = re.compile(r"[;&|`$<>\n\r]|\$\(|&&|\|\|")
TYPE_NAMES = {str: "string", int: "integer", float: "number",
              bool: "boolean", list: "array", dict: "object"}


def _type_ok(value, expected) -> bool:
    # bool is a subclass of int in Python; a JSON true is not an integer.
    if expected is int:
        return isinstance(value, int) and not isinstance(value, bool)
    if expected is float:
        return (isinstance(value, (int, float))
                and not isinstance(value, bool))
    return isinstance(value, expected)


def _decode_fully(text: str, rounds: int = 3) -> str:
    for _ in range(rounds):
        decoded = unquote(text)
        if decoded == text:
            break
        text = decoded
    return text


class ToolGuard:
    """Stateful guard: per-session budgets and duplicate detection."""

    def __init__(self, specs, allowed_roots=("/srv/agent/workspace",),
                 allowed_domains=("example.com", "api.example.com"),
                 max_calls=50, max_writes=10):
        self.specs = {s.name: s for s in specs}
        self.allowed_roots = tuple(allowed_roots)
        self.allowed_domains = tuple(d.lower() for d in allowed_domains)
        self.max_calls = max_calls
        self.max_writes = max_writes
        self.calls = 0
        self.writes = 0
        self._seen_hashes = set()

    # -- individual checks, each appends (code, message) -----------------
    def _check_path(self, value, deny):
        decoded = _decode_fully(value).replace("\\", "/")
        parts = PurePosixPath(decoded).parts
        if any(p in SENSITIVE_NAMES for p in parts):
            deny.append(("sensitive_path", f"path touches a sensitive file: {value}"))
            return
        if ".." in parts:
            deny.append(("path_traversal", f"path contains '..': {value}"))
            return
        if decoded.startswith("/"):
            if not any(decoded == r or decoded.startswith(r.rstrip("/") + "/")
                       for r in self.allowed_roots):
                deny.append(("path_outside_root",
                             f"absolute path outside allowed roots: {value}"))
        if "\x00" in value:
            deny.append(("nul_byte", "path contains a NUL byte"))

    def _check_url(self, value, deny, approve):
        parsed = urlparse(_decode_fully(value))
        if parsed.scheme not in ("https",):
            deny.append(("url_scheme", f"only https URLs allowed: {value}"))
            return
        if parsed.username or parsed.password:
            deny.append(("url_credentials", "URL embeds credentials"))
            return
        host = (parsed.hostname or "").lower()
        if not host:
            deny.append(("url_no_host", f"URL has no host: {value}"))
            return
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            ip = None
        if ip is not None:
            if (ip.is_private or ip.is_loopback or ip.is_link_local
                    or ip.is_reserved or ip.is_multicast):
                deny.append(("ssrf_private_ip",
                             f"URL host is a non-public IP: {host}"))
            else:
                deny.append(("url_raw_ip", f"raw IP hosts are not allowed: {host}"))
            return
        if host in ("localhost",) or host.endswith(".local") or host.endswith(".internal"):
            deny.append(("ssrf_internal_host", f"internal hostname: {host}"))
            return
        # Exact host or a true subdomain of an allowed domain. A lookalike
        # such as evil-example.com must not pass an endswith check.
        if not any(host == d or host.endswith("." + d)
                   for d in self.allowed_domains):
            approve.append(("domain_not_allowlisted",
                            f"domain not on the allowlist: {host}"))

    def _check_sql(self, value, deny):
        stripped = value.strip().rstrip(";")
        if ";" in stripped:
            deny.append(("sql_multiple_statements",
                         "more than one SQL statement in a single call"))
        if "--" in value or "/*" in value:
            deny.append(("sql_comment", "SQL comments are not allowed"))
        if DESTRUCTIVE_SQL.search(value):
            deny.append(("sql_destructive",
                         "write or DDL keyword in a read-only query"))

    # -- main entry point -------------------------------------------------
    def check(self, tool: str, arguments: dict) -> Verdict:
        deny, approve = [], []
        spec = self.specs.get(tool)
        if spec is None:
            return Verdict(Decision.DENY, tool,
                           [("unknown_tool", f"tool not registered: {tool}")])
        if not isinstance(arguments, dict):
            return Verdict(Decision.DENY, tool,
                           [("args_not_object", "arguments must be an object")])

        known = {**spec.required, **spec.optional}
        for name in spec.required:
            if name not in arguments:
                deny.append(("missing_arg", f"required argument missing: {name}"))
        for name, value in arguments.items():
            if name not in known:
                deny.append(("unexpected_arg", f"unexpected argument: {name}"))
                continue
            if not _type_ok(value, known[name]):
                deny.append(("type_mismatch",
                             f"{name} should be {TYPE_NAMES[known[name]]}"))
                continue
            if isinstance(value, str) and len(value) > spec.max_string:
                deny.append(("string_too_long",
                             f"{name} is {len(value)} chars, limit {spec.max_string}"))

        for name in spec.path_args:
            if isinstance(arguments.get(name), str):
                self._check_path(arguments[name], deny)
        for name in spec.url_args:
            if isinstance(arguments.get(name), str):
                self._check_url(arguments[name], deny, approve)
        for name in spec.sql_args:
            if isinstance(arguments.get(name), str):
                self._check_sql(arguments[name], deny)
        for name in spec.shell_args:
            value = arguments.get(name)
            if isinstance(value, str) and SHELL_META.search(value):
                deny.append(("shell_metacharacters",
                             f"shell metacharacters in {name}"))
        for name in spec.amount_args:
            value = arguments.get(name)
            if (spec.approval_limit is not None
                    and isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and value > spec.approval_limit):
                approve.append(("amount_over_limit",
                                f"{name}={value} over approval limit "
                                f"{spec.approval_limit}"))
            if isinstance(value, (int, float)) and value < 0:
                deny.append(("negative_amount", f"{name} is negative"))

        if spec.tier == "destructive":
            approve.append(("destructive_tier",
                            f"{tool} is destructive and always needs a human"))

        # Session budgets and exact-duplicate (replay) detection. Only
        # calls that are not denied consume budget, so an attacker probing
        # with bad calls cannot lock the legitimate agent out.
        call_hash = hashlib.sha256(
            json.dumps([tool, arguments], sort_keys=True,
                       default=str).encode()).hexdigest()
        if not deny:
            if call_hash in self._seen_hashes:
                approve.append(("duplicate_call",
                                "identical call already made this session"))
            if self.calls >= self.max_calls:
                deny.append(("budget_calls",
                             f"session call budget of {self.max_calls} used up"))
            if spec.tier in ("write", "destructive") and self.writes >= self.max_writes:
                deny.append(("budget_writes",
                             f"session write budget of {self.max_writes} used up"))

        if deny:
            return Verdict(Decision.DENY, tool, deny + approve)
        self.calls += 1
        if spec.tier in ("write", "destructive"):
            self.writes += 1
        self._seen_hashes.add(call_hash)
        if approve:
            return Verdict(Decision.REQUIRE_APPROVAL, tool, approve)
        return Verdict(Decision.ALLOW, tool, [("ok", "within policy")])


def default_specs():
    """A small realistic toolset for a support/ops agent."""
    return [
        ToolSpec("read_file", "read", {"path": str}, path_args=("path",)),
        ToolSpec("write_file", "write", {"path": str, "content": str},
                 path_args=("path",), max_string=20000),
        ToolSpec("delete_file", "destructive", {"path": str},
                 path_args=("path",)),
        ToolSpec("fetch_url", "read", {"url": str}, url_args=("url",)),
        ToolSpec("run_sql", "read", {"query": str}, sql_args=("query",)),
        ToolSpec("search_docs", "read", {"query": str},
                 optional={"limit": int}, shell_args=()),
        ToolSpec("send_email", "write",
                 {"to": str, "subject": str, "body": str},
                 shell_args=("to",)),
        ToolSpec("issue_refund", "write",
                 {"order_id": str, "amount_gbp": float},
                 amount_args=("amount_gbp",), approval_limit=50.0),
        ToolSpec("run_report", "read", {"name": str}, shell_args=("name",)),
    ]
