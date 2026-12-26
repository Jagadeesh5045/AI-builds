"""Dual-index triplet retrieval miniature.

Inspired by Noh et al., "GraphRAG Without a Graph Database: Dual-Index
Triplet Retrieval on a Standard Search Engine" (arXiv:2612.40121,
24 Dec 2026). The paper asks whether LLM-extracted (subject, relation,
object) triplets can live as a second index inside an ordinary text
search engine instead of a graph database, and reports that the delivery
form matters: inlining the same verbalised triplets into document bodies
lowered retrieval below the text-only baseline on their industrial
corpus, while indexing them separately raised recall@10.

This miniature isolates that one variable with a from-scratch BM25
implementation and a small synthetic support corpus:

  text-only   BM25 over document bodies
  inline      BM25 over body + every verbalised triplet appended
  dual        BM25 over bodies and a separate BM25 over individual
              triplet records, fused with reciprocal rank fusion;
              a triplet hit maps back to its parent document

Inline and dual index exactly the same tokens. Only the partitioning
differs, which is the point: a short triplet record is not diluted by
the length of its parent document, and unrelated triplets from the same
document do not compete inside one long body.

Caveats, stated plainly: the corpus and triplets are synthetic and
hand-written (no LLM extraction), relation queries are written against
the triplet vocabulary, and BM25 stands in for the paper's hybrid
BM25 + dense + reranker pipeline. At this small scale inlining still
helps over text-only, so the paper's inline harm is not reproduced;
what is reproduced is that partitioning the same tokens into a second
index does at least as well, keeps the body index untouched, and can
name the exact triplet that lifted a document. Numbers here show the
mechanism, not an estimate of the paper's effect size.

Standard library only. Run:  python3 dual_index_triplet_rag.py
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

STOPWORDS = {
    "a", "an", "the", "is", "are", "can", "do", "does", "how", "what",
    "which", "when", "where", "who", "i", "we", "you", "my", "our",
    "to", "of", "for", "in", "on", "with", "and", "or", "if", "it",
    "this", "that", "be", "am", "me", "us", "your",
}


def tokenise(text: str) -> list[str]:
    """Lowercase alphanumeric tokens, stopwords removed."""
    return [t for t in re.findall(r"[a-z0-9]+", text.lower())
            if t not in STOPWORDS]


# ---------------------------------------------------------------- BM25

class BM25Index:
    """Okapi BM25 over a fixed list of (record_id, text) records."""

    def __init__(self, records: list[tuple[str, str]],
                 k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.ids = [rid for rid, _ in records]
        self.docs = [tokenise(text) for _, text in records]
        self.lengths = [len(d) for d in self.docs]
        self.avg_len = sum(self.lengths) / max(len(self.docs), 1)
        self.total_tokens = sum(self.lengths)
        self.tf = [Counter(d) for d in self.docs]
        df: Counter[str] = Counter()
        for doc in self.docs:
            df.update(set(doc))
        n = len(self.docs)
        # Robertson idf, floored at a small positive value so a term in
        # every record still contributes a little rather than going
        # negative.
        self.idf = {
            term: max(math.log(1 + (n - count + 0.5) / (count + 0.5)), 0.01)
            for term, count in df.items()
        }

    def scores(self, query: str) -> dict[str, float]:
        terms = tokenise(query)
        out: dict[str, float] = {}
        for rid, tf, length in zip(self.ids, self.tf, self.lengths):
            norm = 1 - self.b + self.b * (length / self.avg_len
                                           if self.avg_len else 1.0)
            score = 0.0
            for term in terms:
                freq = tf.get(term, 0)
                if freq:
                    score += self.idf.get(term, 0.0) * (
                        freq * (self.k1 + 1) / (freq + self.k1 * norm))
            out[rid] = score
        return out

    def ranking(self, query: str) -> list[str]:
        """Record ids best-first; ties broken by id for determinism."""
        scored = self.scores(query)
        return sorted(scored, key=lambda rid: (-scored[rid], rid))


# ---------------------------------------------------------------- corpus

@dataclass
class Document:
    doc_id: str
    title: str
    body: str
    triplets: list[tuple[str, str, str]] = field(default_factory=list)


def verbalise(triplet: tuple[str, str, str]) -> str:
    subject, relation, obj = triplet
    return f"{subject} {relation.replace('_', ' ')} {obj}"


# Synthetic support corpus. Bodies deliberately paraphrase (pronouns,
# synonyms, no canonical product terms in several cases) while triplets
# carry the canonical relation vocabulary a user query tends to use.
# Every document also carries several routine triplets, so inlining
# appends a lot of unrelated relation text to each body.
CORPUS: list[Document] = [
    Document(
        "enterprise-security", "Signing in through your company directory",
        "Larger organisations can connect their own identity provider so "
        "staff authenticate through the company directory instead of a "
        "separate password. Administrators enforce the policy for every "
        "member and can require a second factor at sign in. Sessions "
        "follow the directory policy, and deprovisioned staff lose access "
        "when their directory account is disabled.",
        [("enterprise plan", "supports", "SAML single sign-on"),
         ("enterprise plan", "supports", "SCIM user provisioning"),
         ("administrators", "can enforce", "two factor authentication"),
         ("enterprise plan", "includes", "audit log export"),
         ("enterprise plan", "includes", "custom data retention"),
         ("support", "offers", "named account manager")],
    ),
    Document(
        "password-reset", "Forgot your password",
        "If you cannot sign in, request a reset link from the login page. "
        "The link expires after one hour and can be used once. Accounts "
        "managed through a company directory must reset credentials with "
        "their own IT team instead. Repeated failed attempts lock the "
        "account for thirty minutes.",
        [("reset link", "expires after", "one hour"),
         ("failed attempts", "trigger", "account lockout"),
         ("users", "can request", "password reset email"),
         ("support", "cannot reveal", "account passwords"),
         ("login page", "offers", "magic link sign in")],
    ),
    Document(
        "billing-seats", "How seats are counted",
        "You are charged for each active member of the workspace. Guests "
        "who only view shared pages are free. Removing a member frees the "
        "seat at the next renewal, and mid cycle additions are prorated. "
        "Invoices list the seat count for the period.",
        [("workspace", "charges per", "active member seat"),
         ("guests", "are", "free viewers"),
         ("removed members", "free", "seat at renewal"),
         ("mid cycle additions", "are", "prorated"),
         ("invoices", "list", "seat count")],
    ),
    Document(
        "refund-policy", "Cancelling and refunds",
        "Cancelling stops the next renewal and access continues until "
        "the end of the paid period. Annual subscriptions cancelled "
        "inside the first month are returned in full to the original "
        "payment method. Monthly plans are not returned part way "
        "through a cycle.",
        [("annual plan", "offers", "thirty day money back refund"),
         ("cancellation", "stops", "next renewal"),
         ("refund", "returns to", "original payment method"),
         ("monthly plan", "excludes", "partial cycle refund"),
         ("access", "continues until", "period end")],
    ),
    Document(
        "data-export", "Taking your data with you",
        "Workspace owners can download everything as an archive of "
        "structured files. The archive is prepared in the background and "
        "a download link is emailed when it is ready. Attachments are "
        "included in their original format, and the link stays valid "
        "for seven days.",
        [("workspace owner", "can export", "full data archive"),
         ("export archive", "includes", "original attachments"),
         ("download link", "expires after", "seven days"),
         ("export", "runs in", "background job"),
         ("admins", "receive", "export completion email")],
    ),
    Document(
        "api-limits", "Building on the API",
        "Programmatic access uses personal tokens created in settings. "
        "Requests are throttled per token, and responses include headers "
        "showing the remaining allowance. When throttled, wait for the "
        "window to reset rather than retrying immediately. Webhooks "
        "notify your server when records change.",
        [("api", "rate limit", "600 requests per minute"),
         ("api", "authenticates with", "personal access token"),
         ("webhooks", "notify on", "record changes"),
         ("rate limit headers", "show", "remaining allowance"),
         ("api", "supports", "cursor pagination")],
    ),
    Document(
        "offline-mobile", "Working without a connection",
        "The phone app keeps recent pages on the device so they open on "
        "a train or plane. Edits made while disconnected are queued and "
        "sent when the connection returns. Conflicts keep both versions "
        "and ask you to choose. Attachments download on demand to save "
        "storage.",
        [("mobile app", "supports", "offline editing"),
         ("offline edits", "sync on", "reconnect"),
         ("sync conflicts", "keep", "both versions"),
         ("mobile app", "downloads", "attachments on demand"),
         ("mobile app", "supports", "push notifications")],
    ),
    Document(
        "guest-access", "Sharing with people outside the team",
        "You can invite outsiders to a single project without giving "
        "them the whole workspace. They see only what you shared, and "
        "you can revoke access at any time. Links can be set to view "
        "only or to allow comments.",
        [("guests", "access", "single shared project"),
         ("owners", "can revoke", "guest access"),
         ("share links", "support", "view only mode"),
         ("share links", "support", "comment permission"),
         ("guests", "cannot see", "workspace members list")],
    ),
    Document(
        "retention-trash", "Deleted items and recovery",
        "Removed pages sit in a holding area before they are gone for "
        "good. Owners can bring items back during that window, after "
        "which they are permanently erased from storage and backups "
        "rotate out on their own schedule.",
        [("deleted items", "recoverable for", "thirty days"),
         ("trash", "permanently erases after", "retention window"),
         ("owners", "can restore", "deleted pages"),
         ("backups", "rotate on", "weekly schedule"),
         ("enterprise plan", "includes", "custom data retention")],
    ),
    Document(
        "integrations", "Connecting other tools",
        "Popular chat and calendar tools connect in a few clicks from "
        "the directory. Notifications can be routed to a channel, and "
        "meetings can create a page automatically. Custom connections "
        "use the same tokens as the API.",
        [("integrations", "include", "Slack notifications"),
         ("integrations", "include", "Google Calendar sync"),
         ("custom integrations", "use", "api tokens"),
         ("meetings", "can create", "automatic pages"),
         ("notifications", "route to", "chat channel")],
    ),
    Document(
        "uptime-status", "Reliability and status",
        "Current service health is published on a public page with "
        "incident history. Planned maintenance is announced in advance "
        "and scheduled outside peak hours. Enterprise agreements add "
        "service credits when monthly availability falls short.",
        [("enterprise plan", "includes", "99.9 percent uptime SLA"),
         ("status page", "publishes", "incident history"),
         ("maintenance", "announced", "in advance"),
         ("sla breach", "grants", "service credits"),
         ("support", "offers", "priority incident response")],
    ),
    Document(
        "import-migration", "Moving from another tool",
        "Bringing existing content across is handled by an importer "
        "that maps folders and permissions. Large moves run overnight "
        "and produce a report of anything that could not be matched. "
        "A trial import into a sandbox workspace is recommended first.",
        [("importer", "migrates", "folders and permissions"),
         ("large imports", "run", "overnight"),
         ("import report", "lists", "unmatched items"),
         ("sandbox workspace", "supports", "trial import"),
         ("support", "offers", "migration assistance")],
    ),
    Document(
        "search-permissions", "Why search cannot see a page",
        "Results only include material you are allowed to open. If a "
        "colleague shares a link you cannot open, ask them to check the "
        "sharing settings. Private projects stay hidden from everyone "
        "else, including administrators of other projects.",
        [("search results", "respect", "page permissions"),
         ("private projects", "hidden from", "non members"),
         ("sharing settings", "control", "page visibility"),
         ("administrators", "cannot bypass", "private project access"),
         ("search", "indexes", "attachment text")],
    ),
    Document(
        "version-history", "Seeing earlier drafts",
        "Every save keeps a snapshot, so you can compare or roll back "
        "to how a page looked before. Snapshots are grouped by day for "
        "older material. Restoring creates a new version rather than "
        "erasing the current one.",
        [("version history", "keeps", "every save snapshot"),
         ("restore", "creates", "new version"),
         ("free plan", "retains", "seven days version history"),
         ("paid plans", "retain", "unlimited version history"),
         ("snapshots", "group by", "day")],
    ),
    Document(
        "support-hours", "Getting help from a human",
        "The help desk answers on business days, and urgent outages "
        "are escalated around the clock for larger customers. Median "
        "first response is a few hours. Chat is available inside the "
        "app during working hours.",
        [("support", "answers on", "business days"),
         ("enterprise plan", "includes", "24 7 urgent support"),
         ("support chat", "available during", "working hours"),
         ("median first response", "is", "four hours"),
         ("urgent outages", "escalate", "around the clock")],
    ),
    Document(
        "data-residency", "Where your data lives",
        "Workspaces are hosted in the region chosen at creation, and "
        "content does not move between regions afterwards. Backups stay "
        "inside the same region. Larger customers can pin hosting to a "
        "specific country.",
        [("enterprise plan", "supports", "EU data residency"),
         ("workspace region", "fixed at", "creation"),
         ("backups", "stay within", "hosting region"),
         ("data residency", "pins", "hosting country"),
         ("support", "offers", "region migration advice")],
    ),
    # Short keyword-dense pages that mention the same terms without
    # stating the relation. These are the pages that length dilution
    # lets outrank a long gold document when triplets are inlined,
    # because their bodies stay short while the gold body grows.
    Document(
        "glossary-security", "Security glossary",
        "SAML, single sign-on, two factor authentication, audit log, "
        "data retention and provisioning terms explained for new "
        "administrators. Enterprise security vocabulary in one place.",
        [("glossary", "defines", "security terms"),
         ("glossary", "lists", "administrator vocabulary")],
    ),
    Document(
        "pricing-faq", "Pricing questions",
        "Plan, seats, annual billing, monthly billing, refund, renewal "
        "and invoice questions answered briefly. Compare plan limits, "
        "version history and support options before upgrading.",
        [("pricing page", "compares", "plan tiers"),
         ("pricing page", "lists", "billing questions")],
    ),
    Document(
        "developer-changelog", "Developer changelog",
        "API tokens, rate limit headers, webhooks, pagination and "
        "requests per minute changed in recent releases. Integration "
        "developers should review the API notes each month.",
        [("changelog", "lists", "recent api changes"),
         ("changelog", "notes", "release dates")],
    ),
    Document(
        "mobile-release-notes", "Mobile release notes",
        "Offline pages, sync fixes, push notifications, attachments "
        "and editing improvements in the latest mobile app release. "
        "Update the app for the newest offline behaviour.",
        [("release notes", "list", "mobile changes"),
         ("release notes", "mention", "app updates")],
    ),
    Document(
        "admin-console", "Admin console overview",
        "Export archives, page permissions, guest access, deleted "
        "items, version history and workspace settings for owners. "
        "The console groups every administration control together.",
        [("admin console", "groups", "administration controls"),
         ("admin console", "shows", "workspace settings")],
    ),
    Document(
        "compliance-overview", "Compliance overview",
        "EU hosting, data residency, uptime, SLA credits, retention "
        "and audit controls summarised for procurement teams reviewing "
        "enterprise compliance documents.",
        [("compliance page", "summarises", "procurement documents"),
        ("compliance page", "lists", "audit controls")],
    ),
    Document(
        "integrations-directory", "Integrations directory",
        "Slack, calendar, chat notifications, meetings and sync tools "
        "in the integrations directory. Browse connected apps by "
        "category and popularity.",
        [("directory", "browses", "connected apps"),
         ("directory", "ranks", "popular tools")],
    ),
    Document(
        "support-policy-summary", "Support policy summary",
        "Support hours, urgent outages, response times, search help, "
        "permissions help and recovery help summarised on one page "
        "for new customers.",
        [("policy summary", "summarises", "help options"),
         ("policy summary", "lists", "contact routes")],
    ),
]

# Relation-style queries: the wording follows the triplet vocabulary,
# which is exactly the gap the second index is meant to close.
QUERIES: list[tuple[str, str]] = [
    ("which plan supports SAML single sign-on", "enterprise-security"),
    ("annual plan money back refund", "refund-policy"),
    ("api rate limit requests per minute", "api-limits"),
    ("mobile app offline editing sync", "offline-mobile"),
    ("deleted items recoverable thirty days", "retention-trash"),
    ("enterprise uptime SLA service credits", "uptime-status"),
    ("workspace owner export full data archive", "data-export"),
    ("guests access single shared project revoke", "guest-access"),
    ("paid plans unlimited version history", "version-history"),
    ("enterprise EU data residency hosting", "data-residency"),
    ("integrations Slack notifications calendar sync", "integrations"),
    ("search results respect page permissions", "search-permissions"),
]

# Control queries worded like the bodies themselves. A second index
# should not hurt these: the body ranking already carries them.
CONTROL_QUERIES: list[tuple[str, str]] = [
    ("forgot password reset link expires one hour", "password-reset"),
    ("charged each active member guests view free", "billing-seats"),
    ("download archive attachments original format link seven days",
     "data-export"),
    ("invite outsiders single project revoke access", "guest-access"),
    ("snapshot compare roll back earlier page version", "version-history"),
    ("removed pages holding area bring items back", "retention-trash"),
]


# ---------------------------------------------------------------- modes

def text_index(corpus: list[Document]) -> BM25Index:
    return BM25Index([(d.doc_id, f"{d.title} {d.body}") for d in corpus])


def inline_index(corpus: list[Document]) -> BM25Index:
    return BM25Index([
        (d.doc_id,
         f"{d.title} {d.body} " + " ".join(verbalise(t) for t in d.triplets))
        for d in corpus
    ])


def triplet_index(corpus: list[Document]) -> BM25Index:
    records = []
    for doc in corpus:
        for i, triplet in enumerate(doc.triplets):
            records.append((f"{doc.doc_id}#{i}", verbalise(triplet)))
    return BM25Index(records)


def dual_ranking(corpus: list[Document], query: str,
                 rrf_k: int = 60) -> list[str]:
    """Reciprocal rank fusion of body ranking and triplet ranking.

    A document's triplet rank is the rank of its best-matching triplet
    record, so one strong relation can lift the parent document without
    the rest of its triplets diluting the match.
    """
    body_rank = text_index(corpus).ranking(query)
    triplet_rank = triplet_index(corpus).ranking(query)

    best_triplet_rank: dict[str, int] = {}
    for position, record_id in enumerate(triplet_rank, start=1):
        parent = record_id.split("#")[0]
        best_triplet_rank.setdefault(parent, position)

    fused: dict[str, float] = {}
    for position, doc_id in enumerate(body_rank, start=1):
        fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (rrf_k + position)
    for doc_id, position in best_triplet_rank.items():
        fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (rrf_k + position)
    return sorted(fused, key=lambda d: (-fused[d], d))


def dual_evidence(corpus: list[Document], query: str,
                  top: int = 3) -> list[tuple[str, str | None, int, int]]:
    """Top dual results with the triplet that lifted each document.

    Returns (doc_id, best matching verbalised triplet or None,
    body rank, best triplet rank). This audit trail is something the
    inline form cannot give: once triplets are merged into a body,
    a hit no longer says which relation matched.
    """
    body_rank = text_index(corpus).ranking(query)
    triplet_scores = triplet_index(corpus).scores(query)
    triplet_rank = triplet_index(corpus).ranking(query)

    best: dict[str, tuple[float, str, int]] = {}
    by_id = {d.doc_id: d for d in corpus}
    for position, record_id in enumerate(triplet_rank, start=1):
        parent, _, index = record_id.partition("#")
        triplet = by_id[parent].triplets[int(index)]
        candidate = (triplet_scores[record_id], verbalise(triplet), position)
        if parent not in best or candidate[0] > best[parent][0]:
            best[parent] = candidate

    out = []
    for doc_id in dual_ranking(corpus, query)[:top]:
        score, text, position = best.get(doc_id, (0.0, None, 0))
        out.append((doc_id, text if score > 0 else None,
                    body_rank.index(doc_id) + 1, position))
    return out


def rankings(corpus: list[Document], query: str) -> dict[str, list[str]]:
    return {
        "text-only": text_index(corpus).ranking(query),
        "inline": inline_index(corpus).ranking(query),
        "dual": dual_ranking(corpus, query),
    }


def evaluate(corpus: list[Document],
             queries: list[tuple[str, str]]) -> dict[str, dict[str, float]]:
    modes = ["text-only", "inline", "dual"]
    ranks: dict[str, list[int]] = {m: [] for m in modes}
    for query, gold in queries:
        for mode, ranking in rankings(corpus, query).items():
            ranks[mode].append(ranking.index(gold) + 1)
    summary: dict[str, dict[str, float]] = {}
    for mode in modes:
        r = ranks[mode]
        summary[mode] = {
            "recall@1": sum(1 for x in r if x <= 1) / len(r),
            "recall@3": sum(1 for x in r if x <= 3) / len(r),
            "mrr": sum(1.0 / x for x in r) / len(r),
            "mean_rank": sum(r) / len(r),
        }
    return summary


def main() -> None:
    text = text_index(CORPUS)
    inline = inline_index(CORPUS)
    triplets = triplet_index(CORPUS)

    print(f"corpus: {len(CORPUS)} documents, "
          f"{sum(len(d.triplets) for d in CORPUS)} triplets, "
          f"{len(QUERIES)} relation queries")
    print(f"indexed tokens  text-only {text.total_tokens}   "
          f"inline {inline.total_tokens}   "
          f"dual {text.total_tokens + triplets.total_tokens} "
          f"(same tokens as inline, partitioned)")
    print(f"mean record length  body {text.avg_len:.1f} tokens   "
          f"inline body {inline.avg_len:.1f}   "
          f"triplet record {triplets.avg_len:.1f}")
    print()
    print(f"{'query':52s} {'gold':22s} text inline dual")
    for query, gold in QUERIES:
        result = rankings(CORPUS, query)
        cells = "  ".join(f"{result[m].index(gold) + 1:>4d}"
                           for m in ("text-only", "inline", "dual"))
        print(f"{query:52s} {gold:22s} {cells}")
    print()
    summary = evaluate(CORPUS, QUERIES)
    print(f"{'mode':10s} recall@1 recall@3    MRR  mean gold rank")
    for mode, stats in summary.items():
        print(f"{mode:10s} {stats['recall@1']:8.2f} {stats['recall@3']:8.2f} "
              f"{stats['mrr']:6.3f} {stats['mean_rank']:14.2f}")
    print()
    print(f"control queries worded like the bodies "
          f"({len(CONTROL_QUERIES)} queries):")
    for mode, stats in evaluate(CORPUS, CONTROL_QUERIES).items():
        print(f"{mode:10s} recall@1 {stats['recall@1']:.2f}   "
              f"MRR {stats['mrr']:.3f}")
    print()
    example = QUERIES[0][0]
    print(f"dual evidence for {example!r}:")
    for doc_id, triplet, body_pos, triplet_pos in dual_evidence(
            CORPUS, example):
        print(f"  {doc_id:22s} body rank {body_pos:2d}   "
              f"triplet rank {triplet_pos:2d}   matched: {triplet}")


if __name__ == "__main__":
    main()
