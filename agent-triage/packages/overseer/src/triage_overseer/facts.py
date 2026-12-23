"""The PR facts: the `pr` table that the priority and the pool read. See DESIGN.md, "PR facts"."""

import logging
import re
import sqlite3
from datetime import datetime

from triage_core import store
from triage_core.config import Config, Repo
from triage_mcp.github import login

from . import document, github

log = logging.getLogger(__name__)

COLUMNS = (
    "repo",
    "number",
    "node_id",
    "title",
    "url",
    "author",
    "author_class",
    "author_merged",
    "size",
    "size_test",
    "size_generated",
    "state",
    "draft",
    "ready_at",
    "head_sha",
    "base_ref",
    "labels",
    "assignees",
    "reviews",
    "requests",
    "files",
    "updated_at",
    "seen_at",
)
# A label color of GitHub that the `label` table keeps.
COLOR = re.compile(r"[0-9A-Fa-f]{6}")
# The failed PR reads of one repository that, with more than half failed, stop the poll.
OUTAGE_ERRORS = 3


class Outage(RuntimeError):
    """Most PR reads of a repository failed: GitHub is likely down."""


UPSERT = (
    f"INSERT INTO pr ({', '.join(COLUMNS)}) VALUES ({', '.join('?' * len(COLUMNS))})"
    " ON CONFLICT (repo, number) DO UPDATE SET "
    + ", ".join(f"{c} = excluded.{c}" for c in COLUMNS[2:])
)


def _human(event: dict | None, viewer: str | None) -> bool:
    """True if a person set the value: no event, or a `User` actor that is not `viewer`."""
    if event is None:
        return True
    actor = event["actor"]
    if not actor or actor["__typename"] != "User":
        return False
    return viewer is None or not _same(actor["login"], viewer)


def _only_replies(review: dict) -> bool:
    """Whether a review only answers threads. GitHub makes such a review for each inline reply."""
    comments = review["comments"]["nodes"]
    return (
        review["state"] == "COMMENTED"
        and not review["body"].strip()
        and bool(comments)
        and all(c["replyTo"] for c in comments)
    )


def _same(a: str, b: str) -> bool:
    return a.casefold() == b.casefold()


def row(cfg: Config, repo: Repo, node: dict, viewer: str, now: datetime) -> dict:
    """Return the `pr` row of a `github.FACTS` node, with no `author_merged`.

    `viewer` is the login of the overseer's token. Its actions are human if it is a reviewer.
    Each text has a lone surrogate as `?`, so that SQLite can store it.
    """
    if cfg.is_reviewer(viewer):
        viewer = None
    labeled = [e for e in node["labeled"]["nodes"] if e]
    assigned = [e for e in node["assigned"]["nodes"] if e and e["assignee"]]
    labels = []
    for label in node["labels"]["nodes"]:
        event = next((e for e in reversed(labeled) if e["label"]["name"] == label["name"]), None)
        by = login(event["actor"]) if event else None
        labels.append({"name": label["name"], "by": by, "human": _human(event, viewer)})
    assignees = []
    for user in node["assignees"]["nodes"]:
        event = next(
            (e for e in reversed(assigned) if _same(e["assignee"]["login"], user["login"])), None
        )
        assignees.append(
            {
                "login": user["login"],
                "by": login(event["actor"]) if event else None,
                "at": event["createdAt"] if event else None,
                "human": _human(event, viewer),
            }
        )
    reviews = [
        {
            "by": login(r["author"]),
            "at": r["submittedAt"],
            "state": r["state"],
            "head": (r["commit"] or {}).get("oid"),
        }
        for r in node["reviews"]["nodes"]
        if r["state"] != "PENDING" and not _only_replies(r)
    ]
    requests = [
        {"by": login(e["actor"]), "reviewer": e["requestedReviewer"]["login"], "at": e["createdAt"]}
        for e in node["requested"]["nodes"]
        if e and (e["requestedReviewer"] or {}).get("__typename") == "User"
    ]
    files = (node["files"] or {"nodes": []})["nodes"]
    size = {"source": 0, "test": 0, "generated": 0}
    for f in files:
        size[document.file_class(repo, f["path"])] += f["additions"] + f["deletions"]
    ready = node["ready"]["nodes"]
    values = {
        "repo": repo.slug,
        "number": node["number"],
        "node_id": node["id"],
        "title": node["title"],
        "url": node["url"],
        "author": login(node["author"]),
        "author_class": document.author_class(cfg, repo, node["author"]),
        "author_merged": None,
        "size": size["source"],
        "size_test": size["test"],
        "size_generated": size["generated"],
        "state": node["state"].lower(),
        "draft": int(node["isDraft"]),
        "ready_at": ready[-1]["createdAt"] if ready else node["createdAt"],
        "head_sha": node["headRefOid"],
        "base_ref": node["baseRefName"],
        "labels": store.json_text(labels),
        "assignees": store.json_text(assignees),
        "reviews": store.json_text(reviews),
        "requests": store.json_text(requests),
        "files": store.json_text([f["path"] for f in files]),
        "updated_at": node["updatedAt"],
        "seen_at": store.ts(now),
    }
    return {k: store.clean(v) if isinstance(v, str) else v for k, v in values.items()}


def _write(
    db: sqlite3.Connection,
    client: github.Client,
    slug: str,
    values: dict,
    merged: dict[str, int | None],
) -> None:
    """Write a `row`, with the merged count of its author. Read the count if `merged` has none.

    `merged` holds the merged count of each author that this poll read, by casefolded login. An
    author whose login is not a plain login has None.
    """
    if values["author_class"] != "bot":
        key = values["author"].casefold()
        if key not in merged:
            [merged[key]] = github.merged_counts(client, slug, [values["author"]])
        values["author_merged"] = merged[key]
    with store.write(db):
        db.execute(UPSERT, [values[c] for c in COLUMNS])


def _batched(slug: str, what: str, keys: list, args: list, size: int, read) -> dict:
    """Return `{key: value}`, with the values of `read` on each batch of at most `size` args.

    A batch that fails with an error that `github.stops` does not match is logged, and its keys
    are missing: the caller reads them one at a time.
    """
    out = {}
    for i in range(0, len(args), size):
        try:
            out |= dict(zip(keys[i : i + size], read(args[i : i + size]), strict=True))
        except Exception as e:
            if github.stops(e):
                raise
            log.warning("%s: batch %s failed, reading one at a time: %r", slug, what, e)
    return out


def refresh(db: sqlite3.Connection, cfg: Config, client: github.Client, now: datetime) -> None:
    """Refresh the `pr` rows and the `label` rows of each repository of the config: step 1 of a
    poll.

    An error of one PR that `github.stops` does not match is logged, and the PR keeps its old row.
    The same goes for the label read of a repository and its old rows. If at least
    `OUTAGE_ERRORS` reads of a repository fail, and more than half, raise `Outage`. Else the
    `refresh` row of the repository gets `now`, after the label read.
    """
    viewer = github.viewer(client)
    for repo in cfg.repos:
        reads, failed = _refresh_repo(db, cfg, client, repo, viewer, now)
        if failed >= OUTAGE_ERRORS and failed * 2 > reads:
            raise Outage(f"{repo.slug}: {failed} of {reads} PR reads failed")
        try:
            refresh_labels(db, client, repo.slug)
        except Exception as e:
            if github.stops(e):
                raise
            log.warning("%s: label read failed: %r", repo.slug, e)
        with store.write(db):
            db.execute(
                "INSERT OR REPLACE INTO refresh (repo, at) VALUES (?, ?)",
                (repo.slug, store.ts(now)),
            )


def refresh_labels(db: sqlite3.Connection, client: github.Client, slug: str) -> None:
    """Replace the `label` rows of a repository with its labels on GitHub.

    A label whose color is not 6 hex digits gets no row.
    """
    rows = {
        store.clean(x["name"]): x["color"].lower()
        for x in github.labels(client, slug)
        if isinstance(x["color"], str) and COLOR.fullmatch(x["color"])
    }
    with store.write(db):
        db.execute("DELETE FROM label WHERE repo = ?", (slug,))
        db.executemany(
            "INSERT INTO label (repo, name, color) VALUES (?, ?, ?)",
            [(slug, name, color) for name, color in rows.items()],
        )


def _refresh_repo(
    db: sqlite3.Connection,
    cfg: Config,
    client: github.Client,
    repo: Repo,
    viewer: str,
    now: datetime,
) -> tuple[int, int]:
    """Refresh the `pr` rows of one repository. Return the count of PR reads and of failed ones."""
    slug = repo.slug
    query = "SELECT number, node_id, state, updated_at, size_test FROM pr WHERE repo = ?"
    rows = {r["number"]: r for r in db.execute(query, (slug,))}
    listed = github.open_prs(client, slug)
    stale = [
        item
        for item in listed
        if (old := rows.get(item["number"])) is None
        or old["updated_at"] != item["updatedAt"]
        or old["state"] != "open"
        or old["size_test"] is None
    ]
    nodes = _batched(
        slug,
        "facts read",
        [item["number"] for item in stale],
        [item["id"] for item in stale],
        github.FACTS_BATCH,
        lambda ids: github.prs_facts(client, slug, ids),
    )
    reads = failed = 0
    values = {}
    for item in stale:
        number = item["number"]
        reads += 1
        with github.of_one_pr(slug, number, "facts read") as errors:
            node = nodes[number] if number in nodes else github.pr_facts(client, slug, number)
            if node:
                values[number] = row(cfg, repo, node, viewer, now)
        failed += bool(errors)
    humans = {
        v["author"].casefold(): v["author"] for v in values.values() if v["author_class"] != "bot"
    }
    merged = _batched(
        slug,
        "merged count read",
        list(humans),
        list(humans.values()),
        github.COUNT_BATCH,
        lambda logins: github.merged_counts(client, slug, logins),
    )
    for number, v in values.items():
        with github.of_one_pr(slug, number, "facts read") as errors:
            _write(db, client, slug, v, merged)
        failed += bool(errors)
    numbers = {item["number"] for item in listed}
    gone = [(n, old) for n, old in rows.items() if old["state"] == "open" and n not in numbers]
    states = _batched(
        slug,
        "state read",
        [n for n, _ in gone],
        [old["node_id"] for _, old in gone],
        github.STATE_BATCH,
        lambda ids: github.pr_states(client, ids),
    )
    for number, _ in gone:
        reads += 1
        with github.of_one_pr(slug, number, "state read") as errors:
            state = states[number] if number in states else github.pr_state(client, slug, number)
            with store.write(db):
                db.execute(
                    "UPDATE pr SET state = ? WHERE repo = ? AND number = ?",
                    (state, slug, number),
                )
        failed += bool(errors)
    failures = f", {failed} failed" if failed else ""
    log.info(
        "%s: %s, %s%s",
        slug,
        store.count(len(listed), "open PR"),
        store.count(reads, "PR read"),
        failures,
    )
    return reads, failed


def refresh_pr(
    db: sqlite3.Connection, cfg: Config, client: github.Client, slug: str, number: int
) -> bool:
    """Refresh the `pr` row of one PR. Return False if the PR does not exist."""
    viewer = github.viewer(client)
    node = github.pr_facts(client, slug, number)
    if node is None:
        return False
    _write(db, client, slug, row(cfg, cfg.repo(slug), node, viewer, store.now()), {})
    return True
