"""The PR facts: the `pr` table that the priority and the pool read. See DESIGN.md, "PR facts"."""

import json
import sqlite3
from datetime import datetime

from triage_mcp.github import login

from . import document, github, store
from .config import Config, Repo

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
        {"by": login(r["author"]), "at": r["submittedAt"], "state": r["state"]}
        for r in node["reviews"]["nodes"]
        if r["state"] != "PENDING"
    ]
    requests = [
        {"by": login(e["actor"]), "reviewer": e["requestedReviewer"]["login"], "at": e["createdAt"]}
        for e in node["requested"]["nodes"]
        if e and (e["requestedReviewer"] or {}).get("__typename") == "User"
    ]
    files = (node["files"] or {"nodes": []})["nodes"]
    source = [f for f in files if document.file_class(repo, f["path"]) == "source"]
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
        "size": sum(f["additions"] + f["deletions"] for f in source),
        "state": node["state"].lower(),
        "draft": int(node["isDraft"]),
        "ready_at": ready[-1]["createdAt"] if ready else node["createdAt"],
        "head_sha": node["headRefOid"],
        "base_ref": node["baseRefName"],
        "labels": json.dumps(labels),
        "assignees": json.dumps(assignees),
        "reviews": json.dumps(reviews),
        "requests": json.dumps(requests),
        "files": json.dumps([f["path"] for f in files]),
        "updated_at": node["updatedAt"],
        "seen_at": store.ts(now),
    }
    return {k: store.clean(v) if isinstance(v, str) else v for k, v in values.items()}


def _read(
    db: sqlite3.Connection,
    cfg: Config,
    client: github.Client,
    repo: Repo,
    number: int,
    viewer: str,
    merged: dict[str, int | None],
    now: datetime,
) -> bool:
    """Read the facts of one PR and write its row. Return False if the PR does not exist.

    `merged` holds the merged count of each author that this poll read, by casefolded login. An
    author whose login is not a plain login has None.
    """
    node = github.pr_facts(client, repo.slug, number)
    if node is None:
        return False
    values = row(cfg, repo, node, viewer, now)
    if values["author_class"] != "bot":
        key = values["author"].casefold()
        if key not in merged:
            try:
                merged[key] = github.merged_count(client, repo.slug, values["author"])
            except ValueError:
                merged[key] = None
        values["author_merged"] = merged[key]
    with store.write(db):
        db.execute(UPSERT, [values[c] for c in COLUMNS])
    return True


def refresh(db: sqlite3.Connection, cfg: Config, client: github.Client, now: datetime) -> None:
    """Refresh the `pr` rows of each repository of the config: step 1 of a poll.

    An error of one PR that `github.stops` does not match is logged, and the PR keeps its old row.
    If at least `OUTAGE_ERRORS` reads of a repository fail, and more than half, raise `Outage`.
    """
    viewer = github.viewer(client)
    for repo in cfg.repos:
        reads, failed = _refresh_repo(db, cfg, client, repo, viewer, now)
        if failed >= OUTAGE_ERRORS and failed * 2 > reads:
            raise Outage(f"{repo.slug}: {failed} of {reads} PR reads failed")


def _refresh_repo(
    db: sqlite3.Connection,
    cfg: Config,
    client: github.Client,
    repo: Repo,
    viewer: str,
    now: datetime,
) -> tuple[int, int]:
    """Refresh the `pr` rows of one repository. Return the count of PR reads and of failed ones."""
    merged: dict[str, int | None] = {}
    query = "SELECT number, state, updated_at FROM pr WHERE repo = ?"
    rows = {r["number"]: r for r in db.execute(query, (repo.slug,))}
    listed = github.open_prs(client, repo.slug)
    numbers = {item["number"] for item in listed}
    reads = failed = 0
    for item in listed:
        old = rows.get(item["number"])
        if old is None or old["updated_at"] != item["updatedAt"] or old["state"] != "open":
            reads += 1
            with github.of_one_pr(repo.slug, item["number"], "facts read") as errors:
                _read(db, cfg, client, repo, item["number"], viewer, merged, now)
            failed += bool(errors)
    for number, old in rows.items():
        if old["state"] == "open" and number not in numbers:
            reads += 1
            with github.of_one_pr(repo.slug, number, "state read") as errors:
                state = github.pr_state(client, repo.slug, number)
                with store.write(db):
                    db.execute(
                        "UPDATE pr SET state = ? WHERE repo = ? AND number = ?",
                        (state, repo.slug, number),
                    )
            failed += bool(errors)
    return reads, failed


def refresh_pr(
    db: sqlite3.Connection, cfg: Config, client: github.Client, slug: str, number: int
) -> bool:
    """Refresh the `pr` row of one PR. Return False if the PR does not exist."""
    viewer = github.viewer(client)
    return _read(db, cfg, client, cfg.repo(slug), number, viewer, {}, store.now())
