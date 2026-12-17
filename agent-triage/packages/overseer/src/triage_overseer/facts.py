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
    "ci",
    "mergeable",
    "labels",
    "assignees",
    "reviews",
    "requests",
    "updated_at",
    "seen_at",
)
UPSERT = (
    f"INSERT INTO pr ({', '.join(COLUMNS)}) VALUES ({', '.join('?' * len(COLUMNS))})"
    " ON CONFLICT (repo, number) DO UPDATE SET "
    + ", ".join(f"{c} = excluded.{c}" for c in COLUMNS[2:])
)


def _human(event: dict | None, viewer: str) -> bool:
    """True if a person set the value: no event, or a `User` actor that is not the overseer."""
    if event is None:
        return True
    actor = event["actor"]
    return bool(actor) and actor["__typename"] == "User" and not _same(actor["login"], viewer)


def _same(a: str, b: str) -> bool:
    return a.casefold() == b.casefold()


def row(cfg: Config, repo: Repo, node: dict, viewer: str, now: datetime) -> dict:
    """Return the `pr` row of a `github.FACTS` node, with no `author_merged`.

    `viewer` is the login of the overseer's token.
    """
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
    rollup = github.rollup(node)
    return {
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
        "ci": rollup["state"] if rollup else None,
        "mergeable": node["mergeable"],
        "labels": json.dumps(labels),
        "assignees": json.dumps(assignees),
        "reviews": json.dumps(reviews),
        "requests": json.dumps(requests),
        "updated_at": node["updatedAt"],
        "seen_at": store.ts(now),
    }


def _read(
    db: sqlite3.Connection,
    cfg: Config,
    client: github.Client,
    repo: Repo,
    number: int,
    viewer: str,
    merged: dict[str, int],
    now: datetime,
) -> bool:
    """Read the facts of one PR and write its row. Return False if the PR does not exist.

    `merged` holds the merged count of each author that this poll read, by casefolded login.
    """
    node = github.pr_facts(client, repo.slug, number)
    if node is None:
        return False
    values = row(cfg, repo, node, viewer, now)
    if values["author_class"] != "bot":
        key = values["author"].casefold()
        if key not in merged:
            merged[key] = github.merged_count(client, repo.slug, values["author"])
        values["author_merged"] = merged[key]
    with store.write(db):
        db.execute(UPSERT, [values[c] for c in COLUMNS])
    return True


def refresh(db: sqlite3.Connection, cfg: Config, client: github.Client, now: datetime) -> None:
    """Refresh the `pr` rows of each repository of the config: step 1 of a poll."""
    viewer = github.viewer(client)
    for repo in cfg.repos:
        merged: dict[str, int] = {}
        query = "SELECT number, state, updated_at FROM pr WHERE repo = ?"
        rows = {r["number"]: r for r in db.execute(query, (repo.slug,))}
        listed = github.open_prs(client, repo.slug)
        for item in listed:
            old = rows.get(item["number"])
            if old is None or old["updated_at"] != item["updatedAt"] or old["state"] != "open":
                _read(db, cfg, client, repo, item["number"], viewer, merged, now)
        numbers = {item["number"] for item in listed}
        for number, old in rows.items():
            if old["state"] == "open" and number not in numbers:
                state = github.pr_state(client, repo.slug, number)
                with store.write(db):
                    db.execute(
                        "UPDATE pr SET state = ? WHERE repo = ? AND number = ?",
                        (state, repo.slug, number),
                    )


def refresh_pr(
    db: sqlite3.Connection, cfg: Config, client: github.Client, slug: str, number: int
) -> bool:
    """Refresh the `pr` row of one PR. Return False if the PR does not exist."""
    viewer = github.viewer(client)
    return _read(db, cfg, client, cfg.repo(slug), number, viewer, {}, store.now())
