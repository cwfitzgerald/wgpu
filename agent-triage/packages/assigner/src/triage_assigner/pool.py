"""The pool of PRs that a dispatch can give, and the "needs a human look" list."""

import json
import sqlite3
from datetime import datetime

from triage_core import store

from .priority import priority
from .tables import find_pr_row, open_assignments, settings


def rank(db: sqlite3.Connection, pr) -> int:
    """The rank of a PR among the open non-draft PRs of its author in its repository, from 1.

    The order is by `ready_at`, oldest first, then by number.
    """
    (before,) = db.execute(
        "SELECT count(*) FROM pr WHERE repo = ? AND lower(author) = lower(?) AND state = 'open'"
        " AND draft = 0 AND (ready_at < ? OR (ready_at = ? AND number < ?))",
        (pr["repo"], pr["author"], pr["ready_at"], pr["ready_at"], pr["number"]),
    ).fetchone()
    return before + 1


def waits_on_author(pr, cfg) -> str | None:
    """Why the PR waits on its author, or None.

    It waits if the newest review of a reviewer, less the `COMMENTED` ones, requests changes and no
    later request asks that reviewer again.
    """
    reviews = json.loads(pr["reviews"])
    requests = json.loads(pr["requests"])
    for r in cfg.reviewers:
        login = r.login.lower()
        own = [x for x in reviews if x["by"].lower() == login and x["state"] != "COMMENTED"]
        if not own or own[-1]["state"] != "CHANGES_REQUESTED":
            continue
        at = own[-1]["at"]
        if not any(q["reviewer"].lower() == login and q["at"] > at for q in requests):
            return f"waits on its author: changes requested by {own[-1]['by']} at {at}"
    return None


def check(db: sqlite3.Connection, cfg, pr, s: dict, now: datetime) -> tuple:
    """`(reason, None)` for the first pool rule that the PR fails, else `(None, entry)`."""
    if pr["state"] != "open":
        return f"PR is {pr['state']}", None
    if pr["draft"]:
        return "PR is a draft", None
    run = store.classification(db, pr["repo"], pr["number"])
    if run is None:
        return "no ok run", None
    if json.loads(run["output"])["injection"]["verdict"]:
        return f"run {run['id']} has an injection verdict", None
    held = open_assignments(db, pr["repo"], pr["number"])
    if held:
        return f"{held[0]['state']} assignment of {held[0]['reviewer']}", None
    if not cfg.simulate_no_assignments:
        assignees = json.loads(pr["assignees"])
        if assignees:
            return f"GitHub assignee {assignees[0]['login']}", None
    reason = waits_on_author(pr, cfg)
    if reason:
        return reason, None
    entry = priority(pr, run, s, now, rank(db, pr), cfg)
    if entry["category"] != "maintainer" and s[f"share_{entry['category']}"] <= 0:
        return "the share of its category is 0", None
    return None, entry


def given_back(db: sqlite3.Connection, repo: str, number: int) -> set[str]:
    """The logins, in lower case, that are blocked from the PR: an assignment of theirs ended as
    `given_back`."""
    rows = db.execute(
        "SELECT DISTINCT lower(reviewer) FROM assignment WHERE repo = ? AND number = ?"
        " AND end_reason = 'given_back'",
        (repo, number),
    )
    return {r[0] for r in rows}


def scan(db: sqlite3.Connection, cfg, now: datetime, reviewer: str | None = None) -> tuple:
    """`(entries, excluded)` for the open non-draft PRs, each sorted by `(repo, number)`.

    `entries` is the pool, less the PRs of `reviewer` and the PRs that `reviewer` is blocked from.
    An entry of a PR with blocked reviewers has `given_back`, the sorted logins in lower case.
    `excluded` holds `{"repo", "number", "reason"}` for each other PR: the first pool rule that it
    fails, `own PR` or `blocked`.
    """
    s = settings(db)
    entries, excluded = [], []
    for pr in (p for p in store.open_prs(db, cfg) if not p["draft"]):
        reason, entry = check(db, cfg, pr, s, now)
        back = given_back(db, pr["repo"], pr["number"])
        if reason is None and reviewer is not None and pr["author"].lower() == reviewer.lower():
            reason = "own PR"
        if reason is None and reviewer is not None and reviewer.lower() in back:
            reason = "blocked"
        if reason is None and back:
            entry["given_back"] = sorted(back)
        if reason is None:
            entries.append(entry)
        else:
            excluded.append({"repo": pr["repo"], "number": pr["number"], "reason": reason})
    return entries, excluded


def pool(db: sqlite3.Connection, cfg, now: datetime) -> list[dict]:
    """The pool entries, sorted by `(repo, number)`."""
    return scan(db, cfg, now)[0]


def pool_reason(db: sqlite3.Connection, cfg, repo: str, number: int, now: datetime) -> str | None:
    """The first pool rule that the PR fails, as a short text, or None if it is in the pool."""
    pr = find_pr_row(db, repo, number)
    if pr is None:
        return "no PR facts"
    return check(db, cfg, pr, settings(db), now)[0]


def needs_look(db: sqlite3.Connection, cfg, now: datetime) -> list[dict]:
    """Open PRs whose classification has an injection verdict, or that failed too often.

    Each item has `repo`, `number`, `title`, `url`, `kind` (`injection` or `failures`), `run_id`
    and `text`: the quote, or the error of the last failed run. A failed run counts if
    `triage_core.store.is_failure` counts it at `now`.
    """
    out = []
    for pr in store.open_prs(db, cfg):
        item = {"repo": pr["repo"], "number": pr["number"], "title": pr["title"], "url": pr["url"]}
        run = store.classification(db, pr["repo"], pr["number"])
        if run is not None:
            injection = json.loads(run["output"])["injection"]
            if injection["verdict"]:
                text = injection["quote"]
                out.append(item | {"kind": "injection", "run_id": run["id"], "text": text})
                continue
        runs = store.runs(db, pr["repo"], pr["number"])
        on_head = [r for r in runs if r["head_sha"] == pr["head_sha"]]
        failed = [r for r in on_head if store.is_failure(r, cfg, now)]
        if len(failed) >= cfg.max_failures and not any(r["status"] == "ok" for r in on_head):
            last = failed[-1]
            out.append(item | {"kind": "failures", "run_id": last["id"], "text": last["error"]})
    return out
