"""The changes that a maintainer makes: give back, move, assign, unblock and clear, the run
requests, and the clear of an injection verdict.

Each function runs in one `BEGIN IMMEDIATE` transaction and writes an `audit` row with the login of
the maintainer for each change. It raises `ValueError` with a message for the user if it refuses,
and then changes nothing.
"""

import json
import sqlite3
from datetime import datetime

from triage_core import store
from triage_core.config import label_key

from .dispatch import co_reviewer
from .pool import given_back
from .sync import change, end
from .tables import (
    assignment,
    audit,
    find_pr_row,
    insert_assignment,
    open_assignments,
    reviewers,
)


def give_back(
    db: sqlite3.Connection, assignment_id: int, actor: str, now: datetime, *, block: bool = False
) -> None:
    """End an assignment as `returned`, or with `block` as `given_back`, which blocks the
    reviewer from the PR until `unblock`.

    For a `co` assignment, its partner waits for a new co-reviewer. Else its partner ends as
    `partner`, and the PR goes back to the pool.
    """
    at = store.ts(now)
    with store.write(db):
        a = _open(db, assignment_id)
        if block:
            end(db, a, "given_back", f"given to someone else by {actor}", at, actor)
        else:
            end(db, a, "returned", f"given back by {actor}", at, actor)


def unblock(db: sqlite3.Connection, repo: str, number: int, login: str, actor: str, now) -> None:
    """End the block of the reviewer `login` from a PR: its `given_back` assignments of the PR
    become `returned`.
    """
    at = store.ts(now)
    with store.write(db):
        pr = {"repo": repo, "number": number}
        if not _clear_block(db, pr, login, f"block cleared by {actor}", at, actor):
            raise ValueError(f"{login} is not blocked from {repo}#{number}")


def _clear_block(db, pr, login: str, reason: str, at: str, actor: str) -> int:
    """Set the `given_back` assignments of `login` on `pr` to `returned`. Returns the count."""
    rows = db.execute(
        "SELECT * FROM assignment WHERE repo = ? AND number = ? AND reviewer = ?"
        " AND end_reason = 'given_back'",
        (pr["repo"], pr["number"], login),
    ).fetchall()
    for a in rows:
        change(db, dict(a), {"end_reason": "returned"}, reason, at, actor)
    return len(rows)


def clear(db: sqlite3.Connection, actor: str, now: datetime) -> int:
    """End each assignment that is not ended and not `human` as `returned`. Returns the count.

    The PRs go back to the pool, with no block for a reviewer. A `human` assignment stays, because
    sync makes it again from the GitHub assignees.
    """
    at = store.ts(now)
    with store.write(db):
        rows = db.execute(
            "SELECT * FROM assignment WHERE state != 'ended' AND source != 'human' ORDER BY id"
        ).fetchall()
        for a in rows:
            new = {"state": "ended", "ended_at": at, "end_reason": "returned"}
            change(db, dict(a), new, f"cleared by {actor}", at, actor)
    return len(rows)


def move(
    db: sqlite3.Connection, cfg, assignment_id: int, login: str, actor: str, now: datetime
) -> None:
    """Give an assignment to the reviewer `login`, also over its limit.

    The assignment becomes `active`. Its `active_since`, and that of its partner if active, becomes
    `now`. A `co` assignment moves only to a write reviewer. For another assignment, a move to a
    write reviewer ends the co-reviewer and clears `partner_id`, and a move to a reviewer with no
    write access adds one or waits for one. A block of `login` from the PR ends. An assignment of a
    repository that is not in the config does not move.
    """
    at = store.ts(now)
    with store.write(db):
        a = _open(db, assignment_id)
        if a["repo"] not in {r.slug for r in cfg.repos}:
            raise ValueError(f"{a['repo']} is not a repository of the config")
        pr = find_pr_row(db, a["repo"], a["number"])
        to = _target(db, cfg, pr, login)
        if a["source"] == "co" and not to.write:
            raise ValueError(f"{to.login} has no write access, so cannot co-review")
        _clear_block(db, pr, to.login, f"block cleared: given to {to.login} by {actor}", at, actor)
        old = a["reviewer"]
        partner = assignment(db, a["partner_id"]) if a["partner_id"] else None
        if partner and partner["state"] == "ended":
            partner = None
        drop = partner is not None and to.write and a["source"] != "co"
        new = {"reviewer": to.login, "state": "active", "active_since": at} | (
            {"partner_id": None} if drop else {}
        )
        change(db, a, new, f"moved by {actor} from {old} to {to.login}", at, actor)
        if drop:
            why = f"partner of assignment {a['id']}, which moved to {to.login}, a write reviewer"
            end(db, partner, "partner", why, at, actor)
        elif partner and partner["state"] == "active":
            why = f"partner of assignment {a['id']}, which moved to {to.login}"
            change(db, partner, {"active_since": at}, why, at, actor)
        elif not partner and not to.write:
            co, why = _add_co(db, cfg, a, pr, at, skip={old.lower()})
            if co is not None:
                audit(db, at, actor, "assignment", co, None, assignment(db, co), why)
                change(db, a, {"partner_id": co}, f"co-reviewer {co} added", at, actor)


def assign(
    db: sqlite3.Connection, cfg, repo: str, number: int, login: str, actor: str, now: datetime
) -> int:
    """Give an open non-draft PR with no assignment that is not ended to the reviewer `login`.

    The new assignment has `source = 'manual'`. A reviewer with no write access also gets a
    co-reviewer, as in a dispatch, or waits for one. A block of `login` from the PR ends. Returns
    the id of the new assignment.
    """
    at = store.ts(now)
    with store.write(db):
        pr = find_pr_row(db, repo, number)
        if pr is None or repo not in {r.slug for r in cfg.repos}:
            raise ValueError(f"no PR {repo}#{number}")
        if pr["state"] != "open":
            raise ValueError(f"the PR is {pr['state']}")
        if pr["draft"]:
            raise ValueError("the PR is a draft")
        held = open_assignments(db, repo, number)
        if held:
            raise ValueError(f"the PR has a {held[0]['state']} assignment of {held[0]['reviewer']}")
        to = _target(db, cfg, pr, login)
        _clear_block(db, pr, to.login, f"block cleared: assigned by {actor}", at, actor)
        new_id = insert_assignment(db, pr, to.login, "manual", at)
        co = None
        reason = f"assigned by {actor}"
        if not to.write:
            co, why = _add_co(db, cfg, assignment(db, new_id), pr, at)
            db.execute("UPDATE assignment SET partner_id = ? WHERE id = ?", (co, new_id))
            if co is None:
                reason += f"; {why}"
        new = assignment(db, new_id)
        audit(db, at, actor, "assignment", new_id, None, new, reason)
        if co is not None:
            audit(db, at, actor, "assignment", co, None, assignment(db, co), why)
    return new_id


def request_run(
    db: sqlite3.Connection, cfg, repo: str, number: int, actor: str, now: datetime
) -> None:
    """Ask for a `manual` run of an open PR of the config, whatever its other state.

    The daemon makes the run. A PR with a `running` run or a request is refused.
    """
    at = store.ts(now)
    with store.write(db):
        pr = find_pr_row(db, repo, number)
        if pr is None or repo not in {r.slug for r in cfg.repos}:
            raise ValueError(f"no PR {repo}#{number}")
        if pr["state"] != "open":
            raise ValueError(f"the PR is {pr['state']}")
        running = db.execute(
            "SELECT id FROM run WHERE repo = ? AND number = ? AND status = 'running'",
            (repo, number),
        ).fetchone()
        if running:
            raise ValueError(f"run {running['id']} is running")
        old = db.execute(
            "SELECT actor, at FROM request WHERE repo = ? AND number = ?", (repo, number)
        ).fetchone()
        if old:
            raise ValueError(f"{old['actor']} requested a run at {old['at']}")
        db.execute(
            "INSERT INTO request (repo, number, actor, at) VALUES (?, ?, ?, ?)",
            (repo, number, actor, at),
        )
        audit(db, at, actor, "request", f"{repo}#{number}", None, None, f"run requested by {actor}")


def clear_injection(db: sqlite3.Connection, run_id: int, actor: str, now: datetime) -> None:
    """Set the injection verdict of the run `run_id`, the classification of its PR, to false.

    The withheld labels and drops become normal ones, and `applied` becomes false, so that a poll
    with `--apply` adds them. The quote stays, and `attempt.raw_output` keeps the verdict.
    """
    with store.write(db):
        row = db.execute("SELECT repo, number FROM run WHERE id = ?", (run_id,)).fetchone()
        run = row and store.classification(db, row["repo"], row["number"])
        if run is None or run["id"] != run_id:
            raise ValueError(f"run {run_id} is not the newest ok run of its PR")
        output = json.loads(run["output"])
        if not output["injection"]["verdict"]:
            raise ValueError(f"run {run_id} has no injection verdict")
        output["injection"]["verdict"] = False
        labels = json.loads(run["labels"])
        by_path, by_model = labels["by_path"], labels["by_model"]
        dropped = [d["label"] for d in output.get("drop", []) if d["label"] in by_path]
        pr = find_pr_row(db, run["repo"], run["number"])
        out = {x["name"] for x in json.loads(pr["labels"])}
        out = {label_key(x) for x in (*out, *labels["skipped"], *labels["virtual"], *dropped)}
        new = [x for x in dict.fromkeys(by_path + by_model) if label_key(x) not in out]
        labels |= {"withheld": False, "dropped": dropped, "new": new, "applied": False}
        db.execute(
            "UPDATE run SET output = ?, labels = ? WHERE id = ?",
            (store.json_text(output), store.json_text(labels), run_id),
        )
        subject = f"{run['repo']}#{run['number']}"
        reason = f"injection verdict of run {run_id} cleared by {actor}"
        audit(db, store.ts(now), actor, "request", subject, None, None, reason)


def _open(db, assignment_id: int) -> dict:
    """The assignment `assignment_id`, not ended, that does not come from a GitHub assignee."""
    row = db.execute("SELECT * FROM assignment WHERE id = ?", (assignment_id,)).fetchone()
    if row is None:
        raise ValueError(f"no assignment {assignment_id}")
    if row["state"] == "ended":
        raise ValueError(f"assignment {assignment_id} is ended")
    if row["source"] == "human":
        raise ValueError(
            f"assignment {assignment_id} comes from a GitHub assignee; change it on GitHub"
        )
    return dict(row)


def _target(db, cfg, pr, login: str):
    """The `[[reviewer]]` entry of `login`, if it may get the PR."""
    r = cfg.reviewer(login)
    if r is None:
        raise ValueError(f"{login} is not a reviewer of the config")
    if r.login.lower() == pr["author"].lower():
        raise ValueError(f"{r.login} wrote the PR")
    held = open_assignments(db, pr["repo"], pr["number"])
    if any(a["reviewer"].lower() == r.login.lower() for a in held):
        raise ValueError(f"{r.login} already has an assignment of the PR")
    return r


def _add_co(db, cfg, a: dict, pr, at: str, skip: set[str] = frozenset()) -> tuple[int | None, str]:
    """Insert a `co` assignment for `a`, whose reviewer has no write access, as a dispatch does.

    A write reviewer in `skip` (lower case), that is blocked from the PR or that holds an assignment
    of it is not a choice. Returns the id and the audit reason, or None and the reason if no write
    reviewer has a free slot: then `a` waits for a co-reviewer. The caller sets `partner_id` of `a`.
    """
    free = {r["login"]: r["free"] for r in reviewers(db, cfg) if r["write"] and not r["paused"]}
    holders = {x["reviewer"].lower() for x in open_assignments(db, pr["repo"], pr["number"])}
    skip = skip | given_back(db, pr["repo"], pr["number"]) | holders
    co = co_reviewer(free, pr["author"], skip)
    if co is None:
        return None, "no write reviewer has a free slot, so it waits for a co-reviewer"
    co_id = insert_assignment(db, pr, co, "co", at, partner_id=a["id"])
    reason = (
        f"co-reviewer of assignment {a['id']}, as {a['reviewer']} has no write access; most free"
        f" slots of the write reviewers, {free[co]}"
    )
    return co_id, reason
