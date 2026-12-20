"""The changes that a maintainer makes: give back, move and assign, and the run requests.

Each function runs in one `BEGIN IMMEDIATE` transaction and writes an `audit` row with the login of
the maintainer for each change. It raises `ValueError` with a message for the user if it refuses,
and then changes nothing.
"""

import sqlite3
from datetime import datetime

from triage_overseer import store

from .draw import co_reviewer
from .pool import given_back
from .sync import change, end
from .tables import assignment, audit, reviewers


def give_back(db: sqlite3.Connection, assignment_id: int, actor: str, now: datetime) -> None:
    """End an active assignment as `given_back`, and its partner as `partner`.

    The PR goes back to the pool, and no later draw gives it to that reviewer.
    """
    at = store.ts(now)
    with store.write(db):
        a = _active(db, assignment_id)
        end(db, a, "given_back", f"given back by {actor}", at, actor)


def move(
    db: sqlite3.Connection, cfg, assignment_id: int, login: str, actor: str, now: datetime
) -> None:
    """Give an active assignment to the reviewer `login`, also over its limit.

    `active_since` of the assignment, and of its partner if active, becomes `now`. A `co`
    assignment moves only to a write reviewer. For another assignment, a move to a write reviewer
    ends the co-reviewer, and a move to a reviewer with no write access adds one.
    """
    at = store.ts(now)
    with store.write(db):
        a = _active(db, assignment_id)
        pr = _pr(db, a["repo"], a["number"])
        to = _target(db, cfg, pr, login)
        if a["source"] == "co" and not to.write:
            raise ValueError(f"{to.login} has no write access, so cannot co-review")
        old = a["reviewer"]
        reason = f"moved by {actor} from {old} to {to.login}"
        change(db, a, {"reviewer": to.login, "active_since": at}, reason, at, actor)
        partner = assignment(db, a["partner_id"]) if a["partner_id"] else None
        if partner and partner["state"] == "ended":
            partner = None
        if partner and to.write and a["source"] != "co":
            why = f"partner of assignment {a['id']}, which moved to {to.login}, a write reviewer"
            end(db, partner, "partner", why, at, actor)
        elif partner and partner["state"] == "active":
            why = f"partner of assignment {a['id']}, which moved to {to.login}"
            change(db, partner, {"active_since": at}, why, at, actor)
        elif not partner and not to.write:
            co, why = _add_co(db, cfg, a, pr, at, skip={old.lower()})
            audit(db, at, actor, "assignment", co, None, assignment(db, co), why)
            change(db, a, {"partner_id": co}, f"co-reviewer {co} added", at, actor)


def assign(
    db: sqlite3.Connection, cfg, repo: str, number: int, login: str, actor: str, now: datetime
) -> int:
    """Give an open non-draft PR with no assignment that is not ended to the reviewer `login`.

    The new assignment has `source = 'manual'`. A reviewer with no write access also gets a
    co-reviewer, as in a draw. Returns the id of the new assignment.
    """
    at = store.ts(now)
    with store.write(db):
        pr = _pr(db, repo, number)
        if pr is None or repo not in {r.slug for r in cfg.repos}:
            raise ValueError(f"no PR {repo}#{number}")
        if pr["state"] != "open":
            raise ValueError(f"the PR is {pr['state']}")
        if pr["draft"]:
            raise ValueError("the PR is a draft")
        held = db.execute(
            "SELECT reviewer, state FROM assignment WHERE repo = ? AND number = ?"
            " AND state != 'ended' ORDER BY id LIMIT 1",
            (repo, number),
        ).fetchone()
        if held:
            raise ValueError(f"the PR has a {held['state']} assignment of {held['reviewer']}")
        to = _target(db, cfg, pr, login)
        new_id = _insert(db, pr, to.login, "manual", at)
        if not to.write:
            co, why = _add_co(db, cfg, assignment(db, new_id), pr, at)
            db.execute("UPDATE assignment SET partner_id = ? WHERE id = ?", (co, new_id))
        new = assignment(db, new_id)
        audit(db, at, actor, "assignment", new_id, None, new, f"assigned by {actor}")
        if not to.write:
            audit(db, at, actor, "assignment", co, None, assignment(db, co), why)
    return new_id


def request_run(
    db: sqlite3.Connection, cfg, repo: str, number: int, actor: str, now: datetime
) -> None:
    """Ask for a `manual` run of an open PR of the config, whatever its other state.

    The daemon makes the run at its next poll. A PR with a `running` run or a request is refused.
    """
    at = store.ts(now)
    with store.write(db):
        pr = _pr(db, repo, number)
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


def _pr(db, repo: str, number: int) -> sqlite3.Row | None:
    return db.execute("SELECT * FROM pr WHERE repo = ? AND number = ?", (repo, number)).fetchone()


def _active(db, assignment_id: int) -> dict:
    """The active assignment `assignment_id` that does not come from a GitHub assignee."""
    row = db.execute("SELECT * FROM assignment WHERE id = ?", (assignment_id,)).fetchone()
    if row is None:
        raise ValueError(f"no assignment {assignment_id}")
    if row["state"] != "active":
        raise ValueError(f"assignment {assignment_id} is {row['state']}, not active")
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
    held = db.execute(
        "SELECT 1 FROM assignment WHERE repo = ? AND number = ? AND reviewer = ?"
        " AND state != 'ended'",
        (pr["repo"], pr["number"], r.login),
    ).fetchone()
    if held:
        raise ValueError(f"{r.login} already has an assignment of the PR")
    return r


def _insert(db, pr, login: str, source: str, at: str, partner_id: int | None = None) -> int:
    return db.execute(
        "INSERT INTO assignment (repo, number, reviewer, source, partner_id, state, created_at,"
        " active_since) VALUES (?, ?, ?, ?, ?, 'active', ?, ?)",
        (pr["repo"], pr["number"], login, source, partner_id, at, at),
    ).lastrowid


def _add_co(db, cfg, a: dict, pr, at: str, skip: set[str] = frozenset()) -> tuple[int, str]:
    """Insert a `co` assignment for `a`, whose reviewer has no write access, as a draw picks one.

    A write reviewer in `skip` (lower case), that gave the PR back or that holds an assignment of it
    is not a choice. Returns the id and the audit reason. The caller sets `partner_id` of `a`.
    """
    free = {r["login"]: r["free"] for r in reviewers(db, cfg) if r["write"] and not r["paused"]}
    holders = db.execute(
        "SELECT lower(reviewer) FROM assignment WHERE repo = ? AND number = ? AND state != 'ended'",
        (pr["repo"], pr["number"]),
    )
    skip = skip | given_back(db, pr["repo"], pr["number"]) | {r[0] for r in holders}
    co = co_reviewer(free, pr["author"], skip)
    if co is None:
        raise ValueError(
            f"{a['reviewer']} has no write access, and no write reviewer has a free slot to"
            " co-review"
        )
    co_id = _insert(db, pr, co, "co", at, partner_id=a["id"])
    reason = (
        f"co-reviewer of assignment {a['id']}, as {a['reviewer']} has no write access; most free"
        f" slots of the write reviewers, {free[co]}"
    )
    return co_id, reason
