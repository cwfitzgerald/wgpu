"""Weighted random dispatches of PRs for a reviewer, their replay, and the scheduled dispatches."""

import json
import math
import random
import secrets
import sqlite3
from datetime import datetime
from zoneinfo import ZoneInfo

from triage_overseer import store

from .pool import scan
from .tables import assignment, audit, insert_assignment, reviewer, reviewers, settings

KINDS = ("scheduled", "one_more", "fill")


def co_reviewer(free: dict[str, int], author: str, given_back=()) -> str | None:
    """The write reviewer of `free` with the most free slots, at least 1, ties by login; or None.

    It is not the author, and not a login of `given_back` (lower case).
    """
    able = [
        x
        for x, n in free.items()
        if n >= 1 and x.lower() != author.lower() and x.lower() not in given_back
    ]
    return min(able, key=lambda x: (-free[x], x.lower()), default=None)


def choose(
    entries: list[dict], seed: int, wanted: int, write: bool, write_free: dict[str, int]
) -> tuple[list[float], list[dict], list[dict]]:
    """Steps 4 to 6 of a dispatch: the keys, the picks and the skips."""
    rng = random.Random(seed)
    keys = []
    for e in entries:
        u = rng.random()
        keys.append(math.log(u) / e["weight"] if u > 0 else -math.inf)
    order = sorted(range(len(entries)), key=lambda i: -keys[i])
    free = dict(write_free)
    picks, skips = [], []
    for i in order:
        if len(picks) >= wanted:
            break
        e = entries[i]
        if write:
            picks.append({"repo": e["repo"], "number": e["number"], "co_reviewer": None})
            continue
        co = co_reviewer(free, e["author"], e.get("given_back", ()))
        if co is None:
            reason = "no free write reviewer"
            skips.append({"repo": e["repo"], "number": e["number"], "reason": reason})
            continue
        free[co] -= 1
        picks.append({"repo": e["repo"], "number": e["number"], "co_reviewer": co})
    return keys, picks, skips


def replay(row) -> tuple[list[dict], list[dict]]:
    """Run steps 4 to 6 again on the stored pool, seed and free slots of a `dispatch` row.

    The reviewer has `write = true` if `write_free` holds it.
    """
    write_free = json.loads(row["write_free"])
    write = row["reviewer"].lower() in (x.lower() for x in write_free)
    _, picks, skips = choose(json.loads(row["pool"]), row["seed"], row["wanted"], write, write_free)
    return picks, skips


def dispatch(
    db: sqlite3.Connection,
    cfg,
    login: str,
    kind: str,
    actor: str,
    now: datetime,
    *,
    seed: int | None = None,
) -> int | None:
    """Run one dispatch for a reviewer of the config and return the id of its `dispatch` row.

    A `scheduled` dispatch runs only if the reviewer is not paused, its local time is at or after
    `dispatch_hour`, and it has no scheduled dispatch for its local date; else it returns None.
    `seed` is for tests; else it is `secrets.randbits(63)`.
    """
    if kind not in KINDS:
        raise ValueError(f"unknown dispatch kind {kind}")
    with store.write(db):
        everyone = reviewers(db, cfg)
        me = reviewer(db, cfg, login)
        s = settings(db)
        local_date = None
        if kind == "scheduled":
            local = now.astimezone(ZoneInfo(me["timezone"]))
            local_date = local.date().isoformat()
            done = db.execute(
                "SELECT 1 FROM dispatch WHERE kind = 'scheduled' AND reviewer = ?"
                " AND local_date = ?",
                (me["login"], local_date),
            ).fetchone()
            if me["paused"] or local.hour < s["dispatch_hour"] or done:
                return None
        wanted = 1 if kind == "one_more" else max(0, me["free"])
        entries, excluded = scan(db, cfg, now, me["login"])
        if seed is None:
            seed = secrets.randbits(63)
        # The reviewer itself is in `write_free` if it is a write reviewer, so `replay` knows it.
        write_free = {
            r["login"]: r["free"]
            for r in everyone
            if r["write"] and (not r["paused"] or r["login"] == me["login"])
        }
        keys, picks, skips = choose(entries, seed, wanted, me["write"], write_free)
        for e, key in zip(entries, keys, strict=True):
            e["key"] = key
        at = store.ts(now)
        dispatch_id = db.execute(
            "INSERT INTO dispatch (reviewer, actor, at, kind, local_date, seed, wanted, settings,"
            " write_free, pool, excluded, picks, skips)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                me["login"],
                actor,
                at,
                kind,
                local_date,
                seed,
                wanted,
                json.dumps(s),
                json.dumps(write_free),
                json.dumps(entries),
                json.dumps(excluded),
                json.dumps(picks),
                json.dumps(skips),
            ),
        ).lastrowid
        weights = {(e["repo"], e["number"]): (e["weight"], e["key"]) for e in entries}
        for pick in picks:
            weight, key = weights[(pick["repo"], pick["number"])]
            reason = f"dispatch {dispatch_id} ({kind}): key {key:.4g}, weight {weight:.4g}"
            cols = {"dispatch_id": dispatch_id, "weight": weight}
            main = insert_assignment(db, pick, me["login"], "dispatch", at, **cols)
            co = None
            if pick["co_reviewer"] is not None:
                co = insert_assignment(db, pick, pick["co_reviewer"], "co", at, **cols)
                db.execute("UPDATE assignment SET partner_id = ? WHERE id = ?", (co, main))
                db.execute("UPDATE assignment SET partner_id = ? WHERE id = ?", (main, co))
            audit(db, at, actor, "assignment", main, None, assignment(db, main), reason)
            if co is not None:
                reason = (
                    f"dispatch {dispatch_id} ({kind}): co-reviewer of assignment {main}, as"
                    f" {me['login']} has no write access; most free slots of the write reviewers,"
                    f" {write_free[pick['co_reviewer']]} at the start of the dispatch"
                )
                audit(db, at, actor, "assignment", co, None, assignment(db, co), reason)
    return dispatch_id


def scheduled_dispatches(db: sqlite3.Connection, cfg, now: datetime) -> list[int]:
    """Run the `scheduled` dispatch of each reviewer of the config. Return the ids of those that
    ran."""
    ids = (dispatch(db, cfg, r.login, "scheduled", "daemon", now) for r in cfg.reviewers)
    return [i for i in ids if i is not None]
