"""Weighted random draws of PRs for a reviewer, their replay, and the scheduled draws."""

import json
import math
import random
import secrets
import sqlite3
from datetime import datetime
from zoneinfo import ZoneInfo

from triage_overseer import store

from .pool import scan
from .tables import assignment, audit, reviewers, settings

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
    """Steps 4 to 6 of a draw: the keys, the picks and the skips."""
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
    """Run steps 4 to 6 again on the stored pool, seed and free slots of a `draw` row.

    The reviewer has `write = true` if `write_free` holds it.
    """
    write_free = json.loads(row["write_free"])
    write = row["reviewer"].lower() in (x.lower() for x in write_free)
    _, picks, skips = choose(json.loads(row["pool"]), row["seed"], row["wanted"], write, write_free)
    return picks, skips


def draw(
    db: sqlite3.Connection,
    cfg,
    reviewer: str,
    kind: str,
    actor: str,
    now: datetime,
    *,
    seed: int | None = None,
) -> int:
    """Run one draw for a reviewer of the config and return the id of its `draw` row.

    `seed` is for tests; else it is `secrets.randbits(63)`.
    """
    if kind not in KINDS:
        raise ValueError(f"unknown draw kind {kind}")
    with store.write(db):
        everyone = reviewers(db, cfg)
        me = next((r for r in everyone if r["login"].lower() == reviewer.lower()), None)
        if me is None:
            raise ValueError(f"{reviewer} is not a reviewer of the config")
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
        local_date = None
        if kind == "scheduled":
            local_date = now.astimezone(ZoneInfo(me["timezone"])).date().isoformat()
        at = store.ts(now)
        draw_id = db.execute(
            "INSERT INTO draw (reviewer, actor, at, kind, local_date, seed, wanted, settings,"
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
                json.dumps(settings(db)),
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
            reason = f"draw {draw_id} ({kind}): key {key:.4g}, weight {weight:.4g}"
            main = _insert(db, pick, me["login"], "draw", draw_id, at, weight)
            co = None
            if pick["co_reviewer"] is not None:
                co = _insert(db, pick, pick["co_reviewer"], "co", draw_id, at, weight)
                db.execute("UPDATE assignment SET partner_id = ? WHERE id = ?", (co, main))
                db.execute("UPDATE assignment SET partner_id = ? WHERE id = ?", (main, co))
            audit(db, at, actor, "assignment", main, None, assignment(db, main), reason)
            if co is not None:
                reason = (
                    f"draw {draw_id} ({kind}): co-reviewer of assignment {main}, as"
                    f" {me['login']} has no write access; most free slots of the write reviewers,"
                    f" {write_free[pick['co_reviewer']]} at the start of the draw"
                )
                audit(db, at, actor, "assignment", co, None, assignment(db, co), reason)
    return draw_id


def _insert(db, pick: dict, login: str, source: str, draw_id: int, at: str, weight: float) -> int:
    """Insert one active assignment of a pick and return its id."""
    return db.execute(
        "INSERT INTO assignment (repo, number, reviewer, source, draw_id, state, created_at,"
        " active_since, weight) VALUES (?, ?, ?, ?, ?, 'active', ?, ?, ?)",
        (pick["repo"], pick["number"], login, source, draw_id, at, at, weight),
    ).lastrowid


def scheduled_draws(db: sqlite3.Connection, cfg, now: datetime) -> list[int]:
    """Run the `scheduled` draw of each reviewer that is not paused and is due; return the ids.

    A reviewer is due if its local time is at or after `draw_hour` and it has no scheduled draw
    for its local date.
    """
    hour = int(settings(db)["draw_hour"])
    ids = []
    for r in reviewers(db, cfg):
        if r["paused"]:
            continue
        local = now.astimezone(ZoneInfo(r["timezone"]))
        if local.hour < hour:
            continue
        done = db.execute(
            "SELECT 1 FROM draw WHERE kind = 'scheduled' AND reviewer = ? AND local_date = ?",
            (r["login"], local.date().isoformat()),
        ).fetchone()
        if not done:
            ids.append(draw(db, cfg, r["login"], "scheduled", "daemon", now))
    return ids
