"""Weighted random dispatches of PRs for a reviewer, their replay, and the scheduled dispatches."""

import json
import math
import random
import secrets
import sqlite3
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from triage_core import store

from .pool import given_back, scan, waits_on_author
from .sync import change
from .tables import (
    SCHEDULES,
    assignment,
    audit,
    find_pr_row,
    insert_assignment,
    open_assignments,
    reviewer,
    reviewers,
    settings,
)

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


def waiting(db: sqlite3.Connection, cfg, login: str) -> list[sqlite3.Row]:
    """The assignments that wait for a co-reviewer and that the write reviewer `login` may take,
    oldest first.

    One waits if it is not ended, is `dispatch` or `manual`, its reviewer has no write access and
    it has no partner. Only an open PR that is not a draft and does not wait on its author counts.
    `login` may not take a PR that it wrote, is blocked from or holds.
    """
    no_write = {r.login.lower() for r in cfg.reviewers if not r.write}
    out = []
    for a in db.execute(
        "SELECT * FROM assignment WHERE state != 'ended' AND source IN ('dispatch', 'manual')"
        " AND partner_id IS NULL ORDER BY id"
    ):
        if a["reviewer"].lower() not in no_write:
            continue
        pr = find_pr_row(db, a["repo"], a["number"])
        if pr is None or pr["state"] != "open" or pr["draft"] or waits_on_author(pr, cfg):
            continue
        held = {x["reviewer"].lower() for x in open_assignments(db, a["repo"], a["number"])}
        blocked = given_back(db, a["repo"], a["number"]) | held | {pr["author"].lower()}
        if login.lower() not in blocked:
            out.append(a)
    return out


def choose(
    entries: list[dict], seed: int, wanted: int, write: bool, write_free: dict[str, int], s: dict
) -> tuple[list[float], list[dict]]:
    """Steps 4 to 6 of a dispatch: the keys and the picks. `s` holds the share of each category."""
    rng = random.Random(seed)
    keys = []
    for e in entries:
        u = rng.random()
        keys.append(math.log(u) / e["weight"] if u > 0 else -math.inf)
    # An entry of an older dispatch has no category: its weight alone set the order.
    left = {}
    for i in sorted(range(len(entries)), key=lambda i: -keys[i]):
        left.setdefault(entries[i].get("category", "maintainer"), []).append(i)
    free = dict(write_free)
    picks = []
    while left and len(picks) < wanted:
        category = "maintainer"
        if category not in left:
            [category] = rng.choices(list(left), [s[f"share_{c}"] for c in left])
        e = entries[left[category].pop(0)]
        if not left[category]:
            del left[category]
        co = None if write else co_reviewer(free, e["author"], e.get("given_back", ()))
        if co is not None:
            free[co] -= 1
        picks.append({"repo": e["repo"], "number": e["number"], "co_reviewer": co})
    return keys, picks


def replay(row) -> list[dict]:
    """Run steps 4 to 6 again on the stored pool, seed and free slots of a `dispatch` row, after
    its stored co-reviews of waiting assignments.

    The reviewer has `write = true` if `write_free` holds it.
    """
    write_free = json.loads(row["write_free"])
    write = row["reviewer"].lower() in (x.lower() for x in write_free)
    taken = [p for p in json.loads(row["picks"]) if "co_of" in p]
    wanted = max(0, row["wanted"] - len(taken))
    _, picks = choose(
        json.loads(row["pool"]), row["seed"], wanted, write, write_free, json.loads(row["settings"])
    )
    return taken + picks


def due_day(db: sqlite3.Connection, me: dict, hour: int, now: datetime) -> date | None:
    """The day whose scheduled dispatch of the reviewer `me` is due: the newest day of its schedule
    whose `hour` is past in its time zone. None if that day or a later one has a scheduled dispatch,
    if the reviewer is paused, or if the hour was past when its last pause ended.
    """
    days = SCHEDULES[me["schedule"]]
    if me["paused"] or not days:
        return None
    zone = ZoneInfo(me["timezone"])
    local = now.astimezone(zone)
    day = local.date()
    if local.hour < hour:
        day -= timedelta(days=1)
    while day.weekday() not in days:
        day -= timedelta(days=1)
    if store.ts(datetime.combine(day, time(hour), zone)) <= me["resumed_at"]:
        return None
    done = db.execute(
        "SELECT 1 FROM dispatch WHERE kind = 'scheduled' AND reviewer = ? AND local_date >= ?",
        (me["login"], day.isoformat()),
    ).fetchone()
    return None if done else day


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

    A `scheduled` dispatch runs only if the reviewer has a `due_day`; else it returns None.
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
            day = due_day(db, me, s["dispatch_hour"], now)
            if day is None:
                return None
            local_date = day.isoformat()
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
        taken = waiting(db, cfg, me["login"])[:wanted] if me["write"] else []
        keys, picks = choose(entries, seed, wanted - len(taken), me["write"], write_free, s)
        # A co-review of a waiting assignment comes first; its pick names the assignment.
        picks = [
            {"repo": a["repo"], "number": a["number"], "co_of": a["id"], "reviewer": a["reviewer"]}
            for a in taken
        ] + picks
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
                "[]",
            ),
        ).lastrowid
        by_pr = {(e["repo"], e["number"]): e for e in entries}
        for pick in picks:
            if "co_of" in pick:
                _take(db, pick, me["login"], dispatch_id, kind, at, actor)
                continue
            e = by_pr[pick["repo"], pick["number"]]
            weight = e["weight"]
            reason = f"dispatch {dispatch_id} ({kind}): {e['category']}, weight {weight:.4g}"
            if not me["write"] and pick["co_reviewer"] is None:
                reason += "; no write reviewer has a free slot, so it waits for a co-reviewer"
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


def _take(db, pick: dict, login: str, dispatch_id: int, kind: str, at: str, actor: str) -> None:
    """Insert the `co` assignment of `login` for the waiting assignment of `pick`. The
    `active_since` of the waiting assignment becomes `at`, so the pair expires together.
    """
    main = assignment(db, pick["co_of"])
    cols = {"dispatch_id": dispatch_id, "weight": main["weight"], "partner_id": main["id"]}
    co = insert_assignment(db, pick, login, "co", at, **cols)
    reason = f"dispatch {dispatch_id} ({kind}): co-reviewer of waiting assignment {main['id']}"
    audit(db, at, actor, "assignment", co, None, assignment(db, co), reason)
    why = f"dispatch {dispatch_id}: co-reviewer {co} added"
    change(db, main, {"partner_id": co, "active_since": at}, why, at, actor)


def dispatch_order(db: sqlite3.Connection, cfg) -> list[dict]:
    """The reviewers of the config in the order of their dispatches, when several run in a row.

    Those with no write access go first, while the write reviewers have free slots for the
    co-reviews. Each of the two groups is in a random order, so that no reviewer always gets the
    first choice of the pool.
    """
    everyone = reviewers(db, cfg)
    random.SystemRandom().shuffle(everyone)
    return sorted(everyone, key=lambda r: r["write"])


def scheduled_dispatches(db: sqlite3.Connection, cfg, now: datetime) -> list[int]:
    """Run the `scheduled` dispatch of each reviewer of the config, in the `dispatch_order`. Return
    the ids of those that ran."""
    order = dispatch_order(db, cfg)
    ids = (dispatch(db, cfg, r["login"], "scheduled", "daemon", now) for r in order)
    return [i for i in ids if i is not None]
