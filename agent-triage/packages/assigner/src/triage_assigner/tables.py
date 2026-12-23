"""The assigner tables, the settings, the reviewer rows, the queues and the audit log."""

import json
import math
import sqlite3
import zoneinfo
from dataclasses import dataclass

from triage_core import store
from triage_core.config import MAX_CONCURRENT_RUNS

SCHEMA = """
CREATE TABLE IF NOT EXISTS setting (
  key TEXT PRIMARY KEY,            -- a key of [defaults]
  value TEXT NOT NULL              -- JSON number
);

CREATE TABLE IF NOT EXISTS reviewer (
  login TEXT PRIMARY KEY COLLATE NOCASE,  -- as in [[reviewer]]
  queue_limit INTEGER NOT NULL,
  timezone TEXT NOT NULL,          -- IANA name
  paused INTEGER NOT NULL DEFAULT 0,
  theme TEXT NOT NULL DEFAULT 'system',   -- of `THEMES`
  schedule TEXT NOT NULL DEFAULT 'daily',  -- of `SCHEDULES`
  resumed_at TEXT NOT NULL DEFAULT ''     -- the end of the last pause or `never` schedule, or ''
);

CREATE TABLE IF NOT EXISTS dispatch (
  id INTEGER PRIMARY KEY,
  reviewer TEXT NOT NULL COLLATE NOCASE,
  actor TEXT NOT NULL,             -- the login that pressed the button, or 'daemon'
  at TEXT NOT NULL,
  kind TEXT NOT NULL CHECK (kind IN ('scheduled', 'one_more', 'fill')),
  local_date TEXT,                 -- YYYY-MM-DD, the day of the schedule; scheduled only
  seed INTEGER NOT NULL,           -- secrets.randbits(63)
  wanted INTEGER NOT NULL,
  settings TEXT NOT NULL,          -- {"key": value} of each setting
  write_free TEXT NOT NULL,        -- {"login": free} of each write reviewer that is not paused,
                                   -- and of the reviewer of the dispatch if it has write access
  pool TEXT NOT NULL,              -- [pool entry], in pool order; see "Priority"
  excluded TEXT NOT NULL,          -- [{"repo", "number", "reason"}], open non-draft PRs not in pool
  picks TEXT NOT NULL,             -- taken co-reviews [{"repo", "number", "co_of", "reviewer"}],
                                   -- then [{"repo", "number", "co_reviewer"}]
  skips TEXT NOT NULL              -- [], unused
);
CREATE UNIQUE INDEX IF NOT EXISTS dispatch_daily ON dispatch (reviewer, local_date)
  WHERE kind = 'scheduled';

CREATE TABLE IF NOT EXISTS assignment (
  id INTEGER PRIMARY KEY,
  repo TEXT NOT NULL,
  number INTEGER NOT NULL,
  reviewer TEXT NOT NULL COLLATE NOCASE,
  source TEXT NOT NULL CHECK (source IN ('dispatch', 'co', 'human', 'manual')),
  dispatch_id INTEGER REFERENCES dispatch (id),
  partner_id INTEGER REFERENCES assignment (id),  -- links the dispatch and co rows of one pick
  state TEXT NOT NULL CHECK (state IN ('active', 'reviewed', 'ended')),
  created_at TEXT NOT NULL,
  active_since TEXT NOT NULL,      -- creation or GitHub assign event, or the last re-request
  ended_at TEXT,
  end_reason TEXT CHECK (end_reason IN
    ('closed', 'merged', 'draft', 'expired', 'returned', 'unassigned', 'removed', 'partner',
     'given_back')),
  weight REAL                      -- the weight at the dispatch; NULL for human and manual
);
CREATE UNIQUE INDEX IF NOT EXISTS assignment_open ON assignment (repo, number, reviewer)
  WHERE state != 'ended';

CREATE TABLE IF NOT EXISTS audit (
  id INTEGER PRIMARY KEY,
  at TEXT NOT NULL,
  actor TEXT NOT NULL,             -- a login, 'daemon' or 'config'
  kind TEXT NOT NULL CHECK (kind IN ('setting', 'reviewer', 'assignment', 'request')),
  subject TEXT NOT NULL,           -- setting key, reviewer login, assignment id, or owner/name#n
                                   -- `request`: a run request, or a dismissed injection verdict
  old TEXT,                        -- JSON
  new TEXT,                        -- JSON
  reason TEXT                      -- for an assignment: the rule and the fact
);
"""


THEMES = ("system", "light", "dark")
# The weekdays of the scheduled dispatches of a reviewer, Monday is 0.
SCHEDULES = {
    "daily": (0, 1, 2, 3, 4, 5, 6),
    "weekdays": (0, 1, 2, 3, 4),
    "twice a week": (0, 3),
    "weekly": (0,),
    "never": (),
}


@dataclass(frozen=True)
class Limit:
    """The valid values of a setting. `check_setting` and the form of the web UI read it."""

    low: float
    high: float | None = None
    integer: bool = False
    above: bool = False
    """True if the value must be above `low`; else it must be at least `low`."""


# The limit of each setting that `limit` does not find by prefix.
LIMITS = {
    "queue_limit": Limit(0, 50, integer=True),
    "dispatch_hour": Limit(0, 23, integer=True),
    "expire_days": Limit(0, 3650, integer=True),
    "author_floor": Limit(0, 1, above=True),
    "size_floor": Limit(0, 1),
    "max_session_percent": Limit(1, 100, integer=True),
    "max_weekly_percent": Limit(1, 100, integer=True),
    "max_concurrent_runs": Limit(1, MAX_CONCURRENT_RUNS, integer=True),
}


def limit(key: str) -> Limit:
    """The limit of a setting: `LIMITS`, at least 0 for a share, else above 0."""
    if key in LIMITS:
        return LIMITS[key]
    return Limit(0) if key.startswith("share_") else Limit(0, above=True)


def audit(db, at: str, actor: str, kind: str, subject, old, new, reason: str | None = None):
    """Write one `audit` row. `old` and `new` go in as JSON, None as NULL."""
    db.execute(
        "INSERT INTO audit (at, actor, kind, subject, old, new, reason)"
        " VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            at,
            actor,
            kind,
            str(subject),
            None if old is None else json.dumps(old),
            None if new is None else json.dumps(new),
            reason,
        ),
    )


def _now() -> str:
    return store.ts(store.now())


def init(db: sqlite3.Connection, cfg) -> None:
    """Create the assigner tables and insert each missing setting and reviewer of the config.

    A new reviewer row gets the `queue_limit` setting. Raises `ValueError` for a `[defaults]`
    value that is not valid.
    """
    db.executescript(SCHEMA)
    at = _now()
    with store.write(db):
        # `SCHEMA` does not change a table that exists.
        columns = {c["name"] for c in db.execute("PRAGMA table_info(reviewer)")}
        for name, default in (("theme", "system"), ("schedule", "daily"), ("resumed_at", "")):
            if name not in columns:
                db.execute(
                    f"ALTER TABLE reviewer ADD COLUMN {name} TEXT NOT NULL DEFAULT '{default}'"
                )
        for key, value in cfg.defaults.items():
            try:
                value = check_setting(key, value)
            except ValueError as e:
                raise ValueError(f"[defaults] in the config: {e}") from None
            cur = db.execute(
                "INSERT OR IGNORE INTO setting (key, value) VALUES (?, ?)", (key, json.dumps(value))
            )
            if cur.rowcount:
                audit(db, at, "config", "setting", key, None, value)
        limit = settings(db)["queue_limit"]
        for r in cfg.reviewers:
            if find_reviewer_row(db, r.login) is not None:
                continue
            db.execute(
                "INSERT INTO reviewer (login, queue_limit, timezone) VALUES (?, ?, ?)",
                (r.login, limit, r.timezone),
            )
            new = {
                "queue_limit": limit,
                "timezone": r.timezone,
                "paused": False,
                "theme": "system",
                "schedule": "daily",
            }
            audit(db, at, "config", "reviewer", r.login, None, new)


def settings(db: sqlite3.Connection) -> dict[str, float]:
    """The value of each setting, by key."""
    return {r["key"]: json.loads(r["value"]) for r in db.execute("SELECT key, value FROM setting")}


def check_setting(key: str, value) -> float:
    """The value of a setting as a number. Raises `ValueError` if it is not valid for `key`."""
    try:
        number = math.nan if isinstance(value, bool) else float(value)
    except (TypeError, ValueError, OverflowError):
        number = math.nan
    if not math.isfinite(number):
        raise ValueError(f"{key} must be a finite number")
    lim = limit(key)
    low, high = lim.low, lim.high
    if lim.integer:
        if number != int(number) or number < low or (high is not None and number > high):
            span = f"{low:g} to {high:g}" if high is not None else f"at least {low:g}"
            raise ValueError(f"{key} must be an integer {span}")
        return int(number)
    if lim.above and number <= low:
        raise ValueError(f"{key} must be above {low:g}")
    if number < low:
        raise ValueError(f"{key} must be at least {low:g}")
    if high is not None and number > high:
        raise ValueError(f"{key} must be at most {high:g}")
    return number


def set_settings(db: sqlite3.Connection, values: dict, actor: str) -> list[str]:
    """Change settings in one transaction and return the keys whose value changed.

    Each changed key gets an audit row. Raises `ValueError` for an unknown key or a value that is
    not valid, and then changes nothing.
    """
    changed = []
    with store.write(db):
        old = settings(db)
        for key, value in values.items():
            if key not in old:
                raise ValueError(f"unknown setting {key}")
            number = check_setting(key, value)
            if number == old[key]:
                continue
            db.execute("UPDATE setting SET value = ? WHERE key = ?", (json.dumps(number), key))
            audit(db, _now(), actor, "setting", key, old[key], number)
            changed.append(key)
    return changed


def find_reviewer_row(db: sqlite3.Connection, login: str) -> sqlite3.Row | None:
    """The `reviewer` row of `login`, case ignored."""
    return db.execute("SELECT * FROM reviewer WHERE login = ?", (login,)).fetchone()


# The assignments that use a slot. A draft keeps its reviewer and uses none.
IN_A_SLOT = """SELECT assignment.* FROM assignment LEFT JOIN pr USING (repo, number)
  WHERE assignment.state = 'active' AND pr.draft IS NOT 1"""


def reviewers(db: sqlite3.Connection, cfg) -> list[dict]:
    """Each reviewer of the config: its database row, `write`, `active` and `free`."""
    active = dict(
        db.execute(f"SELECT lower(reviewer), count(*) FROM ({IN_A_SLOT}) GROUP BY 1").fetchall()
    )
    out = []
    for r in cfg.reviewers:
        row = find_reviewer_row(db, r.login)
        n = active.get(r.login.lower(), 0)
        out.append(
            {
                "login": row["login"],
                "queue_limit": row["queue_limit"],
                "timezone": row["timezone"],
                "paused": bool(row["paused"]),
                "theme": row["theme"],
                "schedule": row["schedule"],
                "resumed_at": row["resumed_at"],
                "write": r.write,
                "active": n,
                "free": row["queue_limit"] - n,
            }
        )
    return out


def reviewer(db: sqlite3.Connection, cfg, login: str) -> dict:
    """The entry of `reviewers` for `login`. Raises `ValueError` if it is not in the config."""
    found = [r for r in reviewers(db, cfg) if r["login"].lower() == login.lower()]
    if not found:
        raise ValueError(f"{login} is not a reviewer of the config")
    return found[0]


def _off(me: dict) -> bool:
    """Whether a reviewer gets no scheduled dispatch."""
    return bool(me["paused"]) or not SCHEDULES[me["schedule"]]


def set_reviewer(
    db: sqlite3.Connection,
    cfg,
    login: str,
    *,
    actor: str,
    queue_limit: int | None = None,
    timezone: str | None = None,
    paused: bool | None = None,
    theme: str | None = None,
    schedule: str | None = None,
) -> None:
    """Change the fields of the database row of a reviewer that are not None.

    The read, the change and the audit row are in one transaction, so two changes of different
    fields at the same time both hold. Raises `ValueError` for a value that is not valid.
    """
    if cfg.reviewer(login) is None:
        raise ValueError(f"{login} is not a reviewer of the config")
    if queue_limit is not None:
        queue_limit = check_setting("queue_limit", queue_limit)
    if timezone is not None and timezone not in zoneinfo.available_timezones():
        raise ValueError(f"{timezone} is not an IANA time zone")
    if theme is not None and theme not in THEMES:
        raise ValueError(f"theme must be one of {', '.join(THEMES)}")
    if schedule is not None and schedule not in SCHEDULES:
        raise ValueError(f"schedule must be one of {', '.join(SCHEDULES)}")
    changes = {
        "queue_limit": queue_limit,
        "timezone": timezone,
        "paused": paused,
        "theme": theme,
        "schedule": schedule,
    }
    with store.write(db):
        row = find_reviewer_row(db, login)
        old = {k: row[k] for k in changes}
        old["paused"] = bool(row["paused"])
        new = old | {k: v for k, v in changes.items() if v is not None}
        new["paused"] = bool(new["paused"])
        if old == new:
            return
        cols = dict(new)
        if _off(old) and not _off(new):
            cols["resumed_at"] = _now()
        db.execute(
            f"UPDATE reviewer SET {', '.join(f'{k} = ?' for k in cols)} WHERE login = ?",
            (*cols.values(), row["login"]),
        )
        audit(db, _now(), actor, "reviewer", row["login"], old, new)


def assignment(db: sqlite3.Connection, assignment_id: int) -> dict:
    """The columns of an assignment, for the `new` column of its audit row."""
    return dict(db.execute("SELECT * FROM assignment WHERE id = ?", (assignment_id,)).fetchone())


def insert_assignment(db: sqlite3.Connection, pr, login: str, source: str, at: str, **cols) -> int:
    """Insert an active assignment of `pr` (a `repo` and a `number`) and return its id.

    `created_at` and `active_since` are `at`. `cols` sets other columns, or overrides them.
    """
    row = {"repo": pr["repo"], "number": pr["number"], "reviewer": login, "source": source}
    row |= {"state": "active", "created_at": at, "active_since": at} | cols
    sql = f"INSERT INTO assignment ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})"
    return db.execute(sql, tuple(row.values())).lastrowid


def open_assignments(db: sqlite3.Connection, repo: str, number: int) -> list[sqlite3.Row]:
    """The assignments of a PR that are not ended, oldest first."""
    return db.execute(
        "SELECT * FROM assignment WHERE repo = ? AND number = ? AND state != 'ended' ORDER BY id",
        (repo, number),
    ).fetchall()


def find_pr_row(db: sqlite3.Connection, repo: str, number: int) -> sqlite3.Row | None:
    """The `pr` row of a PR, or None."""
    return db.execute("SELECT * FROM pr WHERE repo = ? AND number = ?", (repo, number)).fetchone()


def queue(db: sqlite3.Connection, login: str) -> list[sqlite3.Row]:
    """The assignments of a reviewer that are not ended, oldest first."""
    return db.execute(
        "SELECT * FROM assignment WHERE reviewer = ? AND state != 'ended' ORDER BY id",
        (login,),
    ).fetchall()
