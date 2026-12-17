"""The assigner tables, the runtime settings and reviewers, the queues and the audit log."""

import json
import math
import sqlite3
import zoneinfo

from triage_overseer import store

SCHEMA = """
CREATE TABLE IF NOT EXISTS setting (
  key TEXT PRIMARY KEY,            -- a key of [defaults]
  value TEXT NOT NULL              -- JSON number
);

CREATE TABLE IF NOT EXISTS reviewer (
  login TEXT PRIMARY KEY COLLATE NOCASE,  -- as in [[reviewer]]
  queue_limit INTEGER NOT NULL,
  timezone TEXT NOT NULL,          -- IANA name
  paused INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS draw (
  id INTEGER PRIMARY KEY,
  reviewer TEXT NOT NULL COLLATE NOCASE,
  actor TEXT NOT NULL,             -- the login that pressed the button, or 'daemon'
  at TEXT NOT NULL,
  kind TEXT NOT NULL CHECK (kind IN ('scheduled', 'one_more', 'fill')),
  local_date TEXT,                 -- YYYY-MM-DD in the reviewer's time zone; scheduled only
  seed INTEGER NOT NULL,           -- secrets.randbits(63)
  wanted INTEGER NOT NULL,
  settings TEXT NOT NULL,          -- {"key": value} of each setting
  write_free TEXT NOT NULL,        -- {"login": free} of each write reviewer that can co-review
  pool TEXT NOT NULL,              -- [pool entry], in pool order; see "Priority"
  excluded TEXT NOT NULL,          -- [{"repo", "number", "reason"}], open non-draft PRs not in pool
  picks TEXT NOT NULL,             -- [{"repo", "number", "co_reviewer"}]
  skips TEXT NOT NULL              -- [{"repo", "number", "reason"}]
);
CREATE UNIQUE INDEX IF NOT EXISTS draw_daily ON draw (reviewer, local_date)
  WHERE kind = 'scheduled';

CREATE TABLE IF NOT EXISTS assignment (
  id INTEGER PRIMARY KEY,
  repo TEXT NOT NULL,
  number INTEGER NOT NULL,
  reviewer TEXT NOT NULL COLLATE NOCASE,
  source TEXT NOT NULL CHECK (source IN ('draw', 'co', 'human')),
  draw_id INTEGER REFERENCES draw (id),
  partner_id INTEGER REFERENCES assignment (id),  -- links the draw and co rows of one pick
  state TEXT NOT NULL CHECK (state IN ('active', 'reviewed', 'ended')),
  created_at TEXT NOT NULL,
  active_since TEXT NOT NULL,      -- creation or GitHub assign event, or the last re-request
  ended_at TEXT,
  end_reason TEXT CHECK (end_reason IN
    ('closed', 'merged', 'draft', 'expired', 'returned', 'unassigned', 'removed', 'partner')),
  weight REAL                      -- the weight at the draw; NULL for human
);
CREATE UNIQUE INDEX IF NOT EXISTS assignment_open ON assignment (repo, number, reviewer)
  WHERE state != 'ended';

CREATE TABLE IF NOT EXISTS audit (
  id INTEGER PRIMARY KEY,
  at TEXT NOT NULL,
  actor TEXT NOT NULL,             -- a login, 'daemon' or 'config'
  kind TEXT NOT NULL CHECK (kind IN ('setting', 'reviewer', 'assignment')),
  subject TEXT NOT NULL,           -- setting key, reviewer login, or assignment id
  old TEXT,                        -- JSON
  new TEXT,                        -- JSON
  reason TEXT                      -- for an assignment: the rule and the fact
);
"""

# Settings that must be integers, with their lowest and highest value.
INTEGER_SETTINGS = {"draw_hour": (0, 23), "expire_days": (0, None)}

LIMIT_ERROR = "queue_limit must be an integer from 0 to 50"


def valid_limit(limit) -> bool:
    """True if `limit` is a valid `queue_limit`."""
    return type(limit) is int and 0 <= limit <= 50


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

    Raises `ValueError` for a `[defaults]` value, or the limit of an inserted reviewer, that is
    not valid.
    """
    db.executescript(SCHEMA)
    at = _now()
    with store.write(db):
        for key, value in cfg.defaults.items():
            try:
                check_setting(key, value)
            except ValueError as e:
                raise ValueError(f"[defaults] in the config: {e}") from None
            cur = db.execute(
                "INSERT OR IGNORE INTO setting (key, value) VALUES (?, ?)", (key, json.dumps(value))
            )
            if cur.rowcount:
                audit(db, at, "config", "setting", key, None, value)
        for r in cfg.reviewers:
            if find_reviewer_row(db, r.login) is not None:
                continue
            if not valid_limit(r.limit):
                raise ValueError(f"[[reviewer]] {r.login} in the config: {LIMIT_ERROR}")
            db.execute(
                "INSERT INTO reviewer (login, queue_limit, timezone) VALUES (?, ?, ?)",
                (r.login, r.limit, r.timezone),
            )
            new = {"queue_limit": r.limit, "timezone": r.timezone, "paused": False}
            audit(db, at, "config", "reviewer", r.login, None, new)


def settings(db: sqlite3.Connection) -> dict[str, float]:
    """The runtime settings."""
    return {r["key"]: json.loads(r["value"]) for r in db.execute("SELECT key, value FROM setting")}


def check_setting(key: str, value) -> float:
    """The value of a setting as a number. Raises `ValueError` if it is not valid for `key`."""
    try:
        number = math.nan if isinstance(value, bool) else float(value)
    except (TypeError, ValueError):
        number = math.nan
    if not math.isfinite(number):
        raise ValueError(f"{key} must be a finite number")
    if key in INTEGER_SETTINGS:
        low, high = INTEGER_SETTINGS[key]
        if number != int(number) or number < low or (high is not None and number > high):
            span = f"{low} to {high}" if high is not None else f"at least {low}"
            raise ValueError(f"{key} must be an integer {span}")
        number = int(number)
    elif key.startswith("tier_"):
        if number < 0:
            raise ValueError(f"{key} must be at least 0")
    elif number <= 0:
        raise ValueError(f"{key} must be above 0")
    elif key == "author_floor" and number > 1:
        raise ValueError(f"{key} must be at most 1")
    return number


def set_setting(db: sqlite3.Connection, key: str, value, actor: str) -> None:
    """Change one setting. Raises `ValueError` for an unknown key or a value that is not valid."""
    with store.write(db):
        row = db.execute("SELECT value FROM setting WHERE key = ?", (key,)).fetchone()
        if row is None:
            raise ValueError(f"unknown setting {key}")
        number = check_setting(key, value)
        db.execute("UPDATE setting SET value = ? WHERE key = ?", (json.dumps(number), key))
        audit(db, _now(), actor, "setting", key, json.loads(row["value"]), number)


def find_reviewer_row(db: sqlite3.Connection, login: str) -> sqlite3.Row | None:
    """The `reviewer` row of `login`, case ignored."""
    return db.execute("SELECT * FROM reviewer WHERE login = ?", (login,)).fetchone()


def config_reviewer(cfg, login: str):
    """The `[[reviewer]]` entry of `login`, case ignored, or None."""
    return next((r for r in cfg.reviewers if r.login.lower() == login.lower()), None)


def reviewers(db: sqlite3.Connection, cfg) -> list[dict]:
    """Each reviewer of the config: its runtime row, `write`, `active` and `free`."""
    active = dict(
        db.execute(
            "SELECT lower(reviewer), count(*) FROM assignment WHERE state = 'active' GROUP BY 1"
        ).fetchall()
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


def set_reviewer(
    db: sqlite3.Connection,
    cfg,
    login: str,
    *,
    queue_limit: int,
    timezone: str,
    paused: bool,
    actor: str,
) -> None:
    """Change the runtime row of a reviewer. Raises `ValueError` for a value that is not valid."""
    if config_reviewer(cfg, login) is None:
        raise ValueError(f"{login} is not a reviewer of the config")
    if not valid_limit(queue_limit):
        raise ValueError(LIMIT_ERROR)
    if timezone not in zoneinfo.available_timezones():
        raise ValueError(f"{timezone} is not an IANA time zone")
    with store.write(db):
        row = find_reviewer_row(db, login)
        old = {"queue_limit": row["queue_limit"], "timezone": row["timezone"]}
        old["paused"] = bool(row["paused"])
        new = {"queue_limit": queue_limit, "timezone": timezone, "paused": bool(paused)}
        if old == new:
            return
        db.execute(
            "UPDATE reviewer SET queue_limit = ?, timezone = ?, paused = ? WHERE login = ?",
            (queue_limit, timezone, int(paused), row["login"]),
        )
        audit(db, _now(), actor, "reviewer", row["login"], old, new)


def assignment(db: sqlite3.Connection, assignment_id: int) -> dict:
    """The columns of an assignment, for the `new` column of its audit row."""
    return dict(db.execute("SELECT * FROM assignment WHERE id = ?", (assignment_id,)).fetchone())


def queue(db: sqlite3.Connection, login: str) -> list[sqlite3.Row]:
    """The assignments of a reviewer that are not ended, oldest first."""
    return db.execute(
        "SELECT * FROM assignment WHERE reviewer = ? AND state != 'ended' ORDER BY id",
        (login,),
    ).fetchall()
