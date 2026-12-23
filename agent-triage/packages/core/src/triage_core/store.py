"""The shared database `var/triage.sqlite`: the PR and run tables, times, and the reads of runs.

See DESIGN.md, "Storage". Each package creates its own tables. A JSON column holds JSON text.
"""

import contextlib
import json
import os
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

from .config import Config

TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
# The error of a run that was `running` when its process stopped.
INTERRUPTED = "interrupted"
# The start of the error of a run that a failure of the Claude CLI itself ended.
CLI_ERROR = "cli: "
# The setting that limits the used percent of a window of `usage.parse`, by window key.
USAGE_LIMITS = {"primary": "max_session_percent", "secondary": "max_weekly_percent"}
# The age in minutes after which a usage read is stale. The usage limits ignore a stale read.
USAGE_STALE_MINUTES = 30

SCHEMA = """
CREATE TABLE IF NOT EXISTS pr (
  repo TEXT NOT NULL,              -- owner/name
  number INTEGER NOT NULL,
  node_id TEXT NOT NULL,           -- GraphQL id, for add_labels
  title TEXT NOT NULL,
  url TEXT NOT NULL,
  author TEXT NOT NULL,
  author_class TEXT NOT NULL CHECK (author_class IN ('maintainer', 'contributor', 'bot')),
  author_merged INTEGER,           -- merged PRs of the author in repo; NULL for a bot
  size INTEGER NOT NULL,           -- changed lines of the source files
  size_test INTEGER,               -- and of the test files; NULL until a facts read
  size_generated INTEGER,          -- and of the generated files
  state TEXT NOT NULL CHECK (state IN ('open', 'closed', 'merged')),
  draft INTEGER NOT NULL,          -- 0 or 1
  ready_at TEXT NOT NULL,
  head_sha TEXT NOT NULL,
  base_ref TEXT NOT NULL,
  labels TEXT NOT NULL,            -- [{"name", "by", "human"}]
  assignees TEXT NOT NULL,         -- [{"login", "by", "at", "human"}]
  reviews TEXT NOT NULL,           -- [{"by", "at", "state", "head"}], oldest first; no
                                   -- PENDING and no review that only answers threads
  requests TEXT NOT NULL,          -- [{"by", "reviewer", "at"}], user reviewers only, oldest first
  files TEXT NOT NULL,             -- ["path"], each changed file of the PR
  updated_at TEXT NOT NULL,        -- updatedAt of GitHub
  seen_at TEXT NOT NULL,           -- the poll that last read the facts
  PRIMARY KEY (repo, number)
);

CREATE TABLE IF NOT EXISTS label (
  repo TEXT NOT NULL,              -- owner/name
  name TEXT NOT NULL,
  color TEXT NOT NULL,             -- 6 hex digits, lower case, no #
  PRIMARY KEY (repo, name)
);

CREATE TABLE IF NOT EXISTS refresh (
  repo TEXT PRIMARY KEY,           -- owner/name
  at TEXT NOT NULL                 -- start of the last PR facts refresh with no outage
);

CREATE TABLE IF NOT EXISTS request (
  repo TEXT NOT NULL,
  number INTEGER NOT NULL,
  actor TEXT NOT NULL,             -- the maintainer that asked for the run
  at TEXT NOT NULL,
  PRIMARY KEY (repo, number),
  FOREIGN KEY (repo, number) REFERENCES pr (repo, number)
);

CREATE TABLE IF NOT EXISTS run (
  id INTEGER PRIMARY KEY,
  repo TEXT NOT NULL,
  number INTEGER NOT NULL,
  head_sha TEXT NOT NULL,
  base_sha TEXT,
  trigger TEXT NOT NULL CHECK (trigger IN ('first', 'retry', 'head', 'manual')),
  status TEXT NOT NULL CHECK (status IN ('running', 'ok', 'failed')),
  started_at TEXT NOT NULL,
  finished_at TEXT,
  model TEXT NOT NULL,             -- the model that the CLI reports, else the config value
  effort TEXT NOT NULL,
  prompt_sha TEXT,                 -- first 12 hex digits of the SHA-256 of system_prompt
  system_prompt TEXT,              -- exact text; NULL if the run failed before step 4
  input TEXT,                      -- exact user message: sections, see "Input"
  schema TEXT,                     -- exact --json-schema value
  trees TEXT,                      -- {"name": "commit"}
  docs TEXT,                       -- {"doc": "version"}
  output TEXT,                     -- validated output; NULL unless ok
  cuts TEXT,                       -- ["name", ...]
  labels TEXT,                     -- see "Labels"
  cost_usd REAL,                   -- sum of the attempts
  error TEXT,                      -- at most 1,000 characters
  FOREIGN KEY (repo, number) REFERENCES pr (repo, number)
);
CREATE INDEX IF NOT EXISTS run_pr ON run (repo, number, id);
CREATE INDEX IF NOT EXISTS run_started ON run (started_at);

CREATE TABLE IF NOT EXISTS dismissal (
  run_id INTEGER PRIMARY KEY REFERENCES run (id),  -- the run whose injection verdict is wrong
  actor TEXT NOT NULL,             -- the maintainer that dismissed the verdict
  at TEXT NOT NULL,
  labels TEXT NOT NULL             -- `run.labels` as with no injection verdict
);

CREATE TABLE IF NOT EXISTS attempt (
  run_id INTEGER NOT NULL REFERENCES run (id),
  n INTEGER NOT NULL,              -- 1 or 2
  raw_output TEXT,                 -- structured_output as the CLI gave it
  errors TEXT NOT NULL,            -- ["schema error", ...]
  transcript TEXT NOT NULL,        -- [{"kind", ...}], see "Model process"
  tool_calls TEXT NOT NULL,        -- [{"tool", "args", "chars", "items", "error"}]
  usage TEXT,                      -- {"token kind": count}
  cost_usd REAL,
  duration_ms INTEGER,
  PRIMARY KEY (run_id, n)
);

CREATE TABLE IF NOT EXISTS usage (
  id INTEGER PRIMARY KEY CHECK (id = 1),
  read_at TEXT NOT NULL,           -- the last good read of the Claude subscription use
  data TEXT NOT NULL               -- see usage.parse
);

CREATE TABLE IF NOT EXISTS daemon (
  id INTEGER PRIMARY KEY CHECK (id = 1),
  started_at TEXT NOT NULL,
  at TEXT NOT NULL,                -- the last check-in: the start of `step`
  step TEXT NOT NULL,              -- 'docs', 'PRs', 'runs', 'dispatches', 'sleep' or 'stopped'
  due TEXT,                        -- when the next check-in is due; NULL if the daemon stopped
  failed TEXT NOT NULL,            -- ["step"], each step whose last try raised
  docs_at TEXT                     -- the last refresh of the docs
);
"""


def path(cfg: Config) -> Path:
    return cfg.var / "triage.sqlite"


def connect(path: Path) -> sqlite3.Connection:
    """Open the database, and make the file with mode 0600 if it does not exist.

    The connection is in autocommit mode: a caller starts each transaction with `write`.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    os.close(os.open(path, os.O_RDWR | os.O_CREAT, 0o600))
    db = sqlite3.connect(path, isolation_level=None)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode = WAL")
    db.execute("PRAGMA busy_timeout = 5000")
    db.execute("PRAGMA foreign_keys = ON")
    return db


def init(db: sqlite3.Connection) -> None:
    """Create the tables of `SCHEMA` that do not exist, and the later columns of `pr`."""
    db.executescript(SCHEMA)
    with write(db):
        columns = {c["name"] for c in db.execute("PRAGMA table_info(pr)")}
        for name in ("size_test", "size_generated"):
            if name not in columns:
                db.execute(f"ALTER TABLE pr ADD COLUMN {name} INTEGER")


@contextlib.contextmanager
def write(db: sqlite3.Connection):
    """Run the block in one `BEGIN IMMEDIATE` transaction. An exception rolls it back."""
    db.execute("BEGIN IMMEDIATE")
    try:
        yield db
    except BaseException:
        db.execute("ROLLBACK")
        raise
    db.execute("COMMIT")


def insert(db: sqlite3.Connection, table: str, row: dict) -> int:
    """Insert `row`, a dict of column values, in one `write` transaction. Return its row id."""
    sql = f"INSERT INTO {table} ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})"
    with write(db):
        return db.execute(sql, list(row.values())).lastrowid


def ts(dt: datetime) -> str:
    """Return `dt` as UTC text, `YYYY-MM-DDTHH:MM:SSZ`."""
    return dt.astimezone(UTC).strftime(TIME_FORMAT)


def parse(text: str) -> datetime:
    """Return the UTC time of a text of the form of `ts`."""
    return datetime.strptime(text, TIME_FORMAT).replace(tzinfo=UTC)


def count(n: int, noun: str) -> str:
    """Return `n` and `noun`, with an `s` if `n` is not 1, for a log line: `1 run`, `2 runs`."""
    return f"{n} {noun}{'' if n == 1 else 's'}"


def span(seconds: float) -> str:
    """Return a time span for a log line, such as `45 s`, `3 min 12 s` or `2 h 05 min`."""
    s = int(seconds)
    if s < 60:
        return f"{s} s"
    if s < 3600:
        return f"{s // 60} min {s % 60} s"
    return f"{s // 3600} h {s % 3600 // 60:02} min"


def now() -> datetime:
    """Return the current time in UTC, to the second."""
    return datetime.now(UTC).replace(microsecond=0)


def runs(db: sqlite3.Connection, repo: str, number: int) -> list[sqlite3.Row]:
    """Return the runs of a PR, oldest first."""
    query = "SELECT * FROM run WHERE repo = ? AND number = ? ORDER BY id"
    return db.execute(query, (repo, number)).fetchall()


def open_prs(db: sqlite3.Connection, cfg: Config) -> list[sqlite3.Row]:
    """Return the open `pr` rows of the repositories of the config, by repository and number."""
    rows = db.execute("SELECT * FROM pr WHERE state = 'open' ORDER BY repo, number")
    slugs = {r.slug for r in cfg.repos}
    return [r for r in rows if r["repo"] in slugs]


def open_files(db: sqlite3.Connection, slug: str) -> list[dict]:
    """Return `{number, title, draft, author, files}` of each open `pr` row of `slug`."""
    query = "SELECT number, title, draft, author, files FROM pr WHERE repo = ? AND state = 'open'"
    rows = db.execute(query, (slug,)).fetchall()
    return [dict(r) | {"draft": bool(r["draft"]), "files": json.loads(r["files"])} for r in rows]


def requests(db: sqlite3.Connection) -> dict[tuple[str, int], sqlite3.Row]:
    """Return the `request` rows by `(repo, number)`."""
    return {(r["repo"], r["number"]): r for r in db.execute("SELECT * FROM request")}


def read_only(path: Path) -> sqlite3.Connection | None:
    """Open the database read-only, or return None if the file does not exist."""
    if not path.exists():
        return None
    db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA busy_timeout = 5000")
    return db


# The output and the labels of a run, for a query with `DISMISSAL`. A dismissed injection verdict
# reads as false.
JUDGED = (
    "iif(dismissal.run_id IS NULL, run.output,"
    " json_set(run.output, '$.injection.verdict', json('false'))) AS output,"
    " coalesce(dismissal.labels, run.labels) AS labels"
)
DISMISSAL = "LEFT JOIN dismissal ON dismissal.run_id = run.id"
# The columns of a `run` query that tell which texts the model wrote as public, from the schema of
# the run: `reviewed` is 1 for the findings, and `described` is 1 for the other public texts.
PUBLIC = (
    "run.schema LIKE '%\"blocking\"%' AS reviewed, run.schema LIKE '%\"authorship\"%' AS described"
)


def classification(db: sqlite3.Connection, repo: str, number: int) -> sqlite3.Row | None:
    """Return the classification of a PR: its newest `ok` run, on any head.

    The row has the columns that the readers of a classification use, not the large texts, with
    `JUDGED`, `PUBLIC` and `dismissed`: true if its injection verdict is dismissed.
    """
    query = (
        f"SELECT id, repo, number, head_sha, status, {JUDGED}, {PUBLIC},"
        f" dismissal.run_id IS NOT NULL AS dismissed FROM run {DISMISSAL}"
        " WHERE repo = ? AND number = ? AND status = 'ok' ORDER BY id DESC"
    )
    return db.execute(query, (repo, number)).fetchone()


def clean(text: str) -> str:
    """Return `text` with each lone surrogate as `?`, so that SQLite can store it."""
    return text.encode("utf-8", "replace").decode()


def json_text(value) -> str:
    """Return the JSON text of `value` for a JSON column, with no lone surrogate."""
    return clean(json.dumps(value, ensure_ascii=False))


def is_interrupted_or_cli_error(run: sqlite3.Row) -> bool:
    """True if a failed run ended with `INTERRUPTED` or an error that starts with `CLI_ERROR`."""
    error = run["error"] or ""
    return run["status"] == "failed" and (error == INTERRUPTED or error.startswith(CLI_ERROR))


def is_failure(run: sqlite3.Row, cfg: Config, now: datetime) -> bool:
    """True if a run counts toward `max_failures`. See DESIGN.md, "Errors"."""
    if run["status"] != "failed":
        return False
    # A run with no prompt failed before the model, for example in a git fetch.
    if is_interrupted_or_cli_error(run) or run["system_prompt"] is None:
        return now < parse(run["started_at"]) + timedelta(hours=cfg.retriage_hours)
    return True


def run_state(
    pr: sqlite3.Row, runs: list[sqlite3.Row], cfg: Config, now: datetime
) -> tuple[str | None, str]:
    """Return `(trigger, reason)` for the due rule of DESIGN.md, "Runs".

    `pr` is a `pr` row and `runs` are its runs. `trigger` is the trigger of the due run, or None
    if no run is due. `reason` tells why.
    """
    if pr["state"] != "open":
        return None, f"the PR is {pr['state']}"
    if pr["draft"]:
        return None, "the PR is a draft"
    on_head = [r for r in runs if r["head_sha"] == pr["head_sha"]]
    if running := [r for r in on_head if r["status"] == "running"]:
        return None, f"run {running[-1]['id']} is running"
    if done := [r for r in on_head if r["status"] == "ok"]:
        return None, f"run {done[-1]['id']} classified the current head"
    failed = sum(is_failure(r, cfg, now) for r in on_head)
    if failed >= cfg.max_failures:
        return None, f"{failed} runs failed on the current head"
    ok = [r for r in runs if r["status"] == "ok"]
    if not ok:
        if any(r["status"] == "failed" for r in runs):
            return "retry", f"the PR has no ok run, and {failed} failed runs on the current head"
        return "first", "the PR has no run"
    due = parse(ok[-1]["started_at"]) + timedelta(hours=cfg.retriage_hours)
    if now >= due:
        return "head", f"run {ok[-1]['id']} classified another head"
    return None, f"run {ok[-1]['id']} classified another head; a run is due at {ts(due)}"


def usage_stale(read_at: str, now: datetime) -> bool:
    """True if a usage read at `read_at` is older than `USAGE_STALE_MINUTES` at `now`."""
    return now - parse(read_at) > timedelta(minutes=USAGE_STALE_MINUTES)


def usage_holds(db: sqlite3.Connection, now: datetime) -> list[dict] | None:
    """The windows of the usage read that hold all runs, each with its setting as `limit`.

    A window of `USAGE_LIMITS` holds the runs if its used percent is at or over its setting and its
    reset time is after `now` or unknown. Return None if there is no read or the read is stale:
    then the usage limits are off.
    """
    row = db.execute("SELECT read_at, data FROM usage").fetchone()
    if row is None or usage_stale(row["read_at"], now):
        return None
    keys = tuple(USAGE_LIMITS.values())
    query = f"SELECT key, value FROM setting WHERE key IN ({', '.join('?' * len(keys))})"
    limits = {r["key"]: json.loads(r["value"]) for r in db.execute(query, keys)}
    held = []
    for w in json.loads(row["data"])["windows"]:
        limit = limits.get(USAGE_LIMITS.get(w.get("key")))
        resets = w["resets_at"]
        if (
            limit is not None
            and w["used_percent"] >= limit
            and (resets is None or parse(resets) > now)
        ):
            held.append(w | {"limit": limit})
    return held
