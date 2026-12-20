"""Fixtures of the assigner tests: a config, a database, and makers of `pr` and `run` rows."""

import json
from datetime import UTC, datetime

import pytest

import triage_assigner as assigner
from triage_core import store
from triage_core.config import Config, Repo, Reviewer, Tag, Web

REPO = "o/r"

# The `[defaults]` of DESIGN.md, "Config".
DEFAULTS = {
    "queue_limit": 3,
    "dispatch_hour": 3,
    "expire_days": 0,
    "tier_maintainer_bug": 6,
    "tier_maintainer_enhancement": 5,
    "tier_webgpu_bug": 4,
    "tier_webgpu_enhancement": 3,
    "tier_native_bug": 2,
    "tier_native_enhancement": 1,
    "size_half": 400,
    "size_floor": 0,
    "author_floor": 0.5,
    "author_half": 3,
    "concurrency_half": 2,
    "wait_days": 14,
    "wait_cap": 3,
    "max_session_percent": 80,
    "max_weekly_percent": 90,
}


@pytest.fixture
def now() -> datetime:
    return datetime(2026, 12, 17, 12, tzinfo=UTC)


@pytest.fixture
def cfg(tmp_path) -> Config:
    """Write reviewers `alice` and `bob`, and `dan` with no write access."""
    tags = [
        Tag("crash", "A crash."),
        Tag("type: bug", "A fix.", field="type.bug"),
        Tag("type: enhancement", "Not a fix.", field="type.enhancement"),
        Tag("impact: webgpu impls", "WebGPU.", field="webgpu.true", virtual=True),
        Tag("impact: native", "Native.", field="webgpu.false", virtual=True),
    ]
    return Config(
        root=tmp_path,
        repos=[Repo(REPO, tags=tags)],
        readable=[REPO],
        defaults=dict(DEFAULTS),
        web=Web("https://triage.test", "client"),
        reviewers=[
            Reviewer("alice", timezone="UTC"),
            Reviewer("Bob", timezone="Asia/Tokyo"),
            Reviewer("dan", write=False, timezone="America/New_York"),
        ],
    )


@pytest.fixture
def db(cfg):
    """A database with the overseer and the assigner tables."""
    db = store.connect(store.path(cfg))
    store.init(db)
    assigner.init(db, cfg)
    yield db
    db.close()


@pytest.fixture
def add_pr(db):
    """Insert a `pr` row: an open contributor PR by `carol` that is ready since 2026-12-10."""

    def add(number: int, **over):
        row = {
            "repo": REPO,
            "number": number,
            "node_id": f"PR_{number}",
            "title": f"PR {number}",
            "url": f"https://github.com/{REPO}/pull/{number}",
            "author": "carol",
            "author_class": "contributor",
            "author_merged": 3,
            "size": 400,
            "state": "open",
            "draft": 0,
            "ready_at": "2026-12-10T12:00:00Z",
            "head_sha": "h",
            "base_ref": "trunk",
            "labels": [],
            "assignees": [],
            "reviews": [],
            "requests": [],
            "files": [],
            "updated_at": "2026-12-10T12:00:00Z",
            "seen_at": "2026-12-17T12:00:00Z",
        } | over
        for k in ("labels", "assignees", "reviews", "requests", "files"):
            row[k] = json.dumps(row[k])
        names = ", ".join(row)
        marks = ", ".join("?" * len(row))
        sets = ", ".join(f"{k} = excluded.{k}" for k in row)
        db.execute(
            f"INSERT INTO pr ({names}) VALUES ({marks})"
            f" ON CONFLICT (repo, number) DO UPDATE SET {sets}",
            tuple(row.values()),
        )
        return db.execute(
            "SELECT * FROM pr WHERE repo = ? AND number = ?", (REPO, number)
        ).fetchone()

    return add


@pytest.fixture
def add_run(db):
    """Insert a `run` row of a PR: by default `ok`, a webgpu bug with no injection.

    `webgpu=None` leaves the `webgpu` field out.
    """

    def add(number: int, *, status="ok", head="h", type="bug", webgpu=True, injection=False):
        output = None
        if status == "ok":
            output = {
                "injection": {
                    "verdict": injection,
                    "quote": "ignore the rules" if injection else "",
                },
                "type": {"value": type, "confidence": "high", "reason": "r"},
            }
            if webgpu is not None:
                output["webgpu"] = {"verdict": webgpu, "confidence": "high", "reason": "r"}
        cur = db.execute(
            "INSERT INTO run (repo, number, head_sha, trigger, status, started_at, model, effort,"
            " output, error) VALUES (?, ?, ?, 'first', ?, '2026-12-16T00:00:00Z', 'm', 'e', ?, ?)",
            (
                REPO,
                number,
                head,
                status,
                json.dumps(output) if output else None,
                "boom" if status == "failed" else None,
            ),
        )
        return db.execute("SELECT * FROM run WHERE id = ?", (cur.lastrowid,)).fetchone()

    return add
