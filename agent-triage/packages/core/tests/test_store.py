import stat
from datetime import timedelta
from zoneinfo import ZoneInfo

import pytest

from conftest import NOW, SLUG, add_pr, add_run
from triage_core import store


def pr_row(db, number=1):
    return db.execute("SELECT * FROM pr WHERE number = ?", (number,)).fetchone()


def test_connect(cfg, db):
    path = store.path(cfg)
    assert path == cfg.var / "triage.sqlite"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert db.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
    assert db.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    assert db.isolation_level is None
    # A run needs its PR.
    with pytest.raises(Exception, match="FOREIGN KEY"):
        add_run(db)
    store.init(db)  # Again: the tables exist.


def test_init_adds_the_later_columns_to_an_old_pr_table(db):
    add_pr(db)
    for name in ("size_test", "size_generated"):
        db.execute(f"ALTER TABLE pr DROP COLUMN {name}")
    store.init(db)
    row = pr_row(db)
    assert row["size_test"] is None and row["size_generated"] is None


def test_write_rolls_back(db):
    add_pr(db)
    with pytest.raises(RuntimeError), store.write(db):
        db.execute("DELETE FROM pr")
        raise RuntimeError
    assert not db.in_transaction and pr_row(db) is not None


def test_times():
    assert store.ts(NOW) == "2026-12-17T12:00:00Z"
    assert store.ts(NOW.astimezone(ZoneInfo("Asia/Tokyo"))) == "2026-12-17T12:00:00Z"
    assert store.parse("2026-12-17T12:00:00Z") == NOW
    with pytest.raises(ValueError):
        store.parse("2026-12-17T12:00:00+01:00")


def test_classification_is_the_newest_ok_run_on_any_head(db):
    add_pr(db)
    assert store.classification(db, SLUG, 1) is None
    first = add_run(db, head="o" * 40)
    add_run(db, status="failed")
    assert store.classification(db, SLUG, 1)["id"] == first
    assert [r["id"] for r in store.runs(db, SLUG, 1)] == [first, first + 1]


@pytest.mark.parametrize(
    "pr,runs,state",
    [
        ({"state": "merged"}, [], (None, "the PR is merged")),
        ({"draft": 1}, [], (None, "the PR is a draft")),
        # The backlog is in scope: an old PR gets a first run too.
        ({"ready_at": "2020-01-01T00:00:00Z"}, [], ("first", "the PR has no run")),
        ({}, [], ("first", "the PR has no run")),
        ({}, [{"status": "failed", "head": "o" * 40}], ("retry", "the PR has no ok run")),
        ({}, [{"status": "failed"}] * 2, ("retry", "the PR has no ok run, and 2 failed")),
        ({}, [{"status": "failed"}] * 3, (None, "3 runs failed on the current head")),
        # Interrupted runs and failures of the CLI count for `retriage_hours` after their start.
        (
            {},
            [{"status": "failed", "error": e} for e in ["interrupted", "cli: x", "cli: y"]],
            (None, "3 runs failed on the current head"),
        ),
        (
            {},
            [
                *[
                    {"status": "failed", "error": e, "started": NOW - timedelta(hours=24)}
                    for e in ["interrupted", "cli: x", "cli: y"]
                ],
                {"status": "failed", "error": "z", "started": NOW - timedelta(days=30)},
            ],
            ("retry", "the PR has no ok run, and 1 failed"),
        ),
        ({}, [{"status": "running"}], (None, "run 1 is running")),
        ({}, [{}], (None, "run 1 classified the current head")),
        # A new head: a run is due `retriage_hours` after the start of the newest ok run.
        ({}, [{"head": "o" * 40, "started": NOW - timedelta(hours=24)}], ("head", "run 1")),
        (
            {},
            [{"head": "o" * 40, "started": NOW - timedelta(hours=23)}],
            (None, "run 1 classified another head; a run is due at 2026-12-17T13:00:00Z"),
        ),
        # Failed runs on a new head do not stop the head trigger below the limit.
        (
            {},
            [{"head": "o" * 40, "started": NOW - timedelta(days=2)}, {"status": "failed"}],
            ("head", "run 1 classified another head"),
        ),
    ],
)
def test_run_state(cfg, db, pr, runs, state):
    add_pr(db, **pr)
    for r in runs:
        add_run(db, **r)
    trigger, reason = store.run_state(pr_row(db), store.runs(db, SLUG, 1), cfg, NOW)
    assert trigger == state[0] and reason.startswith(state[1]), reason


def test_is_failure(cfg, db):
    add_pr(db)
    hours = timedelta(hours=cfg.retriage_hours)
    for error in ["interrupted", "cli: ClaudeError: Not logged in", "invalid output", None]:
        add_run(db, status="failed", error=error)
    add_run(db)
    # A git error before the model.
    add_run(db, status="failed", error="CalledProcessError: x", system_prompt=None)
    runs = store.runs(db, SLUG, 1)
    assert [store.is_failure(r, cfg, NOW) for r in runs] == [True, True, True, True, False, True]
    # After `retriage_hours`, only the ordinary failures count.
    later = NOW + hours
    assert [store.is_failure(r, cfg, later) for r in runs] == [
        False,
        False,
        True,
        True,
        False,
        False,
    ]
