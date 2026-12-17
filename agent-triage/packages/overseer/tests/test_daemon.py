import json
import logging
import sys
from datetime import timedelta
from types import SimpleNamespace

import pytest

from conftest import NOW, SLUG, add_pr, add_run
from triage_mcp.github import GraphQLError, RateLimited
from triage_overseer import claude, daemon, facts, github, store, triage


@pytest.fixture
def fakes(cfg, db, monkeypatch):
    """Fake the facts refresh, the open PR read and the run. Return the runs that `poll` made.

    A run of a number in `fail` raises `Failed`, and of a number in `stop` a `ClaudeError`.
    """
    made = SimpleNamespace(runs=[], reads=[], fail=set(), stop=set())
    monkeypatch.setattr(facts, "refresh", lambda db, cfg, client, now: None)
    monkeypatch.setattr(store, "now", lambda: NOW)

    def open_pr_files(client, slug):
        made.reads.append(slug)
        return []

    def run(db, cfg, client, token, slug, number, trigger, apply, open_prs):
        made.runs.append((number, trigger, apply))
        error = "cli: ClaudeError: Not logged in" if number in made.stop else None
        add_run(db, number, status="failed", trigger=trigger, started=NOW, error=error)
        if number in made.fail:
            raise triage.Failed(f"{slug}#{number}: boom")
        if number in made.stop:
            raise claude.ClaudeError("Not logged in")
        return 0

    monkeypatch.setattr(github, "open_pr_files", open_pr_files)
    monkeypatch.setattr(triage, "run", run)
    return made


def test_due_order(cfg, db):
    add_pr(db, 1, ready_at="2026-12-16T05:00:00Z")
    add_pr(db, 2, ready_at="2026-12-16T03:00:00Z")
    add_pr(db, 3, ready_at="2026-12-16T01:00:00Z")
    add_pr(db, 4, ready_at="2026-12-16T04:00:00Z")
    add_pr(db, 5, draft=1)
    add_pr(db, 6, repo="o/other")
    add_run(db, 3, head="o" * 40, started=NOW - timedelta(days=2))
    add_run(db, 4, status="failed")
    # By trigger, then by ready time: a retry waits for each first run, also of a newer PR. A
    # repository that is not in the config gets no run.
    due = [(pr["number"], trigger) for pr, trigger in daemon.due(db, cfg, NOW)]
    assert due == [(2, "first"), (1, "first"), (4, "retry"), (3, "head")]


def test_poll_runs_each_due_pr(cfg, db, fakes, caplog):
    for n in (1, 2, 3):
        add_pr(db, n)
    fakes.fail = {1}
    daemon.poll(db, cfg, None, "t", apply=True)
    assert fakes.runs == [(1, "first", True), (2, "first", True), (3, "first", True)]
    assert fakes.reads == [SLUG]
    assert "run failed: 'o/r#1: boom'" in caplog.text


def test_poll_stops_at_a_cli_error(cfg, db, fakes):
    for n in (1, 2):
        add_pr(db, n)
    fakes.stop = {1}
    with pytest.raises(claude.ClaudeError):
        daemon.poll(db, cfg, None, "t", apply=False)
    assert [r[0] for r in fakes.runs] == [1]


def test_budget_stops_runs(cfg, db, fakes, caplog):
    caplog.set_level(logging.INFO)
    for n in range(1, 6):
        add_pr(db, n)
    cfg.max_runs_per_hour, cfg.max_runs_per_day = 2, 3
    # A run 2 hours ago counts for the day only; a run 2 days ago counts for neither.
    add_run(db, 5, started=NOW - timedelta(hours=2))
    add_run(db, 5, started=NOW - timedelta(days=2))
    daemon.poll(db, cfg, None, "t", apply=False)
    assert [r[0] for r in fakes.runs] == [1, 2]
    assert "2 runs in the last hour (limit 2), 3 in the last 24 hours (limit 3)" in caplog.text
    fakes.runs.clear()
    cfg.max_runs_per_hour = 10
    daemon.poll(db, cfg, None, "t", apply=False)
    assert fakes.runs == []
    assert daemon.budget(db, cfg, NOW + timedelta(days=1, hours=2)) is None


def test_budget_ignores_interrupted_runs_and_cli_errors(cfg, db):
    add_pr(db)
    cfg.max_runs_per_hour = 2
    for error in ["interrupted", "cli: x", "cli: y"]:
        add_run(db, status="failed", error=error)
    add_run(db, status="failed", error="invalid output")
    assert daemon.budget(db, cfg, NOW) is None
    add_run(db, status="running")
    assert daemon.budget(db, cfg, NOW).startswith("2 runs in the last hour")


def test_a_pr_that_breaks_the_cli_waits_after_max_failures(cfg, db, fakes):
    # An old interrupted run makes both PRs `retry`, so #1 comes first.
    for n in (1, 2):
        add_pr(db, n)
        add_run(db, n, status="failed", started=NOW - timedelta(days=2), error="interrupted")
    fakes.stop = {1}
    # Each poll stops at #1. After `max_failures` tries, #1 is not due, and #2 gets its run.
    for _ in range(cfg.max_failures):
        with pytest.raises(claude.ClaudeError):
            daemon.poll(db, cfg, None, "t", apply=False)
    daemon.poll(db, cfg, None, "t", apply=False)
    assert [r[0] for r in fakes.runs] == [1] * cfg.max_failures + [2]
    # After `retriage_hours`, #1 is due again.
    later = NOW + timedelta(hours=cfg.retriage_hours)
    assert [(pr["number"], t) for pr, t in daemon.due(db, cfg, later)] == [
        (1, "retry"),
        (2, "retry"),
    ]


def test_apply_stored(cfg, db, fakes, monkeypatch):
    added = []

    def add_labels(client, slug, node_id, labels):
        added.append((node_id, labels))
        return ["docs"]

    monkeypatch.setattr(github, "add_labels", add_labels)
    labels = json.dumps([{"name": "bug", "by": None, "human": True}])
    add_pr(db, 1, labels=labels)
    add_pr(db, 2)
    add_pr(db, 3)
    new = {"new": ["bug", "docs", "impact: native", "area: core"], "applied": False, "missing": []}
    one = add_run(db, 1, labels=json.dumps(new))
    add_run(db, 2, labels=json.dumps(new | {"applied": True}))
    # A run of another head is not applied.
    add_run(db, 3, head="o" * 40, labels=json.dumps(new))
    daemon.poll(db, cfg, None, "t", apply=False)
    assert added == []
    daemon.poll(db, cfg, None, "t", apply=True)
    assert added == [("PR_1", ["docs", "area: core"])]
    found = json.loads(db.execute("SELECT labels FROM run WHERE id = ?", (one,)).fetchone()[0])
    assert found == new | {"applied": True, "missing": ["docs"]}
    daemon.poll(db, cfg, None, "t", apply=True)
    assert len(added) == 1


def test_a_failed_label_write_skips_only_its_pr(cfg, db, fakes, monkeypatch, caplog):
    def add_labels(client, slug, node_id, labels):
        if node_id == "PR_1":
            raise GraphQLError("Resource not accessible\x1b[2J")
        return []

    monkeypatch.setattr(github, "add_labels", add_labels)
    new = json.dumps({"new": ["docs"], "applied": False, "missing": []})
    add_pr(db, 1)
    add_pr(db, 2)
    one, two = add_run(db, 1, labels=new), add_run(db, 2, labels=new)
    daemon.apply_stored(db, cfg, None)
    applied = {r["id"]: json.loads(r["labels"])["applied"] for r in db.execute("SELECT * FROM run")}
    assert applied == {one: False, two: True}
    assert (
        "o/r#1: label write failed: GraphQLError('Resource not accessible\\x1b[2J')" in caplog.text
    )

    def stop(*args):
        raise RateLimited("x")

    monkeypatch.setattr(github, "add_labels", stop)
    with pytest.raises(RateLimited):
        daemon.apply_stored(db, cfg, None)


def test_interrupt(db):
    add_pr(db)
    running, ok = add_run(db, status="running"), add_run(db)
    daemon.interrupt(db)
    rows = {r["id"]: r for r in store.runs(db, SLUG, 1)}
    assert (rows[running]["status"], rows[running]["error"]) == ("failed", "interrupted")
    assert rows[running]["finished_at"] and rows[ok]["status"] == "ok"


class Stop(Exception):
    pass


def test_daemon_runs_the_assigner_after_each_facts_refresh(cfg, db, monkeypatch):
    calls = []
    assigner = SimpleNamespace(
        init=lambda db, cfg: calls.append("init"),
        sync=lambda db, cfg, now: calls.append("sync"),
        scheduled_draws=lambda db, cfg, now: calls.append("draws"),
    )
    monkeypatch.setitem(sys.modules, "triage_assigner", assigner)
    refreshes = iter([None, RuntimeError("GitHub is down"), None])
    runs = iter([None, claude.ClaudeError("Not logged in")])

    def refresh(db, cfg, client, now):
        calls.append("refresh")
        if error := next(refreshes):
            raise error

    def make_runs(db, cfg, client, token, apply):
        calls.append("runs")
        if error := next(runs):
            raise error

    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 3:
            raise Stop

    monkeypatch.setattr(facts, "refresh", refresh)
    monkeypatch.setattr(daemon, "make_runs", make_runs)
    with pytest.raises(Stop):
        daemon.daemon(db, cfg, None, "t", False, sleep=sleep)
    # A failed refresh skips the poll. A failed run step does not skip the assigner.
    assert calls == [
        *["init", "refresh", "runs", "sync", "draws"],
        "refresh",
        *["refresh", "runs", "sync", "draws"],
    ]
    assert sleeps == [600] * 3
