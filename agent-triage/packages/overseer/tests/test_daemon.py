import contextlib
import json
import logging
import signal
import threading
import time
from datetime import timedelta
from types import SimpleNamespace

import pytest

import triage_assigner
from conftest import NOW, SLUG, add_pr, add_run, add_usage
from triage_core import store
from triage_mcp.github import GraphQLError, RateLimited
from triage_overseer import claude, daemon, docs, facts, github, triage, usage

# `fakes` replaces it.
UPDATE = usage.update


@pytest.fixture(autouse=True)
def fresh_docs(monkeypatch):
    """The docs are up to date, so that the daemon does not use the network."""
    monkeypatch.setattr(docs, "stale", lambda cfg, now: False)


def set_runs(db, cfg, n: int) -> None:
    """Set the `max_concurrent_runs` setting."""
    triage_assigner.init(db, cfg)
    triage_assigner.set_settings(db, {"max_concurrent_runs": n}, "test")


@pytest.fixture
def fakes(cfg, db, monkeypatch):
    """Fake the facts refresh and the run. Return the runs that `poll` made.

    A run calls `hook` with its number first. A run of a number in `fail` raises `Failed`, and of
    a number in `stop` a `ClaudeError`. The tests of the run order make one run at a time.
    """
    made = SimpleNamespace(runs=[], fail=set(), stop=set(), hook=lambda number: None)
    set_runs(db, cfg, 1)
    monkeypatch.setattr(facts, "refresh", lambda db, cfg, client, now: None)
    monkeypatch.setattr(store, "now", lambda: NOW)
    monkeypatch.setattr(daemon, "_held", False)
    monkeypatch.setattr(usage, "update", lambda db, last: None)

    def run(db, cfg, client, token, slug, number, trigger, apply):
        made.runs.append((number, trigger, apply))
        made.hook(number)
        error = "cli: ClaudeError: Not logged in" if number in made.stop else None
        add_run(db, number, status="failed", trigger=trigger, started=NOW, error=error)
        if number in made.fail:
            raise triage.Failed(f"{slug}#{number}: boom")
        if number in made.stop:
            raise claude.ClaudeError("Not logged in")
        return 0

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


def request(db, number, at):
    db.execute(
        "INSERT INTO request (repo, number, actor, at) VALUES (?, ?, 'alice', ?)",
        (SLUG, number, at),
    )


def test_requested_runs_go_first(cfg, db):
    add_pr(db, 1, ready_at="2026-12-16T01:00:00Z")
    for n in (2, 3, 4):
        add_pr(db, n, draft=int(n == 2))
    add_run(db, 3)
    add_run(db, 4, status="running")
    # A draft and a classified PR get a manual run, the oldest request first. A PR with a running
    # run waits.
    request(db, 2, "2026-12-17T02:00:00Z")
    request(db, 3, "2026-12-17T01:00:00Z")
    request(db, 4, "2026-12-17T00:00:00Z")
    due = [(pr["number"], trigger) for pr, trigger in daemon.due(db, cfg, NOW)]
    assert due == [(3, "manual"), (2, "manual"), (1, "first")]


def test_a_manual_run_deletes_its_request(cfg, db, fakes):
    for n in (1, 2, 3):
        add_pr(db, n)
        request(db, n, "2026-12-17T00:00:00Z")
    fakes.fail = {2}
    fakes.stop = {3}
    with pytest.raises(claude.ClaudeError):
        daemon.poll(db, cfg, None, "t", apply=False)
    assert fakes.runs == [(1, "manual", False), (2, "manual", False), (3, "manual", False)]
    # An error that stops the poll deletes the request too, so a request gives one run.
    assert db.execute("SELECT * FROM request").fetchall() == []
    # Manual runs have no budget and do not count.
    assert daemon.budget(db, cfg, NOW) is None
    # The next poll makes no manual run: the failed PRs are `retry`.
    fakes.runs.clear()
    fakes.stop = set()
    daemon.poll(db, cfg, None, "t", apply=False)
    assert fakes.runs == [(1, "retry", False), (2, "retry", False), (3, "retry", False)]


def test_a_poll_deletes_the_requests_of_prs_that_are_not_open(cfg, db, fakes):
    for n, state in ((1, "open"), (2, "closed"), (3, "merged")):
        add_pr(db, n, state=state)
        request(db, n, "2026-12-17T00:00:00Z")
    daemon.make_runs(db, cfg, None, "t", False, None)
    # #2 and #3 get no run, and their requests are gone.
    assert fakes.runs == [(1, "manual", False)]
    assert store.requests(db) == {}


def test_poll_runs_each_due_pr(cfg, db, fakes, caplog):
    for n in (1, 2, 3):
        add_pr(db, n)
    fakes.fail = {1}
    caplog.set_level(logging.INFO)
    daemon.poll(db, cfg, None, "t", apply=True)
    assert fakes.runs == [(1, "first", True), (2, "first", True), (3, "first", True)]
    # The fake runs end as failed, and `triage.run` logs each run.
    assert caplog.messages[-1] == "poll: 3 runs in 0 s: 3 failed"


def test_poll_stops_at_a_cli_error(cfg, db, fakes):
    for n in (1, 2):
        add_pr(db, n)
    fakes.stop = {1}
    with pytest.raises(claude.ClaudeError):
        daemon.poll(db, cfg, None, "t", apply=False)
    assert [r[0] for r in fakes.runs] == [1]


def test_budget_stops_retry_and_head_runs(cfg, db, fakes, caplog):
    caplog.set_level(logging.INFO)
    for n in range(1, 6):
        add_pr(db, n)
        add_run(db, n, status="failed", trigger="retry", started=NOW - timedelta(days=2))
    add_pr(db, 6)
    cfg.max_runs_per_hour, cfg.max_runs_per_day = 2, 3
    # A head run 2 hours ago counts for the day only. First and manual runs never count.
    add_pr(db, 7)
    add_run(db, 7, trigger="head", started=NOW - timedelta(hours=2))
    add_run(db, 7, trigger="first")
    add_run(db, 7, trigger="manual")
    daemon.poll(db, cfg, None, "t", apply=False)
    assert [r[:2] for r in fakes.runs] == [(6, "first"), (1, "retry"), (2, "retry")]
    assert (
        "2 retry and head runs in the last hour (limit 2), 3 in the last 24 hours (limit 3)"
        in caplog.text
    )
    fakes.runs.clear()
    cfg.max_runs_per_hour = 10
    daemon.poll(db, cfg, None, "t", apply=False)
    assert fakes.runs == []
    assert daemon.budget(db, cfg, NOW + timedelta(days=1, hours=2)) is None


def test_budget_ignores_interrupted_runs_and_cli_errors(cfg, db):
    add_pr(db)
    cfg.max_runs_per_hour = 2
    for error in ["interrupted", "cli: x", "cli: y"]:
        add_run(db, status="failed", trigger="retry", error=error)
    add_run(db, status="failed", trigger="head", error="invalid output")
    assert daemon.budget(db, cfg, NOW) is None
    add_run(db, status="running", trigger="retry")
    assert daemon.budget(db, cfg, NOW).startswith("2 retry and head runs in the last hour")


@pytest.mark.parametrize(
    "session,weekly,read_at,resets_at,held",
    [
        (80, 10, NOW, "2026-12-17T14:00:00Z", True),
        (10, 95, NOW, "2026-12-17T14:00:00Z", True),
        (80, 10, NOW, None, True),
        (79.5, 89, NOW, "2026-12-17T14:00:00Z", False),
        # A past reset time, or a stale read, does not hold the runs.
        (100, 100, NOW, "2026-12-17T11:00:00Z", False),
        (100, 100, NOW - timedelta(minutes=31), "2026-12-17T14:00:00Z", False),
    ],
)
def test_usage_limits_hold_each_run(cfg, db, fakes, session, weekly, read_at, resets_at, held):
    triage_assigner.init(db, cfg)
    add_pr(db, 1)
    add_pr(db, 2)
    add_run(db, 2, status="failed", started=NOW - timedelta(days=2))
    add_usage(db, session, weekly, read_at, resets_at)
    daemon.make_runs(db, cfg, None, "t", False, None)
    # The `Fable only` window at 100% has no limit.
    assert [r[:2] for r in fakes.runs] == ([] if held else [(1, "first"), (2, "retry")])


def test_poll_reads_the_usage(cfg, db, fakes, monkeypatch):
    triage_assigner.init(db, cfg)
    add_pr(db)
    window = {"key": "primary", "label": "Session", "used_percent": 100, "resets_at": None}
    monkeypatch.setattr(usage, "update", UPDATE)
    monkeypatch.setattr(usage, "read", lambda run: {"windows": [window]})
    reads = []
    monkeypatch.setattr(facts, "refresh", lambda *args: reads.append("refresh"))
    monkeypatch.setattr(usage, "read", lambda run: reads.append("usage") or {"windows": [window]})
    daemon.poll(db, cfg, None, "t", apply=False)
    assert db.execute("SELECT read_at FROM usage").fetchone()[0] == store.ts(NOW)
    assert fakes.runs == []
    # One read before the refresh and one after the runs.
    assert reads == ["usage", "refresh", "usage"]
    window["used_percent"] = 10
    daemon.poll(db, cfg, None, "t", apply=False)
    assert [r[0] for r in fakes.runs] == [1]


def test_no_usage_read_holds_no_run(cfg, db, fakes):
    add_pr(db)
    daemon.make_runs(db, cfg, None, "t", False, None)
    assert [r[0] for r in fakes.runs] == [1]


def test_usage_state_is_logged_once_per_poll(cfg, db, fakes, caplog):
    caplog.set_level(logging.INFO)
    triage_assigner.init(db, cfg)
    triage_assigner.set_settings(db, {"max_weekly_percent": 50}, "alice")
    add_pr(db)
    add_usage(db, weekly=50)
    daemon.make_runs(db, cfg, None, "t", False, None)
    held = "runs held at the usage limits: Weekly 50% (limit 50%) until 2026-12-17T14:00:00Z"
    # The header gives the state, and the check before the run does not log it again.
    assert caplog.messages == [f"poll: 1 open PR, 1 run due (1 first); {held}"]
    assert fakes.runs == []
    caplog.clear()
    add_usage(db, weekly=49)
    daemon.make_runs(db, cfg, None, "t", False, None)
    assert caplog.messages[0] == (
        "poll: 1 open PR, 1 run due (1 first); under the usage limits (Session 10%, Weekly 49%)"
    )
    assert "runs go on" not in caplog.text
    # A change during a poll is logged once.
    caplog.clear()
    add_pr(db, 2)

    def hook(number):
        with contextlib.closing(store.connect(store.path(cfg))) as other:
            add_usage(other, weekly=50)

    fakes.hook = hook
    daemon.make_runs(db, cfg, None, "t", False, None)
    # #2 runs, then the limit holds the retry of #1.
    assert [r[0] for r in fakes.runs] == [1, 2]
    assert caplog.text.count(held) == 1


def test_the_daemon_reads_the_usage_again_between_runs(cfg, db, fakes, monkeypatch):
    triage_assigner.init(db, cfg)
    for n in range(1, 6):
        add_pr(db, n)
    clock, reads = [NOW], []
    monkeypatch.setattr(store, "now", lambda: clock[0])

    def update(db, last):
        reads.append(clock[0] - NOW)
        add_usage(db, weekly=95 if len(reads) == 3 else 10, read_at=clock[0])

    monkeypatch.setattr(usage, "update", update)

    def hook(number):
        clock[0] += timedelta(seconds=20)

    fakes.hook = hook
    read_usage = daemon.usage_reader(db)
    read_usage(True)
    daemon.make_runs(db, cfg, None, "t", False, None, read_usage)
    # A run starts each 20 seconds, and a read 30 seconds or more old is read again. The third read
    # is over the weekly limit, so #5 waits.
    assert reads == [timedelta(seconds=s) for s in (0, 40, 80)]
    assert [r[0] for r in fakes.runs] == [1, 2, 3, 4]


def test_a_slow_usage_read_does_not_hold_each_run(cfg, db, fakes, monkeypatch):
    clock, reads = [NOW], []
    monkeypatch.setattr(store, "now", lambda: clock[0])

    def update(db, last):
        reads.append(clock[0])
        clock[0] += timedelta(seconds=usage.TIMEOUT)
        return "codexbar took over 60 s"

    monkeypatch.setattr(usage, "update", update)
    for n in range(1, 6):
        add_pr(db, n)
    daemon.make_runs(db, cfg, None, "t", False, None, daemon.usage_reader(db))
    assert len(fakes.runs) == 5 and len(reads) == 1


def test_first_runs_have_no_budget_and_max_runs_stops(cfg, db, fakes):
    for n in range(1, 5):
        add_pr(db, n)
    cfg.max_runs_per_hour = cfg.max_runs_per_day = 0
    daemon.make_runs(db, cfg, None, "t", False, 2)
    assert [r[0] for r in fakes.runs] == [1, 2]
    # #1 and #2 failed, so they are retry runs, which the budget stops.
    daemon.make_runs(db, cfg, None, "t", False, None)
    assert [r[0] for r in fakes.runs] == [1, 2, 3, 4]
    fakes.runs.clear()
    cfg.max_runs_per_hour = cfg.max_runs_per_day = 10
    daemon.poll(db, cfg, None, "t", apply=False, max_runs=1)
    assert [r[:2] for r in fakes.runs] == [(1, "retry")]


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


# The longest wait of a test thread. A broken build fails at it and does not hang.
WAIT = 5


@pytest.mark.parametrize("limit", [1, 2, 3])
@pytest.mark.parametrize("flag", [False, True])
def test_runs_are_made_with_max_concurrent_runs_at_once(cfg, db, fakes, limit, flag):
    """The setting, or the `parallel` argument in place of it, bounds the runs in flight."""
    for n in range(1, 7):
        add_pr(db, n)
    set_runs(db, cfg, 1 if flag else limit)
    # Each run waits for `limit - 1` others, so the runs must overlap to finish.
    barrier = threading.Barrier(limit, timeout=WAIT)
    lock, active, high = threading.Lock(), [0], [0]

    def hook(number):
        with lock:
            active[0] += 1
            high[0] = max(high[0], active[0])
        barrier.wait()
        with lock:
            active[0] -= 1

    fakes.hook = hook
    parallel = limit if flag else None
    daemon.make_runs(db, cfg, None, "t", False, None, parallel=parallel)
    assert sorted(r[0] for r in fakes.runs) == [1, 2, 3, 4, 5, 6]
    assert high[0] == limit


def test_the_budget_counts_runs_in_flight(cfg, db, fakes, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    for n in (1, 2):
        add_pr(db, n)
        add_run(db, n, status="failed", started=NOW - timedelta(days=2))
    set_runs(db, cfg, 2)
    cfg.max_runs_per_hour = 1
    # The run of #1 has no row until the budget check of #2 is done.
    checks, checked = [], threading.Event()
    real_budget = daemon.budget

    def budget(*args):
        checks.append(counts := real_budget(*args))
        if len(checks) == 2:
            checked.set()
        return counts

    fakes.hook = lambda number: checked.wait(WAIT)
    monkeypatch.setattr(daemon, "budget", budget)
    daemon.make_runs(db, cfg, None, "t", False, None)
    assert [r[:2] for r in fakes.runs] == [(1, "retry")]
    assert "1 retry and head runs in the last hour (limit 1)" in caplog.text


def test_a_stop_error_lets_the_runs_in_flight_finish(cfg, db, fakes, monkeypatch, caplog):
    for n in (1, 2, 3):
        add_pr(db, n)
    set_runs(db, cfg, 2)
    fakes.stop = {1}
    futures, started, finished = [], threading.Event(), []

    class Pool(daemon.ThreadPoolExecutor):
        def submit(self, fn, *args):
            futures.append(super().submit(fn, *args))
            return futures[-1]

    def hook(number):
        if number == 1:
            # #1 raises its stop error while #2 runs.
            assert started.wait(WAIT)
            return
        started.set()
        done = threading.Event()
        futures[0].add_done_callback(lambda f: done.set())
        assert done.wait(WAIT)
        finished.append(number)
        raise RateLimited("x")

    fakes.hook = hook
    monkeypatch.setattr(daemon, "ThreadPoolExecutor", Pool)
    with pytest.raises(claude.ClaudeError, match="Not logged in"):
        daemon.make_runs(db, cfg, None, "t", False, None)
    # #2 finished after the stop, and #3 did not start.
    assert sorted(r[0] for r in fakes.runs) == [1, 2] and finished == [2]
    assert "another error while the runs stopped: RateLimited('x')" in caplog.text


@pytest.mark.parametrize("prs", [2, 3])
def test_ctrl_c_stops_the_runs_in_flight_at_once(cfg, db, monkeypatch, caplog, prs):
    """Ctrl-C sets `claude.STOP`, and the runs in flight stop as `claude.run` does.

    With 2 PRs, all runs are handed out at Ctrl-C; with 3, one waits.
    """
    for n in range(1, prs + 1):
        add_pr(db, n)
    set_runs(db, cfg, 2)
    monkeypatch.setattr(claude, "STOP", threading.Event())
    started = threading.Barrier(2, timeout=WAIT)

    def run(db, cfg, client, token, slug, number, trigger, apply):
        add_run(db, number, status="running")
        # The signal goes to a worker thread, as it can at Ctrl-C.
        if started.wait() == 0:
            signal.pthread_kill(threading.get_ident(), signal.SIGINT)
        if claude.STOP.wait(WAIT):
            raise claude.Stopped

    monkeypatch.setattr(triage, "run", run)
    start = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        daemon.make_runs(db, cfg, None, "t", False, None)
    assert time.monotonic() - start < 1
    rows = db.execute("SELECT number, status FROM run ORDER BY number")
    assert [tuple(r) for r in rows] == [
        (1, "running"),
        (2, "running"),
    ]
    assert "another error" not in caplog.text
    daemon.interrupt(db)
    assert {r["error"] for r in db.execute("SELECT * FROM run")} == {store.INTERRUPTED}


def test_the_runs_in_progress_are_logged(cfg, db, fakes, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(daemon, "PROGRESS_SECONDS", 0)
    add_pr(db, 1)
    fakes.hook = lambda number: time.sleep(3 * daemon.TICK)
    daemon.make_runs(db, cfg, None, "t", False, None)
    assert any(m.startswith("1 run in progress: o/r#1 (") for m in caplog.messages)


def test_a_request_goes_next_and_a_failed_run_waits_for_the_next_poll(cfg, db, fakes):
    for n in range(1, 5):
        add_pr(db, n)
    fakes.fail = {1}

    def hook(number):
        # In the run of #2: requests of #1, which had its run, and of #4, which waits for one.
        if len(fakes.runs) == 2:
            with contextlib.closing(store.connect(store.path(cfg))) as own:
                for n in (1, 4):
                    request(own, n, store.ts(NOW))

    fakes.hook = hook
    daemon.make_runs(db, cfg, None, "t", False, None)
    assert [r[:2] for r in fakes.runs] == [
        *[(1, "first"), (2, "first"), (1, "manual"), (4, "manual"), (3, "first")]
    ]


def test_a_request_of_a_pr_in_flight_waits_for_its_run(cfg, db, fakes):
    for n in (1, 2):
        add_pr(db, n)
    set_runs(db, cfg, 2)
    active, overlaps, second = set(), [], threading.Event()

    def hook(number):
        overlaps.append(number in active)
        active.add(number)
        if len(fakes.runs) > 2:
            return
        if number == 1:
            # #2 ends after the request, with #1 in flight, so a worker is free.
            with contextlib.closing(store.connect(store.path(cfg))) as own:
                request(own, 1, store.ts(NOW))
            second.set()
            time.sleep(3 * daemon.TICK)
        else:
            second.wait(WAIT)
        active.discard(number)

    fakes.hook = hook
    daemon.make_runs(db, cfg, None, "t", False, None)
    # No other run is due when the request comes. It gets its run in the same poll.
    assert sorted(r[:2] for r in fakes.runs) == [(1, "first"), (1, "manual"), (2, "first")]
    assert not any(overlaps)


def test_max_runs_counts_the_runs_handed_out(cfg, db, fakes):
    for n in range(1, 6):
        add_pr(db, n)
    set_runs(db, cfg, 2)
    daemon.make_runs(db, cfg, None, "t", False, 3)
    assert sorted(r[0] for r in fakes.runs) == [1, 2, 3]


def test_apply_stored(cfg, db, fakes, monkeypatch):
    added = []

    def add_labels(client, slug, node_id, labels):
        added.append((node_id, labels))
        return ["docs"]

    monkeypatch.setattr(github, "add_labels", add_labels)
    # The labels of the PR come from GitHub at the write, not from the `pr` row.
    monkeypatch.setattr(github, "pr_labels", lambda client, pr_id: ["bug"])
    add_pr(db, 1)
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


def test_apply_stored_adds_the_labels_of_a_dismissal(cfg, db, fakes, monkeypatch):
    add_pr(db, 1)
    old = {"new": ["docs"], "applied": False, "missing": []}
    run = add_run(db, 1, labels=json.dumps(old))
    added = []

    def add_labels(client, slug, node_id, labels):
        added.append(labels)
        if len(added) == 1:
            # A maintainer dismisses the injection verdict during the write.
            new = json.dumps(old | {"new": ["docs", "area: core"]})
            db.execute("INSERT INTO dismissal VALUES (?, 'alice', 'at', ?)", (run, new))
        return []

    monkeypatch.setattr(github, "add_labels", add_labels)
    monkeypatch.setattr(github, "pr_labels", lambda client, pr_id: [])
    for _ in range(3):
        daemon.apply_stored(db, cfg, None)
    assert added == [["docs"], ["docs", "area: core"]]
    found = [db.execute(f"SELECT labels FROM {t}").fetchone()[0] for t in ("run", "dismissal")]
    assert [json.loads(x)["applied"] for x in found] == [True, True]


def test_a_failed_label_write_skips_only_its_pr(cfg, db, fakes, monkeypatch, caplog):
    def add_labels(client, slug, node_id, labels):
        if node_id == "PR_1":
            raise GraphQLError("Resource not accessible\x1b[2J")
        return []

    monkeypatch.setattr(github, "add_labels", add_labels)
    monkeypatch.setattr(github, "pr_labels", lambda client, pr_id: [])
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


def test_the_daemon_ends_a_run_whose_end_was_not_written(cfg, db, fakes, monkeypatch):
    add_pr(db)
    add_run(db, status="running")
    monkeypatch.setattr(usage, "update", lambda db, last: None)
    monkeypatch.setattr(facts, "refresh", lambda *args: None)

    def sleep(seconds):
        raise Stop

    with pytest.raises(Stop):
        daemon.daemon(db, cfg, None, "t", False, sleep=sleep)
    assert store.runs(db, SLUG, 1)[0]["error"] == "interrupted"


def test_daemon_loop(cfg, db, monkeypatch):
    calls = []
    assigner = SimpleNamespace(
        init=lambda db, cfg: calls.append("init"),
        sync=lambda db, cfg, now: calls.append("sync"),
        scheduled_dispatches=lambda db, cfg, now: calls.append("dispatches"),
    )
    monkeypatch.setattr(daemon, "triage_assigner", assigner)
    usage_errors = []

    def update(db, last):
        usage_errors.append(last)
        calls.append("usage")
        return "codexbar is not on PATH"

    monkeypatch.setattr(usage, "update", update)
    # The refresh of the docs raises, then does not get one doc. The loop goes on.
    stale = iter([True, False, True, False])
    monkeypatch.setattr(docs, "stale", lambda cfg, now: next(stale))

    def build(cfg):
        calls.append("docs")
        if calls.count("docs") == 1:
            raise RuntimeError("no disk space")
        return ["gl"]

    monkeypatch.setattr(docs, "build", build)
    refreshes = iter([None, None, RuntimeError("GitHub is down"), *[None] * 4])
    runs = iter([None, claude.ClaudeError("Not logged in"), None])

    def refresh(db, cfg, client, now):
        calls.append("refresh")
        if error := next(refreshes):
            raise error

    def make_runs(db, cfg, client, token, apply, max_runs, read_usage):
        calls.append("runs")
        assert max_runs is None
        if error := next(runs):
            raise error

    clock = [NOW]
    monkeypatch.setattr(store, "now", lambda: clock[0])

    def sleep(seconds):
        assert seconds == cfg.poll_minutes * 60
        clock[0] += timedelta(seconds=seconds)
        calls.append("sleep")
        if calls.count("sleep") == 4:
            raise Stop

    monkeypatch.setattr(facts, "refresh", refresh)
    monkeypatch.setattr(daemon, "make_runs", make_runs)
    asleep = []

    def sleep_and_look(seconds):
        row = db.execute("SELECT * FROM daemon").fetchone()
        minutes = (store.parse(row["due"]) - store.parse(row["at"])).total_seconds() / 60
        asleep.append((row["step"], minutes, row["failed"]))
        sleep(seconds)

    with pytest.raises(Stop):
        daemon.daemon(db, cfg, None, "t", False, sleep=sleep_and_look)
    # A failed step shows until it ends with no error.
    assert asleep == [
        ("sleep", cfg.poll_minutes, '["docs"]'),
        ("sleep", cfg.poll_minutes, '["PRs", "docs"]'),
        ("sleep", cfg.poll_minutes, '["docs", "runs"]'),
        ("sleep", cfg.poll_minutes, '["docs"]'),
    ]
    row = db.execute("SELECT step, due, started_at FROM daemon").fetchone()
    assert tuple(row) == ("stopped", None, store.ts(NOW))
    # A failed refresh skips the runs and the assigner. A failed run step does not skip the
    # assigner. The Claude usage is read before and after the runs, with the error of the previous
    # read.
    assert calls == [
        *["init", "docs", "usage", "refresh", "runs", "usage"],
        *["refresh", "sync", "dispatches", "sleep"],
        *["usage", "refresh", "sleep"],
        *["docs", "usage", "refresh", "runs", "usage", "refresh", "sync", "dispatches", "sleep"],
        *["usage", "refresh", "runs", "usage", "refresh", "sync", "dispatches", "sleep"],
    ]
    assert usage_errors == [None] + ["codexbar is not on PATH"] * 6


def test_the_dispatches_wait_for_the_first_runs(cfg, db, fakes, monkeypatch):
    calls, noop = [], lambda *args: None
    assigner = SimpleNamespace(
        init=noop, sync=noop, scheduled_dispatches=lambda *args: calls.append("dispatches")
    )
    monkeypatch.setattr(daemon, "triage_assigner", assigner)
    monkeypatch.setattr(usage, "update", noop)
    # No run is made, as while a usage limit holds the runs.
    monkeypatch.setattr(daemon, "make_runs", noop)
    add_pr(db, 1)
    add_pr(db, 2)
    add_run(db, 2, status="failed")

    def sleep(seconds):
        calls.append("sleep")
        if calls.count("sleep") == 2:
            raise Stop
        add_run(db, 1)

    # The retry of #2 stays due. It does not hold the dispatches.
    with pytest.raises(Stop):
        daemon.daemon(db, cfg, None, "t", False, sleep=sleep)
    assert calls == ["sleep", "dispatches", "sleep"]


def test_daemon_sleeps_when_the_budget_blocks_the_next_run(cfg, db, fakes, monkeypatch):
    noop = lambda *args: None  # noqa: E731
    assigner = SimpleNamespace(
        init=noop, sync=noop, scheduled_dispatches=noop, settings=triage_assigner.settings
    )
    monkeypatch.setattr(daemon, "triage_assigner", assigner)
    monkeypatch.setattr(usage, "update", noop)
    for n in (1, 2, 3):
        add_pr(db, n)
    add_run(db, 3, status="failed", started=NOW - timedelta(days=2))
    cfg.max_runs_per_hour = 0

    def sleep(seconds):
        raise Stop

    # The first runs have no budget. The retry run of #3 is due, but the budget blocks it.
    with pytest.raises(Stop):
        daemon.daemon(db, cfg, None, "t", False, sleep=sleep)
    assert [r[:2] for r in fakes.runs] == [(1, "first"), (2, "first")]
    assert [(pr["number"], t) for pr, t in daemon.due(db, cfg, NOW)] == [
        (1, "retry"),
        (2, "retry"),
        (3, "retry"),
    ]


def test_each_run_handed_out_is_a_check_in(cfg, db, fakes, monkeypatch):
    triage_assigner.init(db, cfg)
    monkeypatch.setattr(usage, "update", lambda *args: None)
    steps = []
    checker = daemon.checker

    def spy(db, cfg):
        check_in = checker(db, cfg)
        return lambda step, failed=(): (steps.append(step), check_in(step, failed))

    monkeypatch.setattr(daemon, "checker", spy)
    for n in (1, 2):
        add_pr(db, n)

    def sleep(seconds):
        raise Stop

    with pytest.raises(Stop):
        daemon.daemon(db, cfg, None, "t", False, sleep=sleep)
    assert steps == ["PRs", "runs", "runs", "runs", "dispatches", "sleep", None]


def test_a_failed_check_in_does_not_stop_the_daemon(cfg, db, caplog):
    db.execute("DROP TABLE daemon")
    daemon.checker(db, cfg)("runs")
    assert "the check-in of the daemon failed" in caplog.text
