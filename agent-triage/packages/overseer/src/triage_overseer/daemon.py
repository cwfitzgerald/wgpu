"""The poll and the daemon loop. See DESIGN.md, "Processes" and "Runs"."""

import contextlib
import json
import logging
import sqlite3
import time
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timedelta

import triage_assigner

from . import claude, facts, github, store, triage, usage
from .config import Config

log = logging.getLogger(__name__)


# The run order of the triggers. A `manual` run of the daemon comes from a `request` row.
TRIGGER_RANK = {"manual": 0, "first": 1, "retry": 2, "head": 3}
# The triggers that the run budget limits and counts.
BUDGETED = ("retry", "head")
# The most runs that one daemon loop hands out.
BATCH_RUNS = 10
# The age of the last usage read at which the daemon reads it again before a run.
USAGE_REREAD = timedelta(minutes=5)
# The longest time in seconds that `make_runs` blocks. Python runs the handler of a SIGINT that a
# worker thread gets only in the main thread, and only when it wakes.
TICK = 0.1
# True while the usage limits hold the runs, so that only a change is logged.
_held = False


def interrupt(db: sqlite3.Connection) -> None:
    """Set each `running` run to `failed` with the error `store.INTERRUPTED`."""
    with store.write(db):
        db.execute(
            "UPDATE run SET status = 'failed', error = ?, finished_at = ? WHERE status = 'running'",
            (store.INTERRUPTED, store.ts(store.now())),
        )


def budget(
    db: sqlite3.Connection,
    cfg: Config,
    now: datetime,
    handed: Sequence[str] = (),
    last_id: int | None = None,
) -> str | None:
    """Return the run counts if a count is at its limit, else None.

    Only runs with a trigger of `BUDGETED` count, less the runs that `store.is_outage` matches.
    `handed` holds the start times (`store.ts`) of the budgeted runs that this poll handed out.
    Rows with an id over `last_id` are of these runs, so they do not count again.
    """
    day_start, hour_start = store.ts(now - timedelta(days=1)), store.ts(now - timedelta(hours=1))
    query = (
        "SELECT id, status, error, started_at FROM run WHERE started_at >= ?"
        f" AND trigger IN ({', '.join('?' * len(BUDGETED))})"
    )
    rows = db.execute(query, (day_start, *BUDGETED)).fetchall()
    old = [r for r in rows if last_id is None or r["id"] <= last_id]
    started = [r["started_at"] for r in old if not store.is_outage(r)]
    started += [t for t in handed if t >= day_start]
    hour = sum(t >= hour_start for t in started)
    day = len(started)
    if hour < cfg.max_runs_per_hour and day < cfg.max_runs_per_day:
        return None
    return (
        f"{hour} retry and head runs in the last hour (limit {cfg.max_runs_per_hour}),"
        f" {day} in the last 24 hours (limit {cfg.max_runs_per_day})"
    )


def usage_hold(db: sqlite3.Connection, now: datetime) -> str | None:
    """Return why the usage limits hold all runs (`store.usage_holds`), else None."""
    return (
        "; ".join(
            f"{w['label'] or w['key']} {w['used_percent']:g}% (limit {w['limit']}%)"
            f" until {w['resets_at'] or 'an unknown time'}"
            for w in store.usage_holds(db, now) or []
        )
        or None
    )


def _check_usage(db: sqlite3.Connection, now: datetime) -> bool:
    """Return True if the usage limits hold all runs. Log only a change."""
    global _held
    reason = usage_hold(db, now)
    if bool(reason) != _held:
        if reason:
            log.warning("runs held at the usage limits: %s", reason)
        else:
            log.info("runs go on: under the usage limits")
    _held = bool(reason)
    return _held


def usage_reader(db: sqlite3.Connection) -> Callable[[bool], None]:
    """Return `read(force)`, which reads the Claude usage (`usage.update`) if `force` is true, there
    is no last read, or the last read is `USAGE_REREAD` or more ago. Only a change of the read
    error is logged."""
    last = {"at": None, "error": None}

    def read(force: bool) -> None:
        now = store.now()
        if force or last["at"] is None or now - last["at"] >= USAGE_REREAD:
            last["at"] = now
            last["error"] = usage.update(db, last["error"])

    return read


def due(db: sqlite3.Connection, cfg: Config, now: datetime) -> list[tuple[sqlite3.Row, str]]:
    """Return each PR that is due for a run, with the trigger, in run order.

    A PR with a `request` row and no `running` run is due for a `manual` run. The order is by
    trigger (`TRIGGER_RANK`), then by request time for `manual` and by ready time for the others,
    oldest first.
    """
    requests = store.requests(db)
    out = []
    for pr in store.open_prs(db, cfg):
        key = (pr["repo"], pr["number"])
        runs = store.runs(db, *key)
        if key in requests and not any(r["status"] == "running" for r in runs):
            out.append((pr, "manual", requests[key]["at"]))
        elif trigger := store.run_state(pr, runs, cfg, now)[0]:
            out.append((pr, trigger, pr["ready_at"]))
    out.sort(key=lambda d: (TRIGGER_RANK[d[1]], d[2], d[0]["repo"], d[0]["number"]))
    return [(pr, trigger) for pr, trigger, _ in out]


def apply_stored(db: sqlite3.Connection, cfg: Config, client: github.Client) -> None:
    """Add the labels of each stored run on the current head that `--apply` did not add.

    The run row gets `labels.applied` true and the missing labels. An error of one PR that
    `github.stops` does not match is logged, and the next poll tries again.
    """
    for pr in store.open_prs(db, cfg):
        run = store.classification(db, pr["repo"], pr["number"])
        if run is None or run["head_sha"] != pr["head_sha"]:
            continue
        with github.of_one_pr(pr["repo"], pr["number"], "label write"):
            found = json.loads(run["labels"])
            if found["applied"]:
                continue
            missing = triage.add_labels(cfg, client, pr["repo"], pr["node_id"], found["new"])
            found |= {"applied": True, "missing": missing}
            with store.write(db):
                db.execute(
                    "UPDATE run SET labels = ? WHERE id = ?", (store.json_text(found), run["id"])
                )
            log.info("%s#%d: applied the labels of run %d", pr["repo"], pr["number"], run["id"])


def poll(
    db: sqlite3.Connection,
    cfg: Config,
    client: github.Client,
    read_token: str,
    apply: bool,
    max_runs: int | None = None,
) -> None:
    """Make one poll: read the Claude usage, refresh the PR facts, `make_runs`, then read the
    usage again, also after an error.

    An error that is not of one PR raises. See DESIGN.md, "Errors".
    """
    read_usage = usage_reader(db)
    read_usage(True)
    try:
        facts.refresh(db, cfg, client, store.now())
        make_runs(db, cfg, client, read_token, apply, max_runs, read_usage)
    finally:
        read_usage(True)


def make_runs(
    db: sqlite3.Connection,
    cfg: Config,
    client: github.Client,
    read_token: str,
    apply: bool,
    max_runs: int | None,
    read_usage: Callable[[bool], None] | None = None,
) -> bool:
    """Steps 2 and 3 of a poll: with `apply`, apply the stored labels; then make the due runs.

    Hand out at most `max_runs` runs, or no limit if None, with at most `cfg.max_concurrent_runs`
    in flight. First delete the `request` rows of PRs that are not open: they never run. No run
    starts while the usage limits hold the runs (`usage_hold`). Before each run, call
    `read_usage(False)` if given (see `usage_reader`). Return True if
    it stopped at `max_runs` and a due run remains. After an error that is not `triage.Failed`,
    hand out no more runs, wait for the runs in flight, and raise the error of this thread, else
    the first error of a run in hand-out order. An error of this thread that is not an
    `Exception`, such as Ctrl-C, sets `claude.STOP`, which stops the runs in flight.
    """
    claude.STOP.clear()
    if apply:
        apply_stored(db, cfg, client)
    with store.write(db):
        db.execute(
            "DELETE FROM request WHERE NOT EXISTS (SELECT 1 FROM pr WHERE pr.repo = request.repo"
            " AND pr.number = request.number AND pr.state = 'open')"
        )
    limit = cfg.max_concurrent_runs
    # The rows with a higher id are of the runs of this call, which `budgeted` counts.
    last_id = db.execute("SELECT coalesce(max(id), 0) FROM run").fetchone()[0]
    made, budgeted, errors, running, more = 0, [], [], set(), False
    # The hand-out index of each run, so that errors come in hand-out order.
    order = {}
    with ThreadPoolExecutor(limit, thread_name_prefix="run") as pool:
        try:
            for pr, trigger in due(db, cfg, store.now()):
                # Wait for a free worker if all are busy; else only collect the finished runs.
                new, running = _collect(running, limit - 1, order)
                errors += new
                if errors:
                    break
                if read_usage:
                    read_usage(False)
                now = store.now()
                if _check_usage(db, now):
                    break
                # Due runs are in `TRIGGER_RANK` order, so each run after a budgeted run is budgeted
                # too. The check is here, in this thread, so that the runs in flight count.
                if trigger in BUDGETED and (counts := budget(db, cfg, now, budgeted, last_id)):
                    log.info("run budget spent: %s", counts)
                    break
                if max_runs is not None and made >= max_runs:
                    more = True
                    break
                made += 1
                if trigger in BUDGETED:
                    budgeted.append(store.ts(now))
                slug, number = pr["repo"], pr["number"]
                args = (cfg, client, read_token, slug, number, trigger, apply)
                future = pool.submit(_run_one, *args)
                order[future] = made
                running.add(future)
            errors += _collect(running, 0, order)[0]
        except BaseException as e:
            if not isinstance(e, Exception):
                claude.STOP.set()
            errors.insert(0, e)
            errors += _collect(running, 0, order)[0]
    for e in errors[1:]:
        if not isinstance(e, claude.Stopped):
            log.error("another error while the runs stopped: %r", e)
    if errors:
        raise errors[0]
    return more


def _collect(running: set, keep: int, order: dict) -> tuple[list, set]:
    """Wait until at most `keep` runs of `running` are in flight, in steps of `TICK`.

    Return the errors of the finished runs in hand-out order (`order`), and the runs in flight.
    """
    done = set()
    while True:
        finished, running = wait(running, TICK if len(running) > keep else 0, FIRST_COMPLETED)
        done |= finished
        if len(running) <= keep:
            errors = [f.exception() for f in sorted(done, key=order.get)]
            return [e for e in errors if e is not None], running


def _run_one(cfg, client, read_token, slug, number, trigger, apply) -> None:
    """Make one run in a worker thread, on its own database connection.

    Log `triage.Failed`. Raise each other error. Raise `claude.Stopped` if `claude.STOP` is set.
    After a `manual` run, delete the `request` row of the PR, also if the run raised, so that a
    request gives one run.
    """
    if claude.STOP.is_set():
        raise claude.Stopped
    with contextlib.closing(store.connect(store.path(cfg))) as db:
        try:
            run_id = triage.run(db, cfg, client, read_token, slug, number, trigger, apply)
        except triage.Failed as e:
            log.warning("run failed: %r", str(e))
            run_id = None
        finally:
            if trigger == "manual":
                with store.write(db):
                    db.execute("DELETE FROM request WHERE repo = ? AND number = ?", (slug, number))
    if run_id is not None:
        log.info("%s#%d: run %d (%s)", slug, number, run_id, trigger)


def daemon(
    db: sqlite3.Connection,
    cfg: Config,
    client: github.Client,
    read_token: str,
    apply: bool,
    sleep=time.sleep,
) -> None:
    """Loop: the Claude usage, refresh, at most `BATCH_RUNS` runs, the usage again, the assigner
    steps, then sleep. Never returns.

    The usage read at the start of a loop is skipped if the read at the end of the last loop is
    less than `USAGE_REREAD` old.
    The assigner steps run only if the PR facts refresh did not raise. The loop sleeps unless the
    runs stopped at `BATCH_RUNS` with a due run left. So it also sleeps when the run budget or the
    usage limits stop the due runs, or when the refresh or the run step raised.
    """
    triage_assigner.init(db, cfg)
    read_usage = usage_reader(db)
    while True:
        more = False
        read_usage(False)
        try:
            facts.refresh(db, cfg, client, store.now())
        except Exception:
            log.exception("the PR facts refresh stopped")
        else:
            try:
                more = make_runs(db, cfg, client, read_token, apply, BATCH_RUNS, read_usage)
            except Exception as e:
                # The error can hold the output of the CLI: a repr, and no traceback.
                log.error("the runs stopped: %r", e)
            read_usage(True)
            try:
                now = store.now()
                triage_assigner.sync(db, cfg, now)
                triage_assigner.scheduled_draws(db, cfg, now)
            except Exception:
                log.exception("the assigner steps stopped")
        if not more:
            sleep(cfg.poll_minutes * 60)
