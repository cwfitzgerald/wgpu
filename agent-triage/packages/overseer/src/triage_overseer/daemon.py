"""The poll and the daemon loop. See DESIGN.md, "Processes" and "Runs"."""

import contextlib
import json
import logging
import sqlite3
import time
from collections import Counter
from collections.abc import Callable, Collection, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timedelta

import triage_assigner
from triage_core import store
from triage_core.config import MAX_CONCURRENT_RUNS, Config

from . import claude, docs, facts, github, triage, usage

log = logging.getLogger(__name__)


# The run order of the triggers. A `manual` run of the daemon comes from a `request` row.
TRIGGER_RANK = {"manual": 0, "first": 1, "retry": 2, "head": 3}
# The triggers that the run budget limits and counts.
BUDGETED = ("retry", "head")
# The age of the last usage read at which the daemon reads it again before a run.
USAGE_REREAD = timedelta(seconds=30)
# The longest time in seconds that `make_runs` blocks. Python runs the handler of a SIGINT that a
# worker thread gets only in the main thread, and only when it wakes.
TICK = 0.1
# True while the usage limits hold the runs, so that only a change is logged.
_held = False
# The minutes in which each step of the daemon must check in again. Each run handed out is a
# check-in of `runs`: the limit is two attempts of `claude.TIMEOUT`, and time to fetch the trees.
STEP_MINUTES = {"docs": 60, "PRs": 15, "runs": 60, "dispatches": 5}
# The seconds between two log lines of the runs in progress.
PROGRESS_SECONDS = 60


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

    Only runs with a trigger of `BUDGETED` count, less the runs that
    `store.is_interrupted_or_cli_error` matches. `handed` holds the start times (`store.ts`) of the
    budgeted runs that this poll handed out. Rows with an id over `last_id` are of these runs, so
    they do not count again.
    """
    day_start, hour_start = store.ts(now - timedelta(days=1)), store.ts(now - timedelta(hours=1))
    query = (
        "SELECT id, status, error, started_at FROM run WHERE started_at >= ?"
        f" AND trigger IN ({', '.join('?' * len(BUDGETED))})"
    )
    rows = db.execute(query, (day_start, *BUDGETED)).fetchall()
    old = [r for r in rows if last_id is None or r["id"] <= last_id]
    started = [r["started_at"] for r in old if not store.is_interrupted_or_cli_error(r)]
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


def usage_state(db: sqlite3.Connection, now: datetime) -> str:
    """Return the state of the usage limits for a log line: off, held or under the limits."""
    holds = store.usage_holds(db, now)
    if holds is None:
        return "usage limiter off: no fresh usage read"
    if holds:
        return f"runs held at the usage limits: {usage_hold(db, now)}"
    windows = json.loads(db.execute("SELECT data FROM usage").fetchone()["data"])["windows"]
    used = ", ".join(
        f"{w['label'] or w['key']} {w['used_percent']:g}%"
        for w in windows
        if w["key"] in store.USAGE_LIMITS
    )
    return f"under the usage limits ({used})"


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
        if force or last["at"] is None or store.now() - last["at"] >= USAGE_REREAD:
            last["error"] = usage.update(db, last["error"])
            # The time after the read, so that slow reads do not hold each hand-out.
            last["at"] = store.now()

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
            missing = triage.send_labels(cfg, client, pr["repo"], pr["node_id"], found["new"])
            found |= {"applied": True, "missing": missing}
            with store.write(db):
                # A maintainer can clear the injection verdict during the write: the next poll
                # then adds the new labels.
                db.execute(
                    "UPDATE run SET labels = ? WHERE id = ? AND labels = ?",
                    (store.json_text(found), run["id"], run["labels"]),
                )
            log.info("%s labels applied", triage.tag(pr["repo"], pr["number"], run["id"]))


def poll(
    db: sqlite3.Connection,
    cfg: Config,
    client: github.Client,
    read_token: Callable[[], str],
    apply: bool,
    max_runs: int | None = None,
    parallel: int | None = None,
) -> None:
    """Make one poll: read the Claude usage, refresh the PR facts, `make_runs`, then read the
    usage again, also after an error. `parallel`, if given, replaces the `max_concurrent_runs`
    setting.

    An error that is not of one PR raises. See DESIGN.md, "Errors".
    """
    read_usage = usage_reader(db)
    read_usage(True)
    try:
        facts.refresh(db, cfg, client, store.now())
        make_runs(db, cfg, client, read_token, apply, max_runs, read_usage, parallel)
    finally:
        read_usage(True)


def make_runs(
    db: sqlite3.Connection,
    cfg: Config,
    client: github.Client,
    read_token: Callable[[], str],
    apply: bool,
    max_runs: int | None,
    read_usage: Callable[[bool], None] | None = None,
    parallel: int | None = None,
) -> None:
    """Steps 2 and 3 of a poll: with `apply`, apply the stored labels; then make the due runs.

    Read the due runs again before each hand-out, so that a new request goes next. A PR gets one
    run, and one more for each request. Hand out at most `max_runs` runs, or no limit if None, with
    at most the `max_concurrent_runs` setting in flight, or `parallel` if given. A change of the
    setting applies at the next hand-out. First delete the `request` rows of PRs that are not open:
    they never run. No run starts while the usage limits hold the runs (`usage_hold`). Before each
    run, call `read_usage(False)` if given (see `usage_reader`). After an error that is not
    `triage.Failed`, hand out no more runs, wait for the runs in flight, and raise the error of this
    thread, else the first error of a run in hand-out order. An error of this thread that is not an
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
    # The rows with a higher id are of the runs of this call, which `budgeted` counts.
    last_id = db.execute("SELECT coalesce(max(id), 0) FROM run").fetchone()[0]
    made, budgeted, errors, running = 0, [], [], set()
    # The hand-out index of each run, so that errors come in hand-out order.
    order = {}
    _log_header(db, cfg, due(db, cfg, store.now()), max_runs)
    start = time.monotonic()
    # The PR and the start time of each run handed out, for `progress`.
    handed = {}
    shown = [start]

    def progress() -> None:
        """Log the runs in flight, at most once in `PROGRESS_SECONDS`."""
        clock = time.monotonic()
        busy = [v for f, v in handed.items() if not f.done()]
        if clock - shown[0] < PROGRESS_SECONDS or not busy:
            return
        shown[0] = clock
        query = "SELECT repo, number, id FROM run WHERE status = 'running' AND id > ?"
        ids = {(r["repo"], r["number"]): r["id"] for r in db.execute(query, (last_id,))}
        text = ", ".join(
            f"{triage.tag(slug, n, ids.get((slug, n)))[:-1]} ({store.span(clock - t)})"
            for slug, n, t in busy
        )
        log.info("%s in progress: %s", store.count(len(busy), "run"), text)

    def next_due() -> tuple[sqlite3.Row, str] | None:
        """Return the first due run that this call can hand out. A failed run waits for the next
        poll, and a request waits for the run of its PR in flight."""
        had_run = {v[:2] for v in handed.values()}
        busy = {handed[f][:2] for f in running}
        for pr, trigger in due(db, cfg, store.now()):
            if (pr["repo"], pr["number"]) not in (busy if trigger == "manual" else had_run):
                return pr, trigger
        return None

    with ThreadPoolExecutor(MAX_CONCURRENT_RUNS, thread_name_prefix="run") as pool:
        try:
            while True:
                # Wait for a free worker if all are busy; else only collect the finished runs.
                limit = parallel or int(triage_assigner.settings(db)["max_concurrent_runs"])
                new, running = _collect(running, limit - 1, order, progress)
                errors += new
                if errors:
                    break
                if (found := next_due()) is None:
                    if not running:
                        break
                    # A request can come while the last runs are in flight.
                    new, running = _collect(running, len(running) - 1, order, progress)
                    errors += new
                    continue
                pr, trigger = found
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
                    break
                made += 1
                if trigger in BUDGETED:
                    budgeted.append(store.ts(now))
                slug, number = pr["repo"], pr["number"]
                args = (cfg, client, read_token, slug, number, trigger, apply)
                future = pool.submit(_run_one, *args)
                order[future] = made
                handed[future] = (slug, number, time.monotonic())
                running.add(future)
            errors += _collect(running, 0, order, progress)[0]
        except BaseException as e:
            if not isinstance(e, Exception):
                claude.STOP.set()
            errors.insert(0, e)
            errors += _collect(running, 0, order, progress)[0]
    for e in errors[1:]:
        if not isinstance(e, claude.Stopped):
            log.error("another error while the runs stopped: %r", e)
    if made:
        query = "SELECT status, count(*) FROM run WHERE id > ? GROUP BY status"
        counts = dict(db.execute(query, (last_id,)).fetchall())
        text = ", ".join(f"{n} {status}" for status, n in sorted(counts.items())) or "no run row"
        log.info(
            "poll: %s in %s: %s",
            store.count(made, "run"),
            store.span(time.monotonic() - start),
            text,
        )
    if errors:
        raise errors[0]


def _log_header(db: sqlite3.Connection, cfg: Config, todo: list, max_runs: int | None) -> None:
    """Log the header of the runs of a poll: the open PRs, the due runs and the usage state."""
    global _held
    now = store.now()
    triggers = Counter(trigger for _, trigger in todo)
    due_text = ", ".join(f"{triggers[t]} {t}" for t in TRIGGER_RANK if triggers[t])
    text = f"{store.count(len(todo), 'run')} due ({due_text})" if todo else "no run due"
    if todo and max_runs is not None and max_runs < len(todo):
        text += f", at most {max_runs} in this poll"
    prs = len(store.open_prs(db, cfg))
    log.info("poll: %s, %s; %s", store.count(prs, "open PR"), text, usage_state(db, now))
    # The header shows the usage state, so `_check_usage` logs only a later change.
    _held = bool(store.usage_holds(db, now))


def _collect(running: set, keep: int, order: dict, progress) -> tuple[list, set]:
    """Wait until at most `keep` runs of `running` are in flight, in steps of `TICK`. Call
    `progress()` at each step.

    Return the errors of the finished runs in hand-out order (`order`), and the runs in flight.
    """
    done = set()
    while True:
        progress()
        finished, running = wait(running, TICK if len(running) > keep else 0, FIRST_COMPLETED)
        done |= finished
        if len(running) <= keep:
            errors = [f.exception() for f in sorted(done, key=order.get)]
            return [e for e in errors if e is not None], running


def _run_one(cfg, client, read_token, slug, number, trigger, apply) -> None:
    """Make one run in a worker thread, on its own database connection.

    `triage.run` logs the run. Raise each error but `triage.Failed`. Raise `claude.Stopped` if
    `claude.STOP` is set. After a `manual` run, delete the `request` row of the PR, also if the run
    raised, so that a request gives one run.
    """
    if claude.STOP.is_set():
        raise claude.Stopped
    with contextlib.closing(store.connect(store.path(cfg))) as db:
        try:
            triage.run(db, cfg, client, read_token, slug, number, trigger, apply)
        except triage.Failed:
            pass
        finally:
            if trigger == "manual":
                with store.write(db):
                    db.execute("DELETE FROM request WHERE repo = ? AND number = ?", (slug, number))


def checker(db: sqlite3.Connection, cfg: Config) -> Callable[..., None]:
    """Return `check_in(step, failed=())`, which writes the `daemon` row that `/status` shows.

    A step of None is the stop of the daemon. An error is only logged.
    """
    started = store.ts(store.now())

    def check_in(step: str | None, failed: Collection[str] = ()) -> None:
        now = store.now()
        minutes = STEP_MINUTES.get(step, cfg.poll_minutes)
        due = None if step is None else store.ts(now + timedelta(minutes=minutes))
        row = (started, store.ts(now), step or "stopped", due, store.json_text(sorted(failed)))
        try:
            docs_at = docs.built(cfg)
            with store.write(db):
                db.execute(
                    "INSERT OR REPLACE INTO daemon (id, started_at, at, step, due, failed, docs_at)"
                    " VALUES (1, ?, ?, ?, ?, ?, ?)",
                    (*row, docs_at and store.ts(docs_at)),
                )
        except Exception:
            log.exception("the check-in of the daemon failed")

    return check_in


def daemon(
    db: sqlite3.Connection,
    cfg: Config,
    client: github.Client,
    read_token: Callable[[], str],
    apply: bool,
    sleep=time.sleep,
) -> None:
    """Loop: the docs if `docs.stale`, the Claude usage, refresh, the due runs, the usage again,
    refresh, the assigner steps, then sleep. Never returns.

    The assigner steps run only if no refresh raised. The scheduled dispatches wait
    while a `first` run is due, so that they see the full pool.
    Each step, each run handed out, the sleep and the stop are a check-in (`checker`).
    """
    triage_assigner.init(db, cfg)
    read_usage = usage_reader(db)
    check_in = checker(db, cfg)
    failed = set()

    @contextlib.contextmanager
    def step(name: str, message: str, trace: bool = True):
        """Check in, then run the block. An error is logged with `message` and is in `failed` until
        the step ends with no error."""
        check_in(name, failed)
        try:
            yield
            failed.discard(name)
        except Exception as e:
            failed.add(name)
            log.error("%s: %r", message, e, exc_info=trace)

    def before_run(force: bool) -> None:
        check_in("runs", failed)
        read_usage(force)

    try:
        while True:
            if docs.stale(cfg, store.now()):
                log.info("daemon: refresh the docs")
                with step("docs", "the refresh of the docs stopped"):
                    if bad := docs.build(cfg):
                        raise RuntimeError(f"no fetch of {', '.join(bad)}")
            with step("PRs", "the PR facts refresh stopped"):
                read_usage(False)
                # No run is in flight here. A run can stay `running` if the write of its end failed.
                interrupt(db)
                facts.refresh(db, cfg, client, store.now())
            if "PRs" not in failed:
                # The error can hold the output of the CLI: a repr, and no traceback.
                with step("runs", "the runs stopped", trace=False):
                    make_runs(db, cfg, client, read_token, apply, None, before_run)
                read_usage(True)
                with step("dispatches", "the assigner steps stopped"):
                    # The runs can take hours.
                    facts.refresh(db, cfg, client, store.now())
                    now = store.now()
                    triage_assigner.sync(db, cfg, now)
                    if all(trigger != "first" for _, trigger in due(db, cfg, now)):
                        triage_assigner.scheduled_dispatches(db, cfg, now)
            log.info("daemon: sleep %d min", cfg.poll_minutes)
            check_in("sleep", failed)
            sleep(cfg.poll_minutes * 60)
    finally:
        check_in(None, failed)
