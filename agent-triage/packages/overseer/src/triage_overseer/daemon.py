"""The poll and the daemon loop. See DESIGN.md, "Processes" and "Runs"."""

import json
import logging
import sqlite3
import time
from datetime import datetime, timedelta

from . import facts, github, store, triage
from .config import Config

log = logging.getLogger(__name__)


# The run order of the triggers.
TRIGGER_RANK = {"first": 0, "retry": 1, "head": 2}


def interrupt(db: sqlite3.Connection) -> None:
    """Set each `running` run to `failed` with the error `store.INTERRUPTED`."""
    with store.write(db):
        db.execute(
            "UPDATE run SET status = 'failed', error = ?, finished_at = ? WHERE status = 'running'",
            (store.INTERRUPTED, store.ts(store.now())),
        )


def budget(db: sqlite3.Connection, cfg: Config, now: datetime) -> str | None:
    """Return the run counts if a count is at its limit, else None.

    A run that `store.is_outage` matches does not count.
    """
    query = "SELECT status, error, started_at FROM run WHERE started_at >= ?"
    rows = db.execute(query, (store.ts(now - timedelta(days=1)),)).fetchall()
    started = [r["started_at"] for r in rows if not store.is_outage(r)]
    hour = sum(t >= store.ts(now - timedelta(hours=1)) for t in started)
    day = len(started)
    if hour < cfg.max_runs_per_hour and day < cfg.max_runs_per_day:
        return None
    return (
        f"{hour} runs in the last hour (limit {cfg.max_runs_per_hour}),"
        f" {day} in the last 24 hours (limit {cfg.max_runs_per_day})"
    )


def _open_prs(db: sqlite3.Connection, cfg: Config) -> list[sqlite3.Row]:
    """Return the open `pr` rows of the repositories of the config."""
    rows = db.execute("SELECT * FROM pr WHERE state = 'open' ORDER BY repo, number")
    slugs = {r.slug for r in cfg.repos}
    return [r for r in rows if r["repo"] in slugs]


def due(db: sqlite3.Connection, cfg: Config, now: datetime) -> list[tuple[sqlite3.Row, str]]:
    """Return each PR that is due for a run, with the trigger, in run order.

    The order is by trigger (`TRIGGER_RANK`), then by ready time, oldest first.
    """
    out = []
    for pr in _open_prs(db, cfg):
        trigger, _ = store.run_state(pr, store.runs(db, pr["repo"], pr["number"]), cfg, now)
        if trigger:
            out.append((pr, trigger))
    out.sort(key=lambda d: (TRIGGER_RANK[d[1]], d[0]["ready_at"], d[0]["repo"], d[0]["number"]))
    return out


def apply_stored(db: sqlite3.Connection, cfg: Config, client: github.Client) -> None:
    """Add the labels of each stored run on the current head that `--apply` did not add.

    The run row gets `labels.applied` true and the missing labels. An error of one PR that
    `github.stops` does not match is logged, and the next poll tries again.
    """
    for pr in _open_prs(db, cfg):
        run = store.classification(db, pr["repo"], pr["number"])
        if run is None or run["head_sha"] != pr["head_sha"]:
            continue
        with github.of_one_pr(pr["repo"], pr["number"], "label write"):
            found = json.loads(run["labels"])
            if found["applied"]:
                continue
            have = [label["name"] for label in json.loads(pr["labels"])]
            missing = triage.add_labels(cfg, client, pr["repo"], pr["node_id"], found["new"], have)
            found |= {"applied": True, "missing": missing}
            with store.write(db):
                db.execute("UPDATE run SET labels = ? WHERE id = ?", (json.dumps(found), run["id"]))
            log.info("%s#%d: applied the labels of run %d", pr["repo"], pr["number"], run["id"])


def poll(
    db: sqlite3.Connection, cfg: Config, client: github.Client, read_token: str, apply: bool
) -> None:
    """Make one poll: refresh the PR facts, then `make_runs`.

    An error that is not of one PR raises. See DESIGN.md, "Errors".
    """
    facts.refresh(db, cfg, client, store.now())
    make_runs(db, cfg, client, read_token, apply)


def make_runs(
    db: sqlite3.Connection, cfg: Config, client: github.Client, read_token: str, apply: bool
) -> None:
    """Steps 2 and 3 of a poll: with `apply`, apply the stored labels; then make the due runs."""
    if apply:
        apply_stored(db, cfg, client)
    open_prs = {}
    for pr, trigger in due(db, cfg, store.now()):
        if counts := budget(db, cfg, store.now()):
            log.info("run budget spent: %s", counts)
            return
        slug, number = pr["repo"], pr["number"]
        if slug not in open_prs:
            open_prs[slug] = github.open_pr_files(client, slug)
        try:
            run_id = triage.run(
                db, cfg, client, read_token, slug, number, trigger, apply, open_prs[slug]
            )
        except triage.Failed as e:
            log.warning("run failed: %r", str(e))
            continue
        log.info("%s#%d: run %d (%s)", slug, number, run_id, trigger)


def daemon(
    db: sqlite3.Connection,
    cfg: Config,
    client: github.Client,
    read_token: str,
    apply: bool,
    sleep=time.sleep,
) -> None:
    """Loop: one poll, then the assigner steps, then sleep `poll_minutes`. Never returns.

    The assigner steps run only if the PR facts refresh of the poll did not raise.
    """
    # The assigner uses the store of this package, so it loads only here.
    import triage_assigner

    triage_assigner.init(db, cfg)
    while True:
        try:
            facts.refresh(db, cfg, client, store.now())
        except Exception:
            log.exception("the PR facts refresh stopped")
        else:
            try:
                make_runs(db, cfg, client, read_token, apply)
            except Exception as e:
                # The error can hold the output of the CLI: a repr, and no traceback.
                log.error("the runs stopped: %r", e)
            try:
                now = store.now()
                triage_assigner.sync(db, cfg, now)
                triage_assigner.scheduled_draws(db, cfg, now)
            except Exception:
                log.exception("the assigner steps stopped")
        sleep(cfg.poll_minutes * 60)
