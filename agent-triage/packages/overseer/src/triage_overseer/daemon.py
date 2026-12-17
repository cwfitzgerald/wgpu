"""The poll and the daemon loop. See DESIGN.md, "Processes" and "Runs"."""

import json
import logging
import sqlite3
import time
from datetime import datetime, timedelta

from . import facts, github, store, triage
from .config import Config

log = logging.getLogger(__name__)


def interrupt(db: sqlite3.Connection) -> None:
    """Set each `running` run to `failed` with the error `interrupted`."""
    with store.write(db):
        db.execute(
            "UPDATE run SET status = 'failed', error = 'interrupted', finished_at = ?"
            " WHERE status = 'running'",
            (store.ts(store.now()),),
        )


def budget(db: sqlite3.Connection, cfg: Config, now: datetime) -> str | None:
    """Return the run counts if a count is at its limit, else None."""
    query = "SELECT count(*) FROM run WHERE started_at >= ?"
    hour = db.execute(query, (store.ts(now - timedelta(hours=1)),)).fetchone()[0]
    day = db.execute(query, (store.ts(now - timedelta(days=1)),)).fetchone()[0]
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

    PRs with no `ok` run come first, then by ready time, oldest first.
    """
    out = []
    for pr in _open_prs(db, cfg):
        trigger, _ = store.run_state(pr, store.runs(db, pr["repo"], pr["number"]), cfg, now)
        if trigger:
            out.append((pr, trigger))
    out.sort(key=lambda d: (d[1] == "head", d[0]["ready_at"], d[0]["repo"], d[0]["number"]))
    return out


def apply_stored(db: sqlite3.Connection, cfg: Config, client: github.Client) -> None:
    """Add the labels of each stored run on the current head that `--apply` did not add.

    The run row gets `labels.applied` true and the missing labels.
    """
    for pr in _open_prs(db, cfg):
        run = store.classification(db, pr["repo"], pr["number"])
        if run is None or run["head_sha"] != pr["head_sha"]:
            continue
        found = json.loads(run["labels"])
        if found["applied"]:
            continue
        have = {label["name"] for label in json.loads(pr["labels"])}
        new = [label for label in found["new"] if label not in have]
        found |= {
            "applied": True,
            "missing": triage.add_labels(cfg, client, pr["repo"], pr["node_id"], new),
        }
        with store.write(db):
            db.execute("UPDATE run SET labels = ? WHERE id = ?", (json.dumps(found), run["id"]))
        log.info("%s#%d: added %s from run %d", pr["repo"], pr["number"], new, run["id"])


def poll(
    db: sqlite3.Connection, cfg: Config, client: github.Client, read_token: str, apply: bool
) -> None:
    """Make one poll: refresh the PR facts, apply stored labels, and make the due runs.

    An error that is not of one PR raises. See DESIGN.md, "Errors".
    """
    facts.refresh(db, cfg, client, store.now())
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
            log.warning("run failed: %s", e)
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
    """Loop: one poll, then the assigner steps, then sleep `poll_minutes`. Never returns."""
    # The assigner uses the store of this package, so it loads only here.
    import triage_assigner

    interrupt(db)
    triage_assigner.init(db, cfg)
    while True:
        try:
            poll(db, cfg, client, read_token, apply)
            now = store.now()
            triage_assigner.sync(db, cfg, now)
            triage_assigner.scheduled_draws(db, cfg, now)
        except Exception:
            log.exception("the poll stopped")
        sleep(cfg.poll_minutes * 60)
