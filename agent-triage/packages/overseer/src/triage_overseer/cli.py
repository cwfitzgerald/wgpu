"""`triage-overseer`: the daemon, one poll, one run on one PR, the doc store, or the label
descriptions."""

import argparse
import contextlib
import fcntl
import json
import logging
import os
import signal
import sys

import triage_assigner
from triage_core import config, store

from . import daemon, docs, document, facts, github, github_app, triage


def _lock(cfg):
    """Lock `var/` so that only one daemon, poll or triage runs. The lock holds until it closes."""
    cfg.var.mkdir(parents=True, exist_ok=True)
    lock = (cfg.var / "lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise SystemExit("another daemon, poll or triage runs") from None
    return lock


def _stop_on_signals() -> None:
    """Make SIGTERM and SIGHUP stop the command as Ctrl-C does, so that no `claude` process and no
    file with a token stays. A signal that the parent process ignores (`nohup`) stays ignored."""
    for s in (signal.SIGTERM, signal.SIGHUP):
        if signal.getsignal(s) == signal.SIG_DFL:
            signal.signal(s, signal.default_int_handler)


class _Format(logging.Formatter):
    """The time, the level if it is not INFO, and the message."""

    def format(self, record: logging.LogRecord) -> str:
        record.level = "" if record.levelno == logging.INFO else f"{record.levelname} "
        return super().format(record)


def setup_logging() -> None:
    """Log INFO and up to stderr, with `_Format`. httpx logs each request at INFO: not those."""
    handler = logging.StreamHandler()
    handler.setFormatter(_Format("%(asctime)s %(level)s%(message)s", "%Y-%m-%d %H:%M:%S"))
    logging.basicConfig(level=logging.INFO, handlers=[handler])
    logging.getLogger("httpx").setLevel(logging.WARNING)


def _check_apply(cfg, client) -> None:
    """Refuse `--apply` if the token is of a reviewer, whose labels the facts count as human."""
    login = github.viewer(client)
    if cfg.is_reviewer(login):
        raise SystemExit(
            "--apply needs the token of a GitHub App or a bot account, not of a reviewer;"
            f" it is of {login}"
        )


def _triage(db, cfg, client, read_token, args) -> None:
    """Read the Claude usage, then make one `manual` run unless the usage limits hold the runs."""
    daemon.usage_reader(db)(True)
    if reason := daemon.usage_hold(db, store.now()):
        raise SystemExit(f"runs held at the usage limits: {reason}")
    if not facts.refresh_pr(db, cfg, client, args.repo, args.number):
        raise SystemExit(f"{args.repo}#{args.number} does not exist")
    try:
        run_id = triage.run(
            db, cfg, client, read_token, args.repo, args.number, "manual", args.apply
        )
    except triage.Failed as e:
        raise SystemExit(f"run failed: {str(e)!r}") from None
    run = db.execute("SELECT output, labels FROM run WHERE id = ?", (run_id,)).fetchone()
    out = {"run": run_id, "output": json.loads(run["output"]), "labels": json.loads(run["labels"])}
    json.dump(out, sys.stdout, indent=2)
    print()


def _labels(cfg, client, apply: bool) -> None:
    """Print each label whose description on GitHub is not the one of the config. With `apply`,
    set it.
    """
    for repo in cfg.repos:
        found = {config.label_key(x["name"]): x for x in github.labels(client, repo.slug)}
        for tag in (t for t in repo.tags if not t.virtual):
            label = found.get(config.label_key(tag.label))
            if label is None:
                print(f"{repo.slug}: {tag.label}: not on GitHub")
            elif (old := label["description"] or "") != tag.description:
                print(f"{repo.slug}: {tag.label}\n- {old}\n+ {tag.description}")
                if apply:
                    github.describe_label(client, label["id"], tag.description)


def _dry_run(cfg, client, args) -> None:
    """Print the system prompt and the user message that a run would give the model."""
    db = store.read_only(store.path(cfg))
    try:
        p = triage.prepare(db, cfg, client, args.repo, args.number, draft=True)
    finally:
        if db:
            db.close()
    system = triage.system_prompt(cfg, cfg.repo(args.repo))
    sys.stdout.write(
        f"# System prompt\n\n{system}\n\n# User message\n\n{document.message(p['doc'])}\n"
    )


def _runs(text: str) -> int:
    """The value of `--max-runs`: an integer, 0 or more."""
    n = int(text)
    if n < 0:
        raise argparse.ArgumentTypeError("must be 0 or more")
    return n


def _parallel(text: str) -> int:
    """The value of `--max-concurrent-runs`: an integer from 1 to `MAX_CONCURRENT_RUNS`."""
    n = int(text)
    if not 1 <= n <= config.MAX_CONCURRENT_RUNS:
        raise argparse.ArgumentTypeError(f"must be 1 to {config.MAX_CONCURRENT_RUNS}")
    return n


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="triage-overseer")
    sub = p.add_subparsers(dest="command", required=True)
    loop = sub.add_parser("daemon", help="poll, run the assigner steps, sleep; repeat")
    loop.add_argument("--apply", action="store_true", help="add the labels to the PRs")
    poll = sub.add_parser("poll", help="refresh the PR facts and make the due runs, once")
    poll.add_argument("--apply", action="store_true", help="add the labels to the PRs")
    poll.add_argument(
        "--max-runs", type=_runs, metavar="N", help="make at most N runs in this poll"
    )
    poll.add_argument(
        "--max-concurrent-runs",
        type=_parallel,
        metavar="N",
        help="make at most N runs at one time; replaces the setting",
    )
    one = sub.add_parser("triage", help="make one run on one PR, with no due or budget check")
    one.add_argument("repo")
    one.add_argument("number", type=int)
    mode = one.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true", help="add the labels to the PR")
    mode.add_argument(
        "--dry-run", action="store_true", help="print the prompt and the input; run no model"
    )
    sub.add_parser("docs", help="fetch the docs that changed to the doc store")
    sync = sub.add_parser("labels", help="compare the label descriptions of GitHub to the config")
    sync.add_argument("--apply", action="store_true", help="set the descriptions on GitHub")
    args = p.parse_args(argv)
    setup_logging()
    _stop_on_signals()
    cfg = config.load(config.find())
    if args.command == "docs":
        if failed := docs.build(cfg):
            raise SystemExit(f"the fetch of these docs failed: {', '.join(failed)}")
        return None
    app = github_app.tokens([r.slug for r in cfg.repos], args.apply)
    if app:
        write_token, read_token = app
    else:
        token = github.token()
        # The tools of the model need only read access. A token with less access is safer.
        read = os.environ.get("GH_READ_TOKEN")
        write_token, read_token = (lambda: token), (lambda: read or token)
    client = github.Client(write_token)
    if args.command == "labels":
        return _labels(cfg, client, args.apply)
    if args.command == "triage" and args.dry_run:
        # No lock and a read-only database, so that it can run beside the daemon.
        return _dry_run(cfg, client, args)
    if args.apply:
        _check_apply(cfg, client)
    with _lock(cfg), contextlib.closing(store.connect(store.path(cfg))) as db:
        store.init(db)
        triage_assigner.init(db, cfg)
        daemon.interrupt(db)
        if not app and not read:
            logging.warning(
                "GH_READ_TOKEN is not set, so the tools of the model get the write token"
            )
        try:
            if args.command == "triage":
                _triage(db, cfg, client, read_token, args)
            elif args.command == "poll":
                parallel = args.max_concurrent_runs
                daemon.poll(db, cfg, client, read_token, args.apply, args.max_runs, parallel)
            else:
                daemon.daemon(db, cfg, client, read_token, args.apply)
        finally:
            # The lock makes each `running` run one of this process, also after Ctrl-C.
            daemon.interrupt(db)
