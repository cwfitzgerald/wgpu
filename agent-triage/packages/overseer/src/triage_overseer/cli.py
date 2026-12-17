"""`triage-harness`: triage one PR, poll the repositories for PRs that became ready, or fetch
the docs.
"""

import argparse
import fcntl
import json
import os
import sys

from triage_mcp import docs, github

from . import config, triage


def _lock(cfg):
    """Lock `var/`, so only one triage or poll runs. The lock holds until the file closes."""
    cfg.var.mkdir(parents=True, exist_ok=True)
    lock = (cfg.var / "lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("another triage or poll runs") from None
    return lock


def _done(cfg, slug: str, number: int, apply: bool) -> bool:
    """True if `poll` skips the PR: it has a log, or `MAX_FAILURES` failures.

    With `apply`, a log of a run without `--apply` does not count.
    """
    log = triage.log_path(cfg, slug, number)
    if log.exists() and (not apply or json.loads(log.read_text()).get("labels", {}).get("applied")):
        return True
    return len(triage.failures(cfg, slug, number)) >= triage.MAX_FAILURES


def _one(cfg, client, read_token, args) -> None:
    if args.dry_run:
        p = triage.prepare(cfg, client, args.repo, args.number, None)
        system = triage.system_prompt(cfg, cfg.repo(args.repo))
        json.dump({"system": system, "document": p["doc"]}, sys.stdout, indent=2)
        print()
        return
    record = triage.triage(cfg, client, read_token, args.repo, args.number, args.apply)
    json.dump({"output": record["output"], "labels": record["labels"]}, sys.stdout, indent=2)
    print()


def _poll(cfg, client, read_token, args) -> None:
    for repo in cfg.repos:
        open_prs = None
        for number in github.ready_prs(client, repo.slug, cfg.since):
            if _done(cfg, repo.slug, number, args.apply):
                continue
            if open_prs is None:
                open_prs = github.open_pr_files(client, repo.slug)
            try:
                record = triage.triage(
                    cfg, client, read_token, repo.slug, number, args.apply, open_prs
                )
            except triage.Failed as e:
                print(f"failed: {e}", file=sys.stderr)
                continue
            print(f"{repo.slug}#{number}: {record['labels']['new']}")


def main() -> None:
    p = argparse.ArgumentParser(prog="triage-harness")
    sub = p.add_subparsers(dest="command", required=True)
    one = sub.add_parser("triage", help="triage one PR and write its log")
    one.add_argument("repo")
    one.add_argument("number", type=int)
    mode = one.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true", help="add the labels to the PR")
    mode.add_argument(
        "--dry-run", action="store_true", help="print the prompt and the input; run no model"
    )
    poll = sub.add_parser("poll", help="triage each PR that became ready and has no log")
    poll.add_argument("--apply", action="store_true", help="add the labels to the PRs")
    sub.add_parser("docs", help="fetch each doc of config/triage.toml and write the doc store")
    args = p.parse_args()
    cfg = config.load(config.find())
    if args.command == "docs":
        return docs.build(cfg)
    client = github.Client(github.token())
    # The tools of the model need only read access. A token with less access is safer.
    read_token = os.environ.get("GH_READ_TOKEN")
    if not read_token:
        print(
            "warning: GH_READ_TOKEN is not set, so the tools of the model get the write token",
            file=sys.stderr,
        )
        read_token = github.token()
    commands = {"triage": _one, "poll": _poll}
    with _lock(cfg):
        commands[args.command](cfg, client, read_token, args)
