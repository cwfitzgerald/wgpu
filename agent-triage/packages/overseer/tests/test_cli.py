import json
import os
import signal
import sqlite3

import pytest

import triage_assigner
from conftest import SLUG, add_pr, add_run, add_usage, make_repo, output_value, pr_node
from triage_core import config, store
from triage_overseer import cli, daemon, docs, document, facts, github, github_app, triage, usage


@pytest.fixture
def calls(cfg, db, monkeypatch):
    """Fake the config, the token, GitHub and each command. Return the calls of the commands."""
    made = []
    monkeypatch.setattr(config, "find", lambda: cfg.root / "config" / "triage.toml")
    monkeypatch.setattr(config, "load", lambda path: cfg)
    monkeypatch.setattr(github, "token", lambda: "write-token")
    monkeypatch.setattr(github, "Client", lambda token: "client")
    monkeypatch.setattr(github, "viewer", lambda client: "triage-bot")
    monkeypatch.setenv("GH_READ_TOKEN", "read-token")
    monkeypatch.delenv("TRIAGE_APP_CLIENT_ID", raising=False)
    monkeypatch.delenv("TRIAGE_APP_KEY_FILE", raising=False)
    monkeypatch.delenv("TRIAGE_APP_KEY", raising=False)
    monkeypatch.setattr(docs, "build", lambda cfg: made.append("docs"))
    monkeypatch.setattr(
        daemon,
        "poll",
        lambda db, cfg, client, token, apply, max_runs, parallel: made.append(
            ("poll", client, token(), apply, max_runs, parallel)
        ),
    )
    monkeypatch.setattr(
        daemon,
        "daemon",
        lambda db, cfg, client, token, apply: made.append(("daemon", client, token(), apply)),
    )
    return made


def test_the_lock_allows_one_holder(cfg):
    with cli._lock(cfg), pytest.raises(SystemExit, match="another"):
        cli._lock(cfg)
    cli._lock(cfg).close()


@pytest.mark.parametrize(
    "argv,call",
    [
        (["poll"], ("poll", "client", "read-token", False, None, None)),
        (["poll", "--apply", "--max-runs", "5"], ("poll", "client", "read-token", True, 5, None)),
        (
            ["poll", "--max-concurrent-runs", "16"],
            ("poll", "client", "read-token", False, None, 16),
        ),
        (["daemon", "--apply"], ("daemon", "client", "read-token", True)),
    ],
)
def test_poll_and_daemon(db, calls, argv, call):
    add_pr(db)
    running = add_run(db, status="running")
    cli.main(argv)
    assert calls == [call]
    # Each command that takes the lock ends the runs of a process that stopped.
    assert store.runs(db, SLUG, 1)[0]["id"] == running
    assert store.runs(db, SLUG, 1)[0]["error"] == "interrupted"


def test_a_stopped_command_interrupts_its_runs(db, calls, monkeypatch):
    add_pr(db)

    def poll(*args):
        add_run(db, status="running")
        raise KeyboardInterrupt

    monkeypatch.setattr(daemon, "poll", poll)
    with pytest.raises(KeyboardInterrupt):
        cli.main(["poll"])
    [run] = store.runs(db, SLUG, 1)
    assert (run["status"], run["error"]) == ("failed", "interrupted")


@pytest.mark.parametrize("name", ["SIGTERM", "SIGHUP"])
def test_a_signal_stops_a_command_as_ctrl_c_does(db, calls, monkeypatch, name):
    sent = getattr(signal, name)
    monkeypatch.setattr(daemon, "poll", lambda *args: os.kill(os.getpid(), sent))
    old = signal.signal(sent, signal.SIG_DFL)
    try:
        with pytest.raises(KeyboardInterrupt):
            cli.main(["poll"])
        # With `nohup`, the signal stays ignored.
        signal.signal(sent, signal.SIG_IGN)
        cli.main(["poll"])
    finally:
        signal.signal(sent, old)


def test_max_runs_refuses_a_negative_count(calls, capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["poll", "--max-runs", "-1"])
    assert e.value.code == 2 and "--max-runs: must be 0 or more" in capsys.readouterr().err
    assert calls == []


@pytest.mark.parametrize("value", ["0", "17", "x"])
def test_max_concurrent_runs_flag_is_1_to_16(calls, capsys, value):
    with pytest.raises(SystemExit) as e:
        cli.main(["poll", "--max-concurrent-runs", value])
    assert e.value.code == 2 and "--max-concurrent-runs" in capsys.readouterr().err
    assert calls == []


def test_commands_wait_for_the_lock(cfg, calls):
    with cli._lock(cfg):
        for argv in (
            ["poll"],
            ["daemon"],
            ["triage", SLUG, "1"],
        ):
            with pytest.raises(SystemExit, match="another"):
                cli.main(argv)
    assert calls == []


def test_apply_refuses_the_token_of_a_reviewer(calls, monkeypatch):
    monkeypatch.setattr(github, "viewer", lambda client: "Eve")
    for argv in (["poll", "--apply"], ["daemon", "--apply"], ["triage", SLUG, "1", "--apply"]):
        with pytest.raises(SystemExit, match="not of a reviewer"):
            cli.main(argv)
    assert calls == []
    cli.main(["poll"])
    assert calls == [("poll", "client", "read-token", False, None, None)]


def test_the_tokens_of_a_github_app_replace_the_others(calls, monkeypatch, caplog):
    asked = []

    def tokens(slugs, apply):
        asked.append((slugs, apply))
        return (lambda: "app-write"), (lambda: "app-read")

    monkeypatch.setattr(github_app, "tokens", tokens)
    monkeypatch.setattr(github, "token", None)
    monkeypatch.setattr(github, "Client", lambda token: token())
    monkeypatch.delenv("GH_READ_TOKEN")
    cli.main(["poll", "--apply"])
    cli.main(["daemon"])
    assert calls == [
        ("poll", "app-write", "app-read", True, None, None),
        ("daemon", "app-write", "app-read", False),
    ]
    assert asked == [([SLUG], True), ([SLUG], False)]
    assert "GH_READ_TOKEN" not in caplog.text


def test_with_no_read_token_the_tools_get_the_write_token(calls, monkeypatch, caplog):
    monkeypatch.delenv("GH_READ_TOKEN")
    cli.main(["poll"])
    assert calls == [("poll", "client", "write-token", False, None, None)]
    assert "GH_READ_TOKEN is not set" in caplog.text


def test_triage(cfg, db, calls, monkeypatch, capsys):
    add_pr(db)
    labels = {"new": ["bug"], "applied": False}
    run_id = add_run(db, output=json.dumps(output_value()), labels=json.dumps(labels))
    given = []
    # The usage is read before the limits are checked. The fake read keeps the row.
    monkeypatch.setattr(usage, "update", lambda db, last: given.append("usage"))
    monkeypatch.setattr(
        facts, "refresh_pr", lambda db, cfg, client, slug, n: given.append("refresh") or n == 1
    )

    def run(db, cfg, client, token, slug, number, trigger, apply):
        given.append((client, token(), slug, number, trigger, apply))
        return run_id

    monkeypatch.setattr(triage, "run", run)
    cli.main(["triage", SLUG, "1"])
    assert given == ["usage", "refresh", ("client", "read-token", SLUG, 1, "manual", False)]
    out = json.loads(capsys.readouterr().out)
    assert out == {"run": run_id, "output": output_value(), "labels": labels}
    with pytest.raises(SystemExit, match="does not exist"):
        cli.main(["triage", SLUG, "2"])
    # A manual run waits for the usage limits too.
    triage_assigner.init(db, cfg)
    add_usage(db, session=100, read_at=store.now(), resets_at=None)
    given.clear()
    with pytest.raises(SystemExit, match="runs held at the usage limits: Session 100%"):
        cli.main(["triage", SLUG, "1"])
    assert given == ["usage"]


def test_dry_run_prints_the_exact_prompt_and_message(cfg, db, calls, monkeypatch, capsys):
    diff = {"complete": True, "files": [], "omitted": [], "loc": {}, "changed": []}
    doc = document.build(cfg, make_repo(), pr_node(), diff, {}, [], {}, {})
    given = []

    def prepare(db, cfg, client, slug, n, draft):
        # Like `triage`, a dry run takes a draft.
        assert draft
        given.append(store.open_files(db, slug))
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            db.execute("DELETE FROM run")
        return {"doc": doc}

    monkeypatch.setattr(triage, "prepare", prepare)
    monkeypatch.setattr(github, "viewer", lambda client: "eve")
    add_pr(db)
    add_run(db, status="running")
    # It takes no lock and opens the database read-only, so it runs beside the daemon.
    with cli._lock(cfg):
        cli.main(["triage", SLUG, "1", "--dry-run"])
    assert [r["status"] for r in store.runs(db, SLUG, 1)] == ["running"]
    assert [[p["number"] for p in prs] for prs in given] == [[1]]
    system = triage.system_prompt(cfg, cfg.repo(SLUG))
    expected = f"# System prompt\n\n{system}\n\n# User message\n\n{document.message(doc)}\n"
    assert capsys.readouterr().out == expected


def test_dry_run_with_no_database_has_no_overlap(cfg, calls, monkeypatch):
    # The fixture `calls` makes the database.
    for f in cfg.var.glob("triage.sqlite*"):
        f.unlink()
    given = []
    monkeypatch.setattr(
        triage, "prepare", lambda db, *args, **kw: given.append(db) or {"doc": None}
    )
    monkeypatch.setattr(document, "message", lambda doc: "")
    cli.main(["triage", SLUG, "1", "--dry-run"])
    assert given == [None] and not store.path(cfg).exists()


def test_labels_sets_descriptions_only_with_apply(cfg, calls, monkeypatch, capsys):
    a, same, gone = (config.Tag(x, f"New {x}.") for x in ("a", "same", "gone"))
    virtual = config.Tag("v", "Virtual.", field="webgpu.true", virtual=True)
    monkeypatch.setattr(cfg, "repos", [config.Repo("o/r", tags=[a, same, gone, virtual])])
    found = [
        {"id": "1", "name": "A", "color": "x", "description": None},
        {"id": "2", "name": "same", "color": "x", "description": "New same."},
        {"id": "3", "name": "v", "color": "x", "description": "Old"},
        {"id": "4", "name": "other", "color": "x", "description": "Old"},
    ]
    monkeypatch.setattr(github, "labels", lambda client, slug: found)
    monkeypatch.setattr(github, "describe_label", lambda client, *args: calls.append(args))
    cli.main(["labels"])
    assert calls == []
    assert capsys.readouterr().out == "o/r: a\n- \n+ New a.\no/r: gone: not on GitHub\n"
    cli.main(["labels", "--apply"])
    assert calls == [("1", "New a.")]


def test_docs_takes_no_token_and_no_lock(cfg, calls, monkeypatch):
    monkeypatch.setattr(github, "token", None)
    with cli._lock(cfg):
        cli.main(["docs"])
    assert calls == ["docs"]
