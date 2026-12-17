import argparse

import pytest

from conftest import SLUG, make_repo
from triage_mcp import github
from triage_overseer import claude, cli, triage

OPEN_PRS = [{"number": 9}]


@pytest.fixture
def open_pr_reads(monkeypatch) -> list[str]:
    """Fake `open_pr_files` and return the repositories that it read."""
    reads = []

    def open_pr_files(client, slug):
        reads.append(slug)
        return OPEN_PRS

    monkeypatch.setattr(github, "open_pr_files", open_pr_files)
    return reads


def test_poll_skips_logged_and_failed_prs(cfg, monkeypatch, capsys, open_pr_reads):
    triage._write(triage.log_path(cfg, SLUG, 1), {"labels": {"applied": True}})
    # A log of a run without `--apply` does not stop `poll --apply`.
    triage._write(triage.log_path(cfg, SLUG, 6), {"labels": {"applied": False}})
    triage._write(triage.failure_path(cfg, SLUG, 2), [{}] * triage.MAX_FAILURES)
    triage._write(triage.failure_path(cfg, SLUG, 3), [{}] * (triage.MAX_FAILURES - 1))
    # `o/t` has no PR to triage, and `o/u` only a PR with a log.
    cfg.repos += [make_repo(slug="o/t"), make_repo(slug="o/u")]
    triage._write(triage.log_path(cfg, "o/u", 1), {"labels": {"applied": True}})
    ready = {SLUG: [1, 2, 3, 4, 5, 6], "o/t": [], "o/u": [1]}
    monkeypatch.setattr(github, "ready_prs", lambda client, slug, since: ready[slug])
    calls = []

    def fake(cfg, client, token, slug, number, apply, open_prs):
        assert open_prs is OPEN_PRS
        calls.append((number, apply))
        if number == 4:
            raise triage.Failed(f"{slug}#4: boom")
        return {"labels": {"new": ["bug"]}}

    monkeypatch.setattr(triage, "triage", fake)
    cli._poll(cfg, None, "t", argparse.Namespace(apply=True))
    assert calls == [(3, True), (4, True), (5, True), (6, True)]
    assert open_pr_reads == [SLUG]
    out, err = capsys.readouterr()
    assert out == "o/r#3: ['bug']\no/r#5: ['bug']\no/r#6: ['bug']\n"
    assert err == "failed: o/r#4: boom\n"


def test_poll_stops_at_a_cli_error(cfg, monkeypatch, open_pr_reads):
    monkeypatch.setattr(github, "ready_prs", lambda client, slug, since: [1, 2])
    calls = []

    def fake(cfg, client, token, slug, number, apply, open_prs):
        calls.append(number)
        raise claude.ClaudeError("Not logged in")

    monkeypatch.setattr(triage, "triage", fake)
    with pytest.raises(claude.ClaudeError):
        cli._poll(cfg, None, "t", argparse.Namespace(apply=False))
    assert calls == [1]


def test_poll_without_apply_skips_each_logged_pr(cfg, monkeypatch, open_pr_reads):
    triage._write(triage.log_path(cfg, SLUG, 1), {"labels": {"applied": False}})
    monkeypatch.setattr(github, "ready_prs", lambda client, slug, since: [1])
    monkeypatch.setattr(triage, "triage", lambda *a: pytest.fail("triaged a logged PR"))
    cli._poll(cfg, None, "t", argparse.Namespace(apply=False))
