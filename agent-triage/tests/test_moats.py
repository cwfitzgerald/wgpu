"""Tests of the safety moats of DESIGN.md that the other tests do not cover."""

import asyncio
from types import SimpleNamespace

import pytest
from conftest import commit

from triage_harness import claude, git, github, tools


def test_the_read_client_refuses_mutations():
    client = github.ReadClient("token")
    client.http = None  # A request would fail; the refusal comes first.
    with pytest.raises(ValueError, match="cannot write"):
        client.run("mutation { addLabelsToLabelable(input: {}) { clientMutationId } }")


def test_git_ignores_config_and_programs_from_the_environment(work, tmp_path, monkeypatch):
    canary = tmp_path / "ran"
    script = tmp_path / "x.sh"
    script.write_text(f"#!/bin/sh\ntouch {canary}\n")
    script.chmod(0o755)
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "diff.external")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", str(script))
    monkeypatch.setenv("GIT_EXTERNAL_DIFF", str(script))
    monkeypatch.setenv("GH_TOKEN", "secret")
    (work / "a.rs").write_text("a\n")
    base = commit(work, "base")
    (work / "a.rs").write_text("b\n")
    head = commit(work, "head")
    assert "+b" in git.diff(work / ".git", base, head)
    assert "+b" in git.diff(work / ".git", base, head, "a.rs")
    assert git.commit(work / ".git", head)
    assert not canary.exists()
    assert "GH_TOKEN" not in git._env(work / ".git")


def test_a_large_file_is_binary_to_diff_and_too_large_to_read(work):
    (work / "big.txt").write_text("")
    base = commit(work, "base")
    (work / "big.txt").write_text("line\n" * 1_000_000)
    head = commit(work, "head")
    assert "Binary files" in git.diff(work / ".git", base, head)
    with pytest.raises(ValueError, match="larger than"):
        git.show(work / ".git", head, "big.txt")


def test_claude_allows_exactly_the_tools_of_the_server(tmp_path):
    context = tools.Context(
        slug="o/r",
        readable=["o/r"],
        trees={"base": tools.Tree(tmp_path, "b"), "head": tools.Tree(tmp_path, "h")},
        checks={},
        store=str(tmp_path / "none.sqlite"),
        docs=[],
    )
    app = tools.server(context, SimpleNamespace(), tmp_path / "trace", 1)
    names = {t.name for t in asyncio.run(app.list_tools())}
    assert names == set(claude.TOOLS)


def test_the_server_config_is_isolated():
    config = claude.server_config(["--limit", "1"], "token")["mcpServers"][claude.SERVER]
    assert config["args"][:3] == ["-I", "-m", "triage_harness.tools"]
    assert config["env"] == {"GH_TOKEN": "token"}


def test_a_line_range_that_ends_before_it_starts():
    assert tools._lines("a\nb\nc\n", 2, 1) == "2\tb\n[lines 3 to 3 not shown]"
