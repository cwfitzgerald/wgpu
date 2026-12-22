"""Tests of the safety moats of DESIGN.md that the other tests do not cover."""

import subprocess
import sys

import pytest

from conftest import commit
from triage_mcp import git, github
from triage_mcp import server as tools


def test_the_read_client_refuses_mutations():
    client = github.ReadClient("token")
    client.http = None  # A request would fail; the refusal comes first.
    with pytest.raises(ValueError, match="cannot write"):
        client.run("mutation { addLabelsToLabelable(input: {}) { clientMutationId } }")


def test_the_server_loads_only_triage_mcp():
    # So the server process has no client that can send a mutation, and no fetch.
    code = "import sys, triage_mcp.server; print(*(m for m in sys.modules if 'triage' in m))"
    run = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    modules = run.stdout.split()
    assert "triage_mcp.server" in modules
    assert all(m.startswith("triage_mcp") for m in modules), modules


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
    hook = work / ".git" / "hooks" / "reference-transaction"
    hook.parent.mkdir(exist_ok=True)
    (work / "a.rs").write_text("a\n")
    base = commit(work, "base")
    (work / "a.rs").write_text("b\n")
    head = commit(work, "head")
    assert "+b" in git.diff(work / ".git", base, head)
    assert "+b" in git.diff(work / ".git", base, head, "a.rs")
    assert git.commit(work / ".git", head)
    hook.symlink_to(script)
    git.run(work / ".git", "update-ref", "refs/x", head)
    assert not canary.exists()
    assert not {"GH_TOKEN", "HOME"} & set(git._env(work / ".git"))


def test_a_large_file_is_binary_to_diff_and_too_large_to_read(work):
    (work / "big.txt").write_text("")
    base = commit(work, "base")
    (work / "big.txt").write_text("line\n" * 1_000_000)
    head = commit(work, "head")
    assert "Binary files" in git.diff(work / ".git", base, head)
    with pytest.raises(ValueError, match="larger than"):
        git.show(work / ".git", head, "big.txt")


def test_a_line_range_that_ends_before_it_starts():
    assert tools._lines("a\nb\nc\n", 2, 1) == "2\tb\n[lines 3 to 3 not shown]"
