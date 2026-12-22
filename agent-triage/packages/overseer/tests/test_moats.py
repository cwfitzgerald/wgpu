"""Tests of the safety moats of DESIGN.md that the other tests do not cover."""

import ast
import asyncio
import inspect
from types import SimpleNamespace

from triage_mcp import git as mcp_git
from triage_mcp import server as tools
from triage_overseer import claude, crates, git


def test_claude_allows_exactly_the_tools_of_the_server(tmp_path):
    context = tools.Context(
        slug="o/r",
        number=1,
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
    assert config["args"][:3] == ["-I", "-m", "triage_mcp.server"]
    assert config["env"] == {"GH_TOKEN": "token"}


def test_git_has_no_command_that_makes_a_working_tree():
    # Each git command is a text constant of these modules, so a command that writes files
    # of a PR to disk shows here.
    banned = {"checkout", "switch", "restore", "worktree", "clone", "reset", "stash", "apply", "am"}
    banned |= {"merge", "rebase", "cherry-pick", "--work-tree", "GIT_WORK_TREE", "core.worktree"}
    for module in (mcp_git, git, crates):
        tree = ast.parse(inspect.getsource(module))
        texts = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)}
        assert not {t for t in texts if isinstance(t, str) and t.split("=")[0] in banned}
    for function in (git.fetch, crates.tree):
        assert "--bare" in inspect.getsource(function)
