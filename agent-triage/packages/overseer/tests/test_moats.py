"""Tests of the safety moats of DESIGN.md that the other tests do not cover."""

import asyncio
from types import SimpleNamespace

from triage_mcp import server as tools
from triage_overseer import claude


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
