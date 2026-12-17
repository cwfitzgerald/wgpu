import json
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from triage_overseer import claude

OUTPUT = {"summary": "Fixes a typo."}
SCHEMA = {"type": "object"}
TOOL = "mcp__harness__read_file"


def event(kind, **fields) -> dict:
    return {"type": kind, **fields}


def init(tools=tuple(claude.ALLOWED), servers=({"name": "harness", "status": "connected"},)):
    return event("system", subtype="init", tools=list(tools), mcp_servers=list(servers))


def assistant(*blocks):
    return event("assistant", message={"content": list(blocks)})


def result(**fields):
    base = {
        "subtype": "success",
        "structured_output": OUTPUT,
        "usage": {"input_tokens": 5, "output_tokens": 7, "service_tier": "standard"},
        "modelUsage": {"claude-sonnet-5-5": {}},
    }
    return event("result", **base | fields)


def check_all(*events):
    seen = {}
    for e in events:
        claude.check(e, seen)
    return seen


def test_check_accepts_the_allowed_tools():
    seen = check_all(init(), assistant({"type": "tool_use", "name": TOOL}), result())
    assert set(seen) == {"init", "result"}


@pytest.mark.parametrize(
    "events,match",
    [
        ([init(tools=[*claude.ALLOWED, "Bash"])], "tools"),
        ([init(tools=sorted(claude.ALLOWED - {TOOL}))], "tools"),
        ([init(tools=[*claude.ALLOWED, TOOL])], "tools"),
        ([init(servers=[{"name": "harness", "status": "failed"}])], "MCP"),
        ([init(servers=[])], "MCP"),
        ([init(servers=[{"name": "harness", "status": "connected"}, {"name": "x"}])], "MCP"),
        ([init(), assistant({"type": "tool_use", "name": "Read"})], "tool Read"),
        ([init(), event("assistant", message="text")], "Invalid"),
        ([result()], "no init"),
    ],
)
def test_check_refuses(events, match):
    with pytest.raises(claude.ClaudeError, match=match):
        check_all(*events)


@pytest.fixture
def fake_cli(monkeypatch):
    """Replace the CLI with a Python script. Return the `(args, kwargs, mcp config)` of each run."""
    popen = subprocess.Popen
    calls = []

    def install(script):
        def launch(args, **kwargs):
            config = Path(args[args.index("--mcp-config") + 1])
            mode = stat.S_IMODE(config.stat().st_mode)
            calls.append((args, kwargs, json.loads(config.read_text()), mode))
            return popen([sys.executable, "-c", script], **kwargs)

        monkeypatch.setattr(claude.subprocess, "Popen", launch)
        return calls

    return install


def printer(*events, before="") -> str:
    """A script that runs `before`, then prints `events` as stream-json."""
    text = "".join(json.dumps(e) + "\n" for e in events)
    return f"import json, os, sys\n{before}\nsys.stdout.write({text!r})"


def run(**over):
    args = {
        "system": "rules",
        "message": json.dumps({"pr": {"number": 1}}),
        "schema": SCHEMA,
        "model": "claude-sonnet-5-5",
        "effort": "medium",
        "server_args": ["--limit", "40"],
        "token": "gh-secret",
    }
    return claude.run(**args | over)


def test_run_isolates_the_process(fake_cli, monkeypatch):
    monkeypatch.setenv("GH_TOKEN", "secret")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "/config")
    before = "assert os.listdir('.') == []\nassert json.load(sys.stdin) == {'pr': {'number': 1}}\n"
    script = printer(
        init(),
        assistant({"type": "text", "text": "Reading."}, {"type": "tool_use", "name": TOOL}),
        assistant({"type": "text", "text": "Done."}),
        result(total_cost_usd=0.5, duration_ms=1200),
        before=before,
    )
    calls = fake_cli(script)
    out = run()
    assert out == claude.Result(
        output=OUTPUT,
        notes=["Reading.", "Done."],
        usage={"input_tokens": 5, "output_tokens": 7},
        model="claude-sonnet-5-5",
        cost_usd=0.5,
        duration_ms=1200,
    )
    [(args, kwargs, config, mode)] = calls
    assert set(kwargs["env"]) <= set(claude.ENV)
    assert "GH_TOKEN" not in kwargs["env"] and kwargs["env"]["CLAUDE_CONFIG_DIR"] == "/config"
    assert args[args.index("--system-prompt") + 1] == "rules"
    assert args[args.index("--tools") + 1] == ""
    assert json.loads(args[args.index("--json-schema") + 1]) == SCHEMA
    assert {"--restricted", "--strict-mcp-config", "--no-session-persistence"} <= set(args)
    assert "--safe-mode" not in args
    assert not any("gh-secret" in a for a in args)
    server = config["mcpServers"]["harness"]
    assert server["env"] == {"GH_TOKEN": "gh-secret"}
    assert server["args"][-2:] == ["--limit", "40"]
    assert mode == 0o600


@pytest.mark.parametrize(
    "events,error,match",
    [
        ([init(), result(subtype="success", is_error=True, result="Not logged in")],
         claude.ClaudeError, "Not logged in"),
        ([init(tools=["Bash"]), result()], claude.ClaudeError, "tools"),
        ([init()], claude.ClaudeError, "no result"),
        ([init(), result(subtype="error_max_turns", is_error=True)], claude.TaskError, "failed"),
        ([init(), result(subtype="success", is_error=True, result="Prompt is too long")],
         claude.TaskError, "too long"),
        ([init(), result(structured_output=None)], claude.TaskError, "no structured output"),
    ],
)  # fmt: skip
def test_run_errors(fake_cli, events, error, match):
    fake_cli(printer(*events))
    with pytest.raises(error, match=match) as raised:
        run()
    assert (error is claude.TaskError) == isinstance(raised.value, claude.TaskError)


def test_run_exit_code_and_timeout(fake_cli):
    fake_cli(printer(init(), before="sys.stderr.write('boom'); sys.exit(3)"))
    with pytest.raises(claude.ClaudeError, match="code 3 and no result: boom") as raised:
        run()
    assert not isinstance(raised.value, claude.TaskError)
    fake_cli(printer(init(), result()) + "\nsys.stdout.flush(); sys.exit(3)")
    with pytest.raises(claude.ClaudeError, match="exited with code 3$"):
        run()
    fake_cli("import time; time.sleep(30)")
    with pytest.raises(claude.TaskError, match="timed out"):
        run(timeout=0.5)


def test_stop_ends_the_process_at_once(fake_cli, monkeypatch):
    monkeypatch.setattr(claude, "STOP", threading.Event())
    calls = fake_cli("import time; time.sleep(30)")
    timer = threading.Timer(0.05, claude.STOP.set)
    timer.start()
    start = time.monotonic()
    with pytest.raises(claude.Stopped):
        run()
    assert time.monotonic() - start < 3 and len(calls) == 1
    # With `STOP` set, no process starts.
    with pytest.raises(claude.Stopped):
        run()
    assert len(calls) == 1


def test_run_stops_a_child_that_holds_the_pipes(fake_cli, monkeypatch):
    """A child of the CLI, such as the MCP server, can keep stdout open after the CLI exits."""
    monkeypatch.setattr(claude, "EXIT_GRACE", 0.2)
    child = (
        "import subprocess; subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])"
    )
    fake_cli(printer(init(), result(), before=child))
    assert run().output == OUTPUT
    # The last line has no line break.
    fake_cli(printer(init(), result(), before=child).replace("\\n')", "')"))
    assert run().output == OUTPUT
