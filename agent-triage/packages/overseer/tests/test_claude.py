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


def user(*blocks):
    return event("user", message={"role": "user", "content": list(blocks)})


def tool_use(id, input, name=TOOL):
    return {"type": "tool_use", "id": id, "name": name, "input": input}


def tool_result(id, content, is_error=False):
    return {"type": "tool_result", "tool_use_id": id, "content": content, "is_error": is_error}


def result(**fields):
    base = {
        "subtype": "success",
        "structured_output": OUTPUT,
        "usage": {
            "input_tokens": 5,
            "output_tokens": 7,
            "output_tokens_details": {"thinking_tokens": 4},
            "service_tier": "standard",
        },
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


def run(transcript=None, **over):
    args = {
        "system": "rules",
        "message": json.dumps({"pr": {"number": 1}}),
        "schema": SCHEMA,
        "model": "claude-sonnet-5-5",
        "effort": "medium",
        "server_args": ["--limit", "40"],
        "token": "gh-secret",
        "transcript": transcript or claude.Transcript(),
        "max_output_tokens": 64000,
        "max_thinking_tokens": 32000,
    }
    return claude.run(**args | over)


def test_run_isolates_the_process(fake_cli, monkeypatch):
    monkeypatch.setenv("GH_TOKEN", "secret")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "/config")
    monkeypatch.setenv("CLAUDE_CODE_MAX_OUTPUT_TOKENS", "1")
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
        usage={"input_tokens": 5, "output_tokens": 7, "thinking_tokens": 4},
        model="claude-sonnet-5-5",
        cost_usd=0.5,
        duration_ms=1200,
    )
    [(args, kwargs, config, mode)] = calls
    # The token limits come from the arguments, not from the environment of the overseer.
    limits = {"CLAUDE_CODE_MAX_OUTPUT_TOKENS": "64000", "MAX_THINKING_TOKENS": "32000"}
    assert set(kwargs["env"]) <= set(claude.ENV) | set(limits)
    assert {k: kwargs["env"][k] for k in limits} == limits
    assert "GH_TOKEN" not in kwargs["env"] and kwargs["env"]["CLAUDE_CONFIG_DIR"] == "/config"
    assert args[args.index("--system-prompt") + 1] == "rules"
    assert args[args.index("--tools") + 1] == args[args.index("--setting-sources") + 1] == ""
    assert json.loads(args[args.index("--json-schema") + 1]) == SCHEMA
    assert {"--restricted", "--strict-mcp-config", "--no-session-persistence"} <= set(args)
    assert args[args.index("--thinking-display") + 1] == "summarized"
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


def no_times(transcript):
    """The entries without `at`."""
    return [{k: v for k, v in e.items() if k != "at"} for e in transcript.entries]


def test_run_keeps_the_transcript_in_order(fake_cli):
    script = printer(
        init(),
        assistant({"type": "thinking", "thinking": "Hmm.", "signature": "x"}),
        assistant({"type": "thinking", "thinking": "", "signature": "x"}),
        assistant({"type": "text", "text": "Reading."}, tool_use("t1", {"path": "a.rs"})),
        user(tool_result("t1", [{"type": "text", "text": "fn a() {}"}, {"type": "image"}])),
        assistant(tool_use("t2", {"path": "b.rs"})),
        user(tool_result("t2", "no file 'b.rs' in head", is_error=True)),
        assistant({"type": "text", "text": "Done."}),
        user({"type": "text", "text": "ignored"}),
        event("user", message={"content": "ignored"}),
        result(),
    )
    fake_cli(script)
    transcript = claude.Transcript()
    run(transcript)
    assert no_times(transcript) == [
        {"kind": "thinking", "text": "Hmm."},
        {"kind": "text", "text": "Reading."},
        {"kind": "tool_use", "id": "t1", "tool": TOOL, "input": '{"path": "a.rs"}'},
        {"kind": "tool_result", "id": "t1", "text": "fn a() {}\n[image block]", "error": False},
        {"kind": "tool_use", "id": "t2", "tool": TOOL, "input": '{"path": "b.rs"}'},
        {"kind": "tool_result", "id": "t2", "text": "no file 'b.rs' in head", "error": True},
        {"kind": "text", "text": "Done."},
    ]


def test_run_keeps_the_transcript_of_a_failure(fake_cli):
    """A refused tool call stops the process, and the transcript shows it."""
    fake_cli(printer(init(), assistant(tool_use("t1", {"command": "ls"}, name="Bash")), result()))
    transcript = claude.Transcript()
    with pytest.raises(claude.TaskError, match="tool Bash"):
        run(transcript)
    assert no_times(transcript) == [
        {"kind": "tool_use", "id": "t1", "tool": "Bash", "input": '{"command": "ls"}'}
    ]


def test_transcript_times(monkeypatch):
    clock = iter([100, 103.21, 103.64])
    monkeypatch.setattr(claude.time, "monotonic", lambda: next(clock))
    transcript = claude.Transcript()
    transcript.add(assistant(tool_use("a", {})))
    transcript.add(user(tool_result("a", "x")))
    assert [e["at"] for e in transcript.entries] == [3.2, 3.6]


def test_transcript_caps(monkeypatch):
    monkeypatch.setattr(claude, "ENTRY_LIMIT", 10)
    monkeypatch.setattr(claude, "TRANSCRIPT_LIMIT", 25)
    transcript = claude.Transcript()
    for e in [
        assistant({"type": "text", "text": "a" * 12}),
        assistant({"type": "text", "text": "b" * 5}),
        user(tool_result("t", "c" * 20)),
        assistant({"type": "text", "text": "d"}),
        assistant({"type": "text", "text": "e"}),
    ]:
        transcript.add(e)
    assert no_times(transcript) == [
        {"kind": "text", "text": "a" * 10, "cut": True},
        {"kind": "text", "text": "b" * 5},
        # The id takes 1 of the last 10 characters.
        {"kind": "tool_result", "id": "t", "text": "c" * 9, "cut": True, "error": False},
        {"kind": "cut"},
    ]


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
