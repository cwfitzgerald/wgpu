"""One `claude -p` process for one PR, with the read-only tools of `triage_mcp.server` only.

See DESIGN.md, "Model process".
"""

import contextlib
import json
import os
import selectors
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

TIMEOUT = 15 * 60
EXIT_GRACE = 2
MAX_OUTPUT_BYTES = 32 * 1024 * 1024
# The end of stderr that the overseer keeps for the error message.
STDERR_TAIL = 1000
# The limits of the transcript: characters of each string of an entry, and of all strings.
ENTRY_LIMIT = 200_000
TRANSCRIPT_LIMIT = 4_000_000
# The environment of the process: the variables that the CLI login needs, and no tokens.
ENV = ("HOME", "USER", "LOGNAME", "PATH", "LANG", "LC_ALL", "TMPDIR", "CLAUDE_CONFIG_DIR")
SERVER = "harness"
# The tools of `triage_mcp.server`. `tests/test_moats.py` checks that the lists match.
TOOLS = [
    "read_file",
    "list_dir",
    "grep",
    "git_log",
    "show_commit",
    "diff_file",
    "read_doc",
    "list_doc",
    "outline_doc",
    "search_docs",
    "pr_commits",
    "read_ci_log",
    "grep_ci_log",
    "search_github",
    "get_issue_or_pr",
]
ALLOWED = {"StructuredOutput", *(f"mcp__{SERVER}__{t}" for t in TOOLS)}
# Set to stop each process at once, such as at Ctrl-C. The processes are in their own session, so
# SIGINT does not get to them.
STOP = threading.Event()


class ClaudeError(RuntimeError):
    """The process failed or its output was invalid."""


class TaskError(ClaudeError):
    """The process failed on this input, such as by a timeout. The CLI itself works."""


class Stopped(BaseException):
    """`STOP` is set. Not an `Exception`, so that no run stores it as a failure."""


@dataclass
class Result:
    output: object
    """The structured output, which the caller validates."""
    usage: dict
    model: str
    cost_usd: float | None
    duration_ms: int | None


def command(system: str, schema: dict, model: str, effort: str, mcp_config: Path) -> list[str]:
    """The command: the tools of `mcp_config` only, and no settings, plugins or session."""
    return [
        "claude",
        "--print",
        "--model",
        model,
        "--effort",
        effort,
        # Not in `claude --help`. Without it, each `thinking` block is empty.
        "--thinking-display",
        "summarized",
        "--output-format",
        "stream-json",
        "--verbose",
        "--json-schema",
        json.dumps(schema),
        "--system-prompt",
        system,
        "--tools",
        "",
        "--restricted",
        "--setting-sources",
        "",
        "--strict-mcp-config",
        "--mcp-config",
        str(mcp_config),
        "--allowedTools",
        ",".join(sorted(ALLOWED - {"StructuredOutput"})),
        "--disable-slash-commands",
        "--no-session-persistence",
        "--permission-mode",
        "dontAsk",
        "--permission-prompts",
        "none",
    ]


def server_config(server_args: list[str], token: str) -> dict:
    """The MCP config of `triage_mcp.server`. Only the server gets the GitHub token."""
    # `-I`: no `PYTHON*` variables, and no script or working directory on `sys.path`.
    cmd = [sys.executable, "-I", "-m", "triage_mcp.server", *server_args]
    return {
        "mcpServers": {
            SERVER: {
                "type": "stdio",
                "command": cmd[0],
                "args": cmd[1:],
                "env": {"GH_TOKEN": token},
            }
        }
    }


class Transcript:
    """The ordered text, thinking, tool calls and tool results of one process.

    `at` of an entry is the seconds from the creation of the transcript to the event of the entry.
    Each string of an entry is cut at `ENTRY_LIMIT` characters, and all strings together at
    `TRANSCRIPT_LIMIT`. An entry with a cut string has `"cut": true`. One entry `{"kind": "cut"}`
    takes the place of the entries that come after the total limit, if there are any. The text is
    hostile: it is data only.
    """

    def __init__(self) -> None:
        self.entries: list[dict] = []
        self.left = TRANSCRIPT_LIMIT
        self.start = time.monotonic()

    def add(self, event: dict) -> None:
        """Add the entries of an `assistant` or `user` event. Ignore other events and blocks."""
        kind = event.get("type")
        message = event.get("message")
        blocks = message.get("content") if isinstance(message, dict) else None
        if kind not in ("assistant", "user") or not isinstance(blocks, list):
            return
        for b in blocks:
            if not isinstance(b, dict):
                continue
            match (kind, b.get("type")):
                case ("assistant", "text"):
                    self._entry("text", text=_text(b.get("text")))
                case ("assistant", "thinking") if b.get("thinking"):
                    self._entry("thinking", text=_text(b.get("thinking")))
                case ("assistant", "tool_use"):
                    use, tool = _text(b.get("id")), _text(b.get("name"))
                    self._entry("tool_use", id=use, tool=tool, input=_text(b.get("input")))
                case ("user", "tool_result"):
                    use, error = _text(b.get("tool_use_id")), b.get("is_error") is True
                    self._entry("tool_result", id=use, text=_content(b.get("content")), error=error)

    def _entry(self, kind: str, **fields) -> None:
        if self.left <= 0:
            if self.entries[-1:] != [{"kind": "cut"}]:
                self.entries.append({"kind": "cut"})
            return
        entry = {"kind": kind, "at": round(time.monotonic() - self.start, 1)}
        for key, value in fields.items():
            if isinstance(value, str):
                kept = value[: min(ENTRY_LIMIT, self.left)]
                self.left -= len(kept)
                if len(kept) < len(value):
                    entry["cut"] = True
                value = kept
            entry[key] = value
        self.entries.append(entry)


def _text(value) -> str:
    """`value` if it is a string, else its JSON text."""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False) if value is not None else ""


def _content(content) -> str:
    """The text of the content of a tool result: a string, or a list of blocks."""
    if not isinstance(content, list):
        return _text(content)
    return "\n".join(
        _text(c.get("text")) if c.get("type") == "text" else f"[{_text(c.get('type'))} block]"
        for c in content
        if isinstance(c, dict)
    )


def check(event: dict, seen: dict) -> None:
    """Raise if the CLI offers or calls a tool other than `ALLOWED`, or lacks the MCP server.

    Keep the `init` and `result` events in `seen`.
    """
    kind = event.get("type")
    if kind == "system" and event.get("subtype") == "init":
        tools, servers = event.get("tools"), event.get("mcp_servers")
        connected = [(s.get("name"), s.get("status")) for s in servers or []]
        if not isinstance(tools, list) or set(tools) != ALLOWED or len(tools) != len(ALLOWED):
            raise ClaudeError(f"Claude started with tools {tools}")
        if connected != [(SERVER, "connected")]:
            raise ClaudeError(f"Claude started with MCP servers {servers}")
        seen["init"] = event
    elif kind == "assistant":
        for block in _blocks(event):
            # Text of the PR can make the model call a tool that does not exist. The CLI refuses
            # it, and the PR fails.
            if block.get("type") == "tool_use" and block.get("name") not in ALLOWED:
                raise TaskError(f"Claude called the tool {block.get('name')}")
    elif kind == "result":
        if "init" not in seen:
            raise ClaudeError("Claude gave no init event")
        seen["result"] = event


def _blocks(event: dict) -> list[dict]:
    message = event.get("message")
    blocks = message.get("content") if isinstance(message, dict) else None
    if not isinstance(blocks, list) or not all(isinstance(b, dict) for b in blocks):
        raise ClaudeError("Invalid Claude message")
    return blocks


def _stop(process: subprocess.Popen) -> None:
    """Stop the process group, including the MCP server."""
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(process.pid, signal.SIGTERM)
    with contextlib.suppress(subprocess.TimeoutExpired):
        process.wait(timeout=2)
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()


def _events(process: subprocess.Popen, stderr: bytearray, timeout: float):
    """Yield the JSON events of the process, and keep the end of its stderr in `stderr`.

    Raise `TaskError` at the timeout or the size limit, and `Stopped` when `STOP` is set.
    """
    deadline = time.monotonic() + timeout
    buffer, total, exited = b"", 0, None
    with selectors.DefaultSelector() as selector:
        selector.register(process.stdout, selectors.EVENT_READ)
        selector.register(process.stderr, selectors.EVENT_READ)
        while selector.get_map():
            if STOP.is_set():
                raise Stopped
            if time.monotonic() >= deadline:
                raise TaskError("Claude process timed out")
            if exited is None and process.poll() is not None:
                exited = time.monotonic()
            ready = selector.select(timeout=0.1)
            # A child of the CLI, such as the MCP server, can hold the pipes after the CLI exits.
            if not ready and exited is not None and time.monotonic() >= exited + EXIT_GRACE:
                break
            for key, _ in ready:
                data = os.read(key.fd, 65536)
                total += len(data)
                if total > MAX_OUTPUT_BYTES:
                    raise TaskError("Claude output exceeded the size limit")
                if not data:
                    selector.unregister(key.fileobj)
                if key.fileobj is process.stderr:
                    stderr += data
                    del stderr[:-STDERR_TAIL]
                    continue
                *lines, buffer = (buffer + data).split(b"\n")
                yield from _parse(lines)
    # The last line can lack a line break.
    yield from _parse([buffer])


def _parse(lines: list[bytes]):
    """Yield the JSON event of each line that is not empty."""
    for line in lines:
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except (ValueError, UnicodeDecodeError) as error:
            raise ClaudeError("Invalid JSON from Claude") from error
        if not isinstance(event, dict):
            raise ClaudeError("Invalid Claude event")
        yield event


def run(
    system: str,
    message: str,
    schema: dict,
    model: str,
    effort: str,
    server_args: list[str],
    token: str,
    transcript: Transcript,
    *,
    max_output_tokens: int,
    max_thinking_tokens: int,
    timeout: float = TIMEOUT,
) -> Result:
    """Run one process on the user message `message` in an empty directory with the environment
    `ENV`. Add its events to `transcript`, also when it fails.

    The token limits go to the CLI as `CLAUDE_CODE_MAX_OUTPUT_TOKENS` and `MAX_THINKING_TOKENS`.

    Raise `ClaudeError` if the CLI fails, and `TaskError` if it fails only on this input. Raise
    `Stopped` when `STOP` is set.
    """
    if STOP.is_set():
        raise Stopped
    seen, stderr = {}, bytearray()
    env = {k: os.environ[k] for k in ENV if k in os.environ}
    env |= {
        "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(max_output_tokens),
        "MAX_THINKING_TOKENS": str(max_thinking_tokens),
    }
    with (
        tempfile.TemporaryDirectory(prefix="triage-overseer-") as directory,
        tempfile.TemporaryDirectory(prefix="triage-overseer-mcp-") as private,
        tempfile.TemporaryFile() as stdin,
    ):
        # A file and not an argument, so that `ps` does not show the token.
        config = Path(private) / "mcp.json"
        config.touch(mode=0o600)
        config.write_text(json.dumps(server_config(server_args, token)))
        stdin.write(message.encode())
        stdin.seek(0)
        process = subprocess.Popen(
            command(system, schema, model, effort, config),
            cwd=directory,
            env=env,
            stdin=stdin,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        try:
            for event in _events(process, stderr, timeout):
                # Before `check`, so that the transcript shows a refused tool call.
                transcript.add(event)
                check(event, seen)
            code = process.wait(timeout=EXIT_GRACE)
        except subprocess.TimeoutExpired as error:
            raise ClaudeError("Claude closed its output and did not exit") from error
        finally:
            _stop(process)
            process.stdout.close()
            process.stderr.close()
    if "result" not in seen:
        detail = stderr.decode(errors="replace").strip()
        raise ClaudeError(f"Claude exited with code {code} and no result: {detail}")
    # The CLI can exit with an error code after an error result. The result tells the kind.
    result = seen["result"]
    if result.get("is_error") or result.get("subtype") != "success":
        detail = " ".join(str(result.get(k)) for k in ("errors", "result") if result.get(k))
        # An error result with the subtype `success`, such as a lost login, is a CLI error. A
        # prompt that is too long is not.
        task = result.get("subtype") != "success" or "prompt is too long" in detail.lower()
        raise (TaskError if task else ClaudeError)(f"Claude failed: {detail}")
    if code != 0:
        raise ClaudeError(f"Claude exited with code {code}")
    if result.get("structured_output") is None:
        raise TaskError("Claude gave no structured output")
    usage = result.get("usage", {})
    # `thinking_tokens` is a part of `output_tokens`.
    counts = usage | (usage.get("output_tokens_details") or {})
    cost = result.get("total_cost_usd")
    duration = result.get("duration_ms")
    return Result(
        output=result["structured_output"],
        usage={k: v for k, v in counts.items() if isinstance(v, int)},
        model=next(iter(result.get("modelUsage") or {}), model),
        cost_usd=float(cost) if isinstance(cost, int | float) else None,
        duration_ms=duration if isinstance(duration, int) else None,
    )
