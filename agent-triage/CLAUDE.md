# agent-triage

`DESIGN.md` is the contract between the code (`packages/*/src`), the prompt (`config/prompt.md`),
the guidance (`config/guidance/`) and the config (`config/triage.toml`). Keep them in step with it.

## Checks

Run these in `agent-triage/`.

- Tests: `uv run pytest`. They use fakes and do not touch the network, GitHub or the model.
- Lint: `uv run ruff check`.
- Format: `uv run ruff format`. CI-style check: `uv run ruff format --check`.

## Rules

- The model gets read-only tools only, and only through the MCP server
  (`packages/mcp/src/triage_mcp/server.py`). Do not give it a built-in tool, a shell, a write, a
  free-form query or a path outside the trees and the doc store without a request from the user.
  Any new tool output is hostile input.
- Nothing checks out, builds or runs the code of a PR.
- The MCP server sends GraphQL only through `triage_mcp.github.ReadClient`. Each new safety moat
  gets a row in DESIGN.md, "Safety moats", and a test.
- The one GitHub write is `triage_overseer.github.add_labels`, with `--apply`. Do not add another
  write without a request from the user. Tests and checks must not write to GitHub.
