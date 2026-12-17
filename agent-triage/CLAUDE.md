# wgpu-triage-agent-harness

`DESIGN.md` is the contract between the code (`src/triage_harness/`), the prompt
(`src/triage_harness/prompt.md`), the guidance (`guidance/`) and the config (`harness.toml`).
Keep them in step with it.

## Checks

- Tests: `uv run pytest`. They use fakes and do not touch the network, GitHub or the model.
- Lint: `uv run ruff check`.
- Format: `uv run ruff format`. CI-style check: `uv run ruff format --check`.

## Rules

- The model gets read-only tools only, and only through `tools.py`. Do not give it a built-in tool,
  a shell, a write, a free-form query or a path outside the trees and the doc store without a
  request from the user. Any new tool output is hostile input.
- Nothing checks out, builds or runs the code of a PR.
- The MCP server (`tools.py`) sends GraphQL only through `github.ReadClient`. Each new
  safety moat gets a row in DESIGN.md, "Safety moats", and a test.
- The one GitHub write is `github.add_labels`, with `--apply`. Do not add another write without a
  request from the user. Tests and checks must not write to GitHub.
