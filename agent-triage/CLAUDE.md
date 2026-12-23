# agent-triage

`DESIGN.md` is the contract between the code (`packages/*/src`), the prompt and guidance
(`config/`) and the config (`config/triage.toml`). Keep them in step with it.
`README.md` is the short tour; keep it true too.

Two words name the two kinds of values: **config** is `config/triage.toml` in the repository (a PR
changes it), and **settings** are the values in the database (the web UI changes them, and the
audit log keeps each change). Use these words in docs, UI text and comments.

The packages: `triage_core` (the config and the store), `triage_mcp` (the MCP server of the model's
tools), `triage_overseer` (GitHub, the model, the CLI and the daemon), `triage_assigner` (priority,
pool, dispatches, assignments) and `triage_web` (the web UI). The overseer uses
`../agent-docs` to fetch the specs.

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
- The MCP server sends GraphQL only through `triage_mcp.github.ReadClient`. `triage_mcp` imports
  no other package.
- The GitHub writes are `add_labels` and `describe_label` of `triage_overseer.github`, only with
  `--apply`. Do not add another write without a request from the user. Tests and checks must not write to GitHub.
- `triage_assigner` has no network: no GitHub, no model, the database only.
- The web process gets a GitHub token that can only read, and starts no model run: it can only
  request one, with a `request` row that the daemon reads. Of `triage_overseer`, `triage_web`
  imports only `facts`, `github` and `github_app`.
- Public pages get PR data only through `triage_web.views.public_pr`. The injection, security and
  serious-fix fields, and the transcript, go on maintainer pages only.
- Each new safety moat gets a row in DESIGN.md, "Safety moats", and a test.

## Web UI

The UI does not explain itself. Its readers know GitHub and the wgpu review process. Use the terms of
GitHub, and show state through structure. No intro text, legends or "how this works" sections. If
something needs a sentence to be understood, change the design.
