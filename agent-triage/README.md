# agent-triage

Tools to triage the PRs of `gfx-rs/wgpu` and `gfx-rs/wgpu-native`. An LLM (`claude -p`) reads each
PR that is ready for review and classifies it: bug or enhancement, WebGPU or native (each
wgpu-native PR is native), free tags, a security flag. A fixed formula turns that and the PR facts
into a weight, and a weighted random dispatch gives PRs to reviewers. The LLM also reviews the code,
for the public PR page. The model cannot write, assign or set a priority. Nothing writes to GitHub
without `--apply`.

`DESIGN.md` is the full contract. This file is the short tour.

## What the model sees and what it can do

The model gets three inputs, and nothing else:

1. The system prompt: `config/prompt.md`, `config/prompt-webgpu.md` (not for wgpu-native), the
   tag descriptions of `config/triage.toml`, and the guidance file of the repository.
2. One user message of sections: a JSON block of the PR facts and the names of the trees and docs
   that the tools can read, then the body, each comment, review and thread, and the patch of each
   file, as plain text. Only the header of a section can start with `===== triage:`.
3. The results of its tool calls: read-only git, doc and GitHub reads. The prompt tells it to read
   the code around the diff and to search GitHub for related PRs and issues in each run.

What it can change: the labels that it proposes (only from the config list), the path labels of the
PR that it drops (they do not go on, and none comes off GitHub), the `type` and `webgpu` fields that
pick the priority category (a wgpu-native PR has no `webgpu` field), the injection verdict that
takes a PR out of the pool, and the texts of its output, most of which are public.

To see the exact text for a PR, with no model run:

```sh
uv run triage-overseer triage gfx-rs/wgpu 1234 --dry-run
```

After a run, the run page of the web UI (`/run/{id}`) shows the exact system prompt, the input, the
raw output, and the transcript of the model: its text, each tool call and each tool result.

## What you can change

For what config and settings are, see `DESIGN.md`, "Config".

| File or place                          | Controls                                                                                   |
| -------------------------------------- | ------------------------------------------------------------------------------------------ |
| `config/prompt.md`                     | The instructions, the output rules, and the meaning of each field.                         |
| `config/prompt-webgpu.md`              | The meaning of the `webgpu` field. A repository with `impact` does not get it.             |
| `config/guidance/*.md`                 | What to look for in a PR of a repository, and what a serious fix is.                       |
| `[[repo.tag]]` in `config/triage.toml` | Each label and its description, for the prompt and for GitHub (`triage-overseer labels`).  |
| `[[repo.path_label]]`                  | Labels that a changed path adds. The model can add a tag that no path shows.               |
| `impact` in `[[repo]]`                 | `"native"`: each PR of the repository is native, and the model gets no `webgpu` field.     |
| `[[reviewer]]`                         | The maintainers, their GitHub account IDs, write access and start time zone.              |
| Top-level keys                         | The run budget, retries, model, effort and token limits.                                   |
| `[defaults]`                           | The start values of the settings.                                                          |
| Web UI, `/settings`                    | The settings: priority, queue limit, dispatch hour, expiry, usage limits, parallel runs.   |
| Web UI, `/me`                          | Your own queue limit, time zone, refill days, pause and theme.                             |
| Web UI, `/queues`                      | The same for each reviewer, but not the theme; fill or clear all queues.                   |

## Why it is safe

The design assumes that a PR author steers the model. These hold even then:

- The tools are an MCP server in its own process and package (`triage_mcp`), which imports nothing
  else. It has no write, no shell and no access to the database.
- Each tool is a fixed read. The model picks arguments only: a tree, a path, a pattern. It cannot
  pick a host, a URL, a query or a path on disk. GraphQL goes through a client that refuses a
  mutation.
- No PR code runs. Git reads objects of bare mirrors, with no hooks, no config of the machine and
  no diff programs.
- Token split: only the MCP server gets the read token (of the GitHub App, or `GH_READ_TOKEN`),
  through a 0600 file. The `claude` process gets no token, no built-in tools and no settings. With
  no app and no `GH_READ_TOKEN`, the MCP server gets the write token.
- The GitHub writes are only with `--apply`. `labels --apply`, which a maintainer runs, sets the
  descriptions of the labels of the config. The other write adds labels to PRs: only labels of the
  config,
  never a virtual label, never a label that changes a CI guard or the merge
  (`config.FORBIDDEN_LABELS`), and only the path labels while the run has an injection
  verdict.
- The web process gets a GitHub token that can only read, for its "Refresh" button, and starts no
  model run. Its "Triage now" button only writes a request, and the daemon makes the run.
- Private fields stay private: the injection, security and serious-fix fields, and the transcript, are
  on maintainer pages only.
- A run budget caps the retry and head runs per hour and per day. First runs have no budget: each PR
  gets one.
- Usage limits: no run starts while the Claude subscription's session or weekly window is at or
  over its setting (80% and 90% at the start). With no fresh `codexbar` read, the limits are off.

Each of these rules has a test. See the table in `DESIGN.md`, "Safety moats", and its known gaps.

## Run it

You need `uv`, `git`, the `claude` CLI logged in, and a GitHub token. Run the commands in this
folder. The [CodexBar](https://github.com/steipete/CodexBar) CLI `codexbar` is optional: with it,
`poll` and the daemon read the Claude subscription's use, `/status` shows it, and the usage limits
use it.

```sh
uv sync
uv run triage-overseer docs                       # fetch the specs that changed into var/docs/
uv run triage-overseer triage gfx-rs/wgpu 1234 --dry-run
uv run triage-overseer triage gfx-rs/wgpu 1234    # one run, prints the output and labels
uv run triage-overseer poll                       # refresh the PR facts, make the due runs
uv run triage-overseer poll --max-runs 3          # the same, but at most 3 runs
uv run triage-overseer poll --max-concurrent-runs 8   # at most 8 runs at one time
uv run triage-overseer labels                     # compare the label descriptions of GitHub
uv run triage-overseer daemon                     # poll, assign, sleep; repeat
uv run triage-web --port 8000                     # the web UI on 127.0.0.1 (--host to change)
```

`poll`, `daemon` and `triage` take `--apply` to add labels on GitHub. `--apply` refuses the token
of a reviewer: use a GitHub App or a bot account. Deployment of the web UI is not set up.

The daemon refreshes the specs once a day (`docs_hours`). [`../agent-docs`](../agent-docs) has the list of
the specs and fetches them.

The first poll makes a run for each open PR and takes hours. At most `max_concurrent_runs` runs (a
setting, 5 at the start; `poll --max-concurrent-runs N` replaces it) go at one time. The daemon
makes the scheduled dispatches after the last first run. It sleeps when no run is due, when the run
budget or the usage limits stop the due runs, and after an error. `/status` shows when the daemon last
checked in and when each job is next.

| Variable                                           | Process  | Content                                                                                          |
| -------------------------------------------------- | -------- | ------------------------------------------------------------------------------------------------ |
| `TRIAGE_APP_CLIENT_ID`                             | both     | The client ID of a GitHub App. Its tokens replace `GH_TOKEN` and `GH_READ_TOKEN`.               |
| `TRIAGE_APP_KEY_FILE`                              | both     | The path of the private key of the GitHub App.                                                   |
| `TRIAGE_APP_KEY`                                   | both     | The private key itself, in place of `TRIAGE_APP_KEY_FILE`.                                       |
| `GH_TOKEN` or `GITHUB_TOKEN`, else `gh auth token` | overseer | The token of the reads and of the label write.                                                   |
| `GH_READ_TOKEN`                                    | overseer | The token of the tools, with public read access only. Without it, the tools get the write token. |
| `TRIAGE_OAUTH_CLIENT_SECRET`                       | web      | A client secret of the GitHub App or OAuth App. Needed without `--dev-login`.                    |
| `TRIAGE_SESSION_SECRET`                            | web      | The key of the session cookie, 32 characters or more. Needed without `--dev-login`.              |
| `TRIAGE_BASE_URL`                                  | web      | Replaces `web.base_url` of the config.                                                           |
| `TRIAGE_OAUTH_CLIENT_ID`                           | web      | Replaces `web.github_client_id` of the config.                                                   |

### GitHub App

One GitHub App gives the overseer its tokens and the web UI its login.

1. Create the app (Developer settings, GitHub Apps) in the settings of the organization that owns the
   repositories. In your own settings, select "Any account", or it cannot go on the organization.
   Use these values:
   - Callback URL: `<base url of the web UI>/auth/callback`. Webhook: not active.
   - Repository permissions: Issues and Pull requests "Read and write"; Actions, Checks, Commit
     statuses and Contents "Read-only". No other permissions.
2. Generate a private key, and make the file readable only by the user of the overseer
   (`chmod 600`).
3. Install the app on the repositories of `[[repo]]`.
4. Set the variables of the overseer:

   ```sh
   export TRIAGE_APP_CLIENT_ID=<client id of the app>
   export TRIAGE_APP_KEY_FILE=<path of the private key>
   ```

To keep the key in 1Password and not on the disk, put references in a file, such as `var/app.env`,
and start the overseer with `op run`:

```sh
TRIAGE_APP_CLIENT_ID=<client id of the app>
TRIAGE_APP_KEY=op://<vault>/<item>/<field>
```

```sh
op run --env-file var/app.env -- uv run triage-overseer daemon
```

For the login of the web UI, generate a client secret and set the variables of "Local web UI". For
its "Refresh" button, also set the variables of the overseer.

### Local web UI

```sh
uv run triage-web --port 8000 --dev-login <your login>
```

Then open `http://127.0.0.1:8000/`. The login must be in `[[reviewer]]`. Dev login skips the
app and the secrets, and logs in each request as that login: each request that reaches the port is a
maintainer. The pages show the PRs of `var/triage.sqlite`, so run `poll` first.

`/` lists each open PR: the classified PRs by category and weight, then the others, with the time
when the PR list was last read. "Triage now" on a PR asks for a run of it in any state; the daemon
or the next `poll` makes the run.

To open it from a phone on the same network, add `--host 0.0.0.0` and open
`http://<address of the computer>:8000/`.

On a page with a long list, "/" goes to the filter box, and a click on a column header sorts the
rows.

To test the real login:

1. Create a GitHub App (see "GitHub App") or an OAuth App with the callback URL
   `http://127.0.0.1:8000/auth/callback`.
2. Set the variables, then start the web UI.

   ```sh
   export TRIAGE_BASE_URL=http://127.0.0.1:8000
   export TRIAGE_OAUTH_CLIENT_ID=<client id of the app>
   export TRIAGE_OAUTH_CLIENT_SECRET=<a client secret of the app>
   export TRIAGE_SESSION_SECRET=$(openssl rand -hex 32)
   uv run triage-web --port 8000
   ```

3. Open `http://127.0.0.1:8000/`, the host of `TRIAGE_BASE_URL`: a session cookie of `localhost`
   does not go to `127.0.0.1`.

The session cookie is `Secure` only if the base URL starts with `https://`.

## How priority and assignment work

PRs of maintainers go first. When none is left, each pick draws a category by its share, from the
categories that have a PR: WebGPU bug 2/6, native bug 2/6, WebGPU enhancement 1/6, native
enhancement 1/6. In a category, a PR has a chance in proportion to its weight:

`weight = size × author × concurrency × wait`

The shares are settings. A wgpu-native PR is native from the config.

Each reviewer has one queue for both repositories, with a limit. On the refill days
of the reviewer, and when the reviewer presses "One more" or "Fill", a dispatch picks PRs from the
pool. A reviewer with no write access gets a co-reviewer with write access on each pick. Each dispatch stores its seed and pool, so it can
be replayed. On `/queue` and on a PR page, a maintainer can return a PR to the pool, return it and
block its reviewer from it (until a maintainer clears the block on the PR page), reassign it, or
assign a PR. See `DESIGN.md`, "Priority", "Pool" and "Assignment".

## Checks

```sh
uv run pytest
uv run ruff check
uv run ruff format --check
```
