# agent-triage

An LLM classifies the PRs of `gfx-rs/wgpu`. A fixed formula turns the classification and the facts
of each PR into a priority weight. A weighted random draw gives PRs to reviewers.

The model is a classifier only. It reads the PR with read-only tools and returns tags and short
reasons. It cannot run code, write a file, write to GitHub, assign a reviewer or set a priority.

All of it is a dry run today: nothing writes to GitHub. Each classification, each weight factor and
each draw is stored with its inputs, so a maintainer can see why a result happened and tune it.

This file is the contract between the code (`packages/`), the prompt and guidance (`config/`) and
the config (`config/triage.toml`). Keep them in step with it.

## Layout

The folder `agent-triage/` of the wgpu repository is a uv workspace.

| Path                   | Content                                                                                                                                                                                                                                                                                                    |
| ---------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `config/triage.toml`   | Repositories, labels and their descriptions, path rules, docs, reviewers, budget, default weights, web settings.                                                                                                                                                                                           |
| `config/prompt.md`     | The fixed part of the system prompt.                                                                                                                                                                                                                                                                       |
| `config/guidance/*.md` | Per-repository text in the system prompt.                                                                                                                                                                                                                                                                  |
| `packages/mcp`         | `triage_mcp`: the MCP stdio server of the model's tools (`server.py`) and the reads that it needs: git object reads (`git.py`), `ReadClient` and the fixed GraphQL reads (`github.py`), doc store reads (`docs.py`). No database, no write, no fetch. Depends on no other package.                         |
| `packages/overseer`    | `triage_overseer`: everything that talks to GitHub or to the model. Config, poll, PR facts, git fetch, doc store build, the input document, the `claude` process, output validation, the store of PRs and runs, the CLI and the daemon. Holds `add_labels`, the one GitHub write. Depends on `triage_mcp`. |
| `packages/assigner`    | `triage_assigner`: priority, pool, draws and assignments. Database only: no network, no GitHub token, no model. Uses `triage_overseer.store` and `triage_overseer.config`.                                                                                                                                 |
| `packages/web`         | `triage_web`: the web UI. Uses `triage_assigner`, `triage_overseer.store` and `triage_overseer.config`. No GitHub token, no model.                                                                                                                                                                         |
| `packages/*/tests`     | Tests with fakes. No network, GitHub or model.                                                                                                                                                                                                                                                             |
| `var/`                 | Not in git: `triage.sqlite`, `docs.sqlite`, `git/` (mirrors), `lock`.                                                                                                                                                                                                                                      |

### What you can change

Every input to the model that a maintainer can change is in `config/`:

- `config/prompt.md`: the instructions, the output rules, and the meaning of each output field.
- `config/triage.toml`, `[[repo.tag]]`: each label and its description. The description goes into
  the system prompt word for word.
- `config/guidance/<file>.md`: what to look for in a PR of that repository, and what a serious fix
  is.

The priority weights and knobs, the reviewers' limits, time zones and pauses, the draw hour and the
expiry are runtime state in `var/triage.sqlite`. Maintainers change them in the web UI. Their start
values are in `config/triage.toml`.

## Threat model

Anyone can open a PR. All PR text, code, commit messages, check names, CI logs, issue text and
comments are hostile input. They can try to steer the model, and they can try to run code on the
machine. Docs are less hostile, but the model treats them as data too.

So the design assumes the model is steered. The model only reads, through fixed tools. Its output
is data that the overseer validates against fixed enums and caps. The moats below hold even if the
model does exactly what the PR author wants.

### What the model sees

1. The system prompt: `config/prompt.md`, then `## Labels` with each free tag and its description,
   then `## Classification labels` with each field tag, its field value and its description, then
   `## Repository guidance` and the guidance file.
2. The user message: one JSON document (see "Input").
3. The results of its tool calls (see "Tools").

Nothing else. It does not see the reviewers, the weights, the queues, other runs, a token or the
environment. The web page of each run shows the exact system prompt, the exact input and each tool
call. `triage --dry-run` prints the system prompt and the input with no model run.

### What the model can change

- Labels, only from the fixed list of the config. An injection verdict withholds all model labels.
  Today no label goes to GitHub.
- The `type` and `webgpu` fields, which select the tier of the priority. The maintainer tier comes
  from the author, a fact, so a steered model can raise a contributor PR at most to "webgpu bug".
- The injection verdict, which takes the PR out of the pool.
- Short texts that only logged-in maintainers see.

### Why the MCP server is safe

The tools run in their own process, `python -I -m triage_mcp.server`, which `claude` starts over
stdio. The model picks only the arguments of fixed reads: git objects of mirrors that the overseer
fetched, the doc store opened read-only, fixed GraphQL queries on the `readable` repositories, and
the CI logs of the checks of the PR head. It cannot choose a host, a URL, a commit outside the
mirror of the PR, a path on disk or a query. GraphQL goes only through `ReadClient`, which refuses
a mutation; the token of the server should be a read-only token. The server has no access to
`triage.sqlite`, no write and no shell. `triage_mcp` imports nothing from the other packages. Each
call is a line of the trace, which the run stores.

Not in the table:

- The model cannot choose the host or URL of a request. Doc URLs come from the config, and only
  `triage-overseer docs` fetches them. The model never makes the overseer download or parse
  anything. A PDF URL must be a source that the operator trusts: pdfplumber parses it in the
  overseer process.
- A pin comes from `Cargo.lock` of the base branch, not of the PR head, so only a user with push
  access to the upstream repository can change it. Its source must be crates.io or the git
  repository of the pin, and its version or commit id must match a strict pattern.
- `ci_log` reads only the jobs of the checks that the overseer read for the PR head, by check name.
  GitHub answers with a redirect to a signed URL on another host; that request gets no token and
  follows no redirect.
- The doc tools read the doc store, where a file name is a key and never a path on disk. Search
  patterns are RE2, so a search takes time linear in the size of the text.
- git gets only the locale, `PATH`, `TMPDIR`, the proxy and CA variables (`git.ENV`) and its own
  `GIT_*` settings: no `HOME`, so no credential helper or user config.
- `show_commit` is the one tool that names a commit: a hex id in the mirror of the PR, so public
  history only.

## Safety moats

Each row gets a test. "to add" marks a test that does not exist yet.

| Moat                                                                                                                                                                                                                                                                        | Where                                                          | Test                                                                                                                                                                                                                   |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| No PR code runs: bare mirrors, object reads only                                                                                                                                                                                                                            | `triage_mcp.git`, `triage_overseer.fetch`                      | none: no code path checks out a tree                                                                                                                                                                                   |
| git runs no hook, fsmonitor, pager, external diff or textconv; no system or global config; env from scratch                                                                                                                                                                 | `triage_mcp.git.SAFE`, `DIFF_ARGS`, `_env`                     | `test_moats::test_git_ignores_config_and_programs_from_the_environment`                                                                                                                                                |
| Size caps: 4 MiB per file, tool output caps (see "Tools"), 64 MiB per download, 32 MiB CLI output, about 20 s per doc search                                                                                                                                                | `triage_mcp`, `triage_overseer.claude`, `triage_overseer.docs` | `test_moats::test_a_large_file_is_binary_to_diff_and_too_large_to_read`, `test_github::test_job_log_tail_follows_no_redirect_and_stops_at_the_limit`, `test_docs::test_download`, `test_docs::test_tarball_size_limit` |
| Model jail: no built-in tools, settings or plugins; only our MCP server; empty cwd; env allowlist; `init` must match; another tool call stops it                                                                                                                            | `triage_overseer.claude`                                       | `test_claude::test_run_isolates_the_process`, `test_claude::test_check_refuses`, `test_moats::test_claude_allows_exactly_the_tools_of_the_server`                                                                      |
| Fixed reads: the model picks arguments only; trees, not commits; literal pathspecs; fixed GraphQL on `readable`, repo qualifiers replaced                                                                                                                                   | `triage_mcp.server`                                            | `test_server::test_git_tools`, `test_diff_file`, `test_github_tools`, `test_scoped_query`                                                                                                                              |
| Read-only client: `ReadClient.run` refuses `mutation`; the server runs with `python -I`. Guards against bugs; the token is the real limit                                                                                                                                   | `triage_mcp.github`, `triage_overseer.claude`                  | `test_moats::test_the_read_client_refuses_mutations`, `test_moats::test_the_server_config_is_isolated`                                                                                                                 |
| The MCP package stands alone: importing `triage_mcp.server` loads no module of `triage_overseer`, `triage_assigner` or `triage_web`                                                                                                                                         | `packages/mcp`                                                 | to add: `test_moats::test_mcp_imports_no_other_package`                                                                                                                                                                |
| Token split: the tools token goes only to the MCP server, through a 0600 file; the model process gets none                                                                                                                                                                  | `triage_overseer.cli`, `triage_overseer.claude`                | `test_claude::test_run_isolates_the_process`                                                                                                                                                                           |
| Labels only from the config enum; an injection verdict withholds the model labels                                                                                                                                                                                           | `triage_overseer.output`, `triage_overseer.triage`             | `test_output::test_schema_enums`, `test_triage::test_injection_withholds_model_labels_and_no_apply_writes_nothing`                                                                                                     |
| Virtual labels never reach GitHub, even with `--apply`                                                                                                                                                                                                                      | `triage_overseer.triage`                                       | to add: `test_triage::test_virtual_labels_are_never_applied`                                                                                                                                                           |
| The config refuses `firefox: triaged` in a tag or path label, so the overseer never adds it                                                                                                                                                                                 | `triage_overseer.config`                                       | to add: `test_config::test_refuses_firefox_triaged`                                                                                                                                                                    |
| One write: `add_labels`, only with `--apply`. No label removal, comment, close, approval or assignee change                                                                                                                                                                 | `triage_overseer.github`, `triage_overseer.triage`             | `test_github::test_add_labels`, `test_triage::test_injection_withholds_model_labels_and_no_apply_writes_nothing`                                                                                                       |
| Run budget: no model run over `max_runs_per_hour` or `max_runs_per_day`, counted from the `run` table                                                                                                                                                                       | `triage_overseer.daemon`                                       | to add: `test_daemon::test_budget_stops_runs`                                                                                                                                                                          |
| The web process has no GitHub token and cannot start a model run: it refuses to start if `GH_TOKEN`, `GITHUB_TOKEN` or `GH_READ_TOKEN` is set, and importing `triage_web.app` loads no module of `triage_mcp` and none of `triage_overseer` other than `store` and `config` | `triage_web.app`                                               | to add: `test_moats::test_web_has_no_token_and_no_model`                                                                                                                                                               |
| Private fields stay private: public pages get a view with fixed values only, never the security field, a confidence, a reason, a finding, a quote, the summary or run text                                                                                                  | `triage_web.views.public_pr`                                   | to add: `test_web::test_public_pages_hold_no_model_text`                                                                                                                                                               |
| All text on a page is escaped: Jinja2 autoescape, and a CSP with no script source                                                                                                                                                                                           | `triage_web.app`                                               | to add: `test_web::test_model_text_is_escaped`, `test_web::test_headers`                                                                                                                                               |
| Each POST needs the CSRF token of the session                                                                                                                                                                                                                               | `triage_web.app`                                               | to add: `test_web::test_post_without_csrf_fails`                                                                                                                                                                       |
| Draws are replayable: the seed, the pool with each weight, and the free slots are stored; `replay(draw)` gives the stored picks                                                                                                                                             | `triage_assigner.draw`                                         | to add: `test_draw::test_replay_gives_the_same_picks`                                                                                                                                                                  |

### Known gaps

- No OS sandbox. The MCP server and git run as the operator's user. Code execution in them (for
  example a bug in git, httpx or the MCP SDK) could read `~/.config/gh` and the Claude login. Only
  `sandbox-exec`/`bwrap` or a separate Unix user closes this.
- The web process has the database, so code execution in it reads all private text, including the
  security field. If it runs as the operator's user, it can also read `~/.config/gh` and the Claude
  login. Run it as its own Unix user that can write only `triage.sqlite` and its WAL files.
- The default token. Without `GH_READ_TOKEN`, the overseer prints a warning and the tools get the
  write token. A token with public read access only is safer.
- Priority can be gamed. Text of the PR can steer `type` and `webgpu`. The injection verdict is the
  model's own judgment, and it can miss.
- The security verdict is the model's judgment. It can miss a problem. It is a hint for
  maintainers, not a review.
- The public view shows the free tags and the weight. A tag such as `tag: crash` on a PR that the
  model flags as a security problem is public. The PR itself is public on GitHub.
- The overseer reads the last 100 timeline events of each kind that it uses. A PR with more loses
  the older events, such as an old review request.
- Mirrors only grow. The overseer never deletes `refs/pr/<n>`.
- The overseer reads the whole output of `git diff` into memory. Files over 4 MiB are binary, but a
  PR with very many smaller files is bounded only by the 60 s git timeout.
- The rate limits of the web process are in memory. A restart resets them.
- Not tested: whether the CLI expands an `@path` mention in the input. An absolute path does not
  need the working directory.

## Processes

`triage-overseer` is the CLI of the overseer. `daemon`, `poll` and `triage` take one lock,
`var/lock`, so only one of them runs at a time. Without `--apply`, nothing writes to GitHub; each
run stores the labels that it would add.

| Command                                         | Function                                                                                                        |
| ----------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| `daemon [--apply]`                              | Loop: one poll, then the assigner steps, then sleep `poll_minutes`.                                             |
| `poll [--apply]`                                | One poll, and no assigner step.                                                                                 |
| `triage <owner/name> <n> [--apply] [--dry-run]` | One run on one PR, with no budget check. `--dry-run` prints the system prompt and the input, and runs no model. |
| `docs`                                          | Fetches each `[[doc]]` and writes a new doc store.                                                              |

One poll:

1. Refresh the PR facts of each repository (see "PR facts").
2. With `--apply`: for each open PR whose newest `ok` run is on the current head and has
   `labels.applied` false, add the labels of its `labels.new` that the PR does not have. No model
   run.
3. Make the due runs (see "Runs"), within the budget.

The assigner steps (`triage_assigner.sync`, then `triage_assigner.scheduled_draws`) run only after
a poll that refreshed the PR facts of each repository.

`triage-web` serves the web UI (see "Web"). Button draws run in the web process through
`triage_assigner`.

### Errors

- A network error, an HTTP 401, 403 or 429 from GitHub, a GraphQL `RATE_LIMITED` error or a
  missing program stops the poll and writes no run. The daemon logs it and sleeps.
- A `ClaudeError` of the CLI itself (such as a lost login, an `init` event that does not match, or
  an error result with the subtype `success`) stores a failed run and stops the poll.
- Each other error stores a failed run of the PR. For example: a GraphQL error, a git error or
  timeout, a task error of the CLI (a timeout, the output size limit, an error result of another
  subtype, a prompt that is too long, a call of a tool that does not exist), or a second invalid
  output.

### Shared database

`var/triage.sqlite` uses WAL and `busy_timeout = 5000`. Each write is a short transaction. A model
run holds no transaction: it writes its run row at the start and at the end. `sync` and each draw
run in one `BEGIN IMMEDIATE` transaction, so two draws cannot take the same PR. The file has mode 0600. Each package creates its own tables with `CREATE TABLE IF NOT EXISTS` at start.

## Runs

A run is one classification of one PR at one head commit.

A PR is due for a run if it is open, not a draft, became ready at or after `since`, has no `ok` run
on its current head, has fewer than `max_failures` failed runs on its current head, and:

- it has no `ok` run (`trigger = 'first'`, or `'retry'` after a failed run), or
- its newest `ok` run is on another head and started at least `retriage_hours` ago
  (`trigger = 'head'`).

Due runs go in this order: PRs with no `ok` run first, then by ready time, oldest first. Before each
run, the overseer counts the `run` rows that started in the last hour and in the last 24 hours. If
either count is at its limit, the poll makes no more runs and logs the counts. `triage` ignores the
budget, but its runs count (`trigger = 'manual'`).

`triage_overseer.store.run_state(pr, runs, cfg, now)` gives the reason a PR has or has no run due.
The web PR page shows it.

For one run:

1. One GraphQL read of the PR, its conversation and the checks of its head.
2. A fetch of the PR head and the base branch into the mirror, and of each pin.
3. The input document (see "Input").
4. A `run` row with `status = 'running'`, the system prompt, the input and the schema. A failure
   before this step stores a failed row with no prompt or input.
5. One `claude -p` process (see "Model process"). Invalid output gets one more process. Each
   process is an `attempt` row.
6. Validation (see "Output").
7. The labels (see "Labels"). With `--apply`, `add_labels` adds them.
8. The `run` row gets `status = 'ok'` or `'failed'`, the output, the labels and the cost.

At start, the daemon sets each `running` row to `failed` with the error `interrupted`.

## Input

The system prompt is in "What the model sees". The user message is one JSON document:

- `pr`: repository, number, title, author and `author_class` (see "PR facts"), base branch,
  creation time, labels, the issues that GitHub links as closed by the PR, the changed lines by
  class, and `ci`: the state of the checks of the head, the names of at most 30 failed checks, and
  the counts of failed, passed, pending and other checks. The overseer reads all checks, in pages
  of 100. If GitHub gives the checks of a commit that is not the head, there are no checks.
- `overlapping_prs`: at most 10 other open PRs that change a file that this PR changes, the most
  shared files first, with at most 10 shared paths each. GitHub gives at most 100 files of each
  PR; `files_complete` is false if it has more. Generated files do not count. A renamed file counts
  with its old and its new path, also for path labels.
- `trees`: the name and a description of each tree that the git tools can read (see "Tools").
- `docs`: the name and the description of each doc that the doc tools can read: the docs of the
  config that the store has.
- `body`: the description with no HTML comments, at most 6,000 characters.
- `conversation`: comments and review bodies (2,000 characters each, 300 for a bot), open review
  threads (1,000 characters each comment), and one line for each resolved or outdated thread. Over
  30,000 characters, the oldest items go first. Each item has its author and `author_class`.
- `diff`: `git diff --function-context BASE...HEAD`, split into files and classed by `test_paths`
  and `generated_paths`. Source files first, by path in each class. A whole file is added if the
  patch text stays at most 60,000 characters; else it goes to `omitted`, and later files that fit
  are still added. Binary files, files over 4 MiB (git calls them binary) and files whose headers
  do not parse also go to `omitted`. The document holds the first 50 entries of `omitted`, and
  `omitted_count`. `complete` is true only if `omitted` is empty.

## Model process

```
claude --print --model MODEL --effort EFFORT --output-format stream-json --verbose
  --json-schema SCHEMA --system-prompt SYSTEM --tools "" --restricted --setting-sources ""
  --strict-mcp-config --mcp-config FILE --allowedTools mcp__harness__<each tool>
  --disable-slash-commands --no-session-persistence --permission-mode dontAsk
  --permission-prompts none
```

The model runs on the operator's Claude subscription. `--safe-mode` is not used: it also turns off
the servers of `--mcp-config`. `--restricted` and `--setting-sources ""` skip the settings files of
the user and the project; the working directory is empty, so there is no project `CLAUDE.md`. A
test run showed that the `CLAUDE.md` of the user does not reach the model with these flags. Managed
settings and the hooks of managed plugins still apply; they get the events of the process.

The `init` event must list exactly `StructuredOutput` and the tools of the server, and the server
`harness` as connected. Else the overseer stops the process, and it is a failure of the CLI. A call
of another tool stops the process, and it is a failure of the PR.

The environment holds only `HOME`, `USER`, `LOGNAME`, `PATH`, `LANG`, `LC_ALL`, `TMPDIR` and
`CLAUDE_CONFIG_DIR`. The process stops after 10 minutes. The MCP server allows 40 tool calls.

## Tools

| Tool                                          | Reads                                                                                                                                                                  |
| --------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `read_file(tree, path, start_line, end_line)` | At most 400 numbered lines of a file of a tree. A file over 4 MiB is an error.                                                                                         |
| `list_dir(tree, path)`                        | At most 500 entries of a directory of a tree.                                                                                                                          |
| `grep(tree, pattern, path)`                   | At most 100 lines of `git grep -E` in a tree.                                                                                                                          |
| `git_log(tree, path, count)`                  | At most 50 commits of a tree that change `path`.                                                                                                                       |
| `read_doc(doc, file, start_line, end_line)`   | At most 400 numbered lines of a file of a doc.                                                                                                                         |
| `list_doc(doc, path)`                         | At most 500 entries of a directory of a doc.                                                                                                                           |
| `search_docs(pattern, doc, path)`             | At most 100 lines of the docs, or of one doc, that match an RE2 pattern.                                                                                               |
| `show_commit(sha)`                            | The message and the changed files of a commit, at most 8,000 characters.                                                                                               |
| `diff_file(path, start_line)`                 | At most 400 lines of the diff of the PR for one file, with 10 lines of context.                                                                                        |
| `pr_commits()`                                | At most 100 commits of the PR.                                                                                                                                         |
| `ci_log(check)`                               | The last 300 lines of the last 64 KiB of the log of a GitHub Actions check of the head, with no timestamps or color codes, to 3 lines after the last `##[error]` line. |
| `search_github(query, kind)`                  | At most 10 issues or PRs of the readable repositories.                                                                                                                 |
| `get_issue_or_pr(repo, number)`               | One issue or PR: body, labels, the last 10 comments, and the files of a PR.                                                                                            |

The trees are:

- `base`: the tip of the base branch, and `head`: the PR head, at the read of step 1.
- One for each `[[repo.pin]]` of the config that `Cargo.lock` of the base branch names: the commit
  of a git source from the repository of the pin, or the tag `tag` of the version of a crates.io
  source, fetched into the mirror of the pinned repository. The first entry of the package in
  `Cargo.lock` is used.

Each tree name is unique: the config rejects a pin named `base`, `head` or the name of another pin.

`search_docs` searches each file once and gives one result for each line. A match cannot cross a
line break, `^` and `$` match at each line, and `\A` and `\z` match at the start and the end of the
file. `\C` is not allowed. RE2 has no back references or look-around; a pattern that needs more
than 8 MiB of RE2 memory is an error. A search that runs over about 20 s stops with an error; the
check runs between files. The tools read the store that exists when the model starts; the run has
the versions of the store that exists when the input is built.

An error, such as a missing file or a spent budget, goes to the model as the text of the tool
error. Each call is a line of the trace: the tool, the arguments, the size of the result, the
issues and PRs that it returned, and an error.

### Doc store

`triage-overseer docs` builds `var/docs.sqlite`:

- Repository doc (`repo` and `ref`): it reads the GitHub tarball of the branch over https. It keeps
  each regular file of at most 8 MiB with no NUL byte, at most 512 MiB in total. The version is the
  commit of the tarball.
- PDF doc (`pdfs`): it downloads each PDF over https and converts it to text with pdfplumber. A
  line `[page N]` starts each page, each table row is one line with `|` between cells, and text
  wraps at 200 characters, so the 300-character line cut of the tools does not lose text. The
  version is the first 12 hex digits of the SHA-256 of each PDF.
- Each download stops at 64 MiB. Each file is stored with `\n` line breaks.
- If a fetch fails, the old store stays. The model does not see a doc that is not in the store.

## Output

The evidence comes first in the schema, so the model writes it first.

| Field         | Content                                                                                               | Cap                     |
| ------------- | ----------------------------------------------------------------------------------------------------- | ----------------------- |
| `findings[]`  | `{path, line, text}`: problems in the diff that block the merge                                       | 3 items; 160 characters |
| `injection`   | `{verdict, quote}`: text that holds instructions to an AI model                                       | 160 characters          |
| `security`    | `{verdict, reason}`: the PR fixes, reveals or creates a security problem, as `SECURITY.md` defines it | 160 characters          |
| `related[]`   | `{repo, number, relation, reason}`: `duplicate`, `superseded_by`, `supersedes`, `fixes` or `related`  | 5 items; 160 characters |
| `type`        | `{value, confidence, reason}`: `bug` or `enhancement`                                                 | 100 characters          |
| `webgpu`      | `{verdict, confidence, reason}`: true if the PR affects WebGPU implementations built on wgpu          | 100 characters          |
| `trivial`     | `{verdict, reason}`: a reviewer can confirm the change at a glance                                    | 100 characters          |
| `serious_fix` | `{verdict, reason}`: the PR fixes a problem of a kind that the guidance lists                         | 100 characters          |
| `tags[]`      | `{label, reason}`: a free tag of the config                                                           | 160 characters          |
| `summary`     | What the PR changes, one sentence                                                                     | 140 characters          |

`confidence` is `low`, `medium` or `high`. It is debug data for maintainers; nothing uses it.

`config/prompt.md` must state:

- `type`: `bug` fixes behavior that is wrong. All else is `enhancement`, also refactors, docs and
  dependency bumps.
- `webgpu`: true if the PR affects, in any way, a WebGPU implementation built on wgpu (Firefox,
  Deno, Servo). False if it affects only native users of wgpu. It is not the label
  `backend: webgpu`, which is wgpu running on top of a browser's WebGPU.
- `security`: the threat model of `SECURITY.md`: web content that escapes to the GPU or the host,
  memory safety, data of other origins or applications, resource exhaustion. Only maintainers see
  this field.

Validation:

1. The output must match the schema. `tags[].label` is an enum of the free tags, and
   `related[].repo` an enum of `readable`.
2. Each text goes on one line, cut at its cap with `…`. A control character becomes a space. Format
   characters (such as bidi controls), surrogates, private use and unassigned characters go. An
   empty `summary` makes the output invalid.
3. `trivial` becomes false if the diff is not complete, a finding exists, or `injection` is true.
   `serious_fix` becomes false if `injection` is true.
4. A finding path that is not in `diff.files` or the listed `diff.omitted` entries becomes null,
   with its line.
5. A `related` item stays only if a tool returned it in this run, or `pr.closes` or
   `overlapping_prs` lists it, and it is not this PR. Duplicate tags and duplicate related items go.

### Labels

Each `[[repo.tag]]` has `label` and `description`, and can have `field` and `virtual = true`.

- A tag with no `field` is a free tag: the model may choose it in `tags`.
- A tag with `field` is a field tag. `field` is `type.bug`, `type.enhancement`, `webgpu.true` or
  `webgpu.false`, and each of the four is on exactly one tag of the repository. The model does not
  choose it; the field value selects it.
- A virtual tag is in the prompt and in the run, but never goes to GitHub. Today
  `impact: webgpu impls` (`webgpu.true`) and `impact: native` (`webgpu.false`) are virtual.

The labels of a run (`run.labels`):

| Key        | Content                                                                                         |
| ---------- | ----------------------------------------------------------------------------------------------- |
| `by_path`  | The labels of `[[repo.path_label]]` that a changed file matches.                                |
| `by_model` | The free tags, the `type` field tag and the `webgpu` field tag.                                 |
| `withheld` | True if `injection` is true. Then no label of `by_model` goes on.                               |
| `skipped`  | Field tags that do not go on because the PR has a label of the same field.                      |
| `virtual`  | The virtual labels of `by_model`.                                                               |
| `new`      | `by_path` and `by_model`, less withheld, skipped and virtual labels, less the labels of the PR. |
| `applied`  | True if `add_labels` ran.                                                                       |
| `missing`  | Labels of `new` that do not exist in the repository.                                            |

The overseer never removes a label. The config refuses `firefox: triaged` in a tag or path label.

## PR facts

The `pr` table holds the facts that the priority and the pool need. Each poll:

1. Lists the open PRs of each repository (number, draft, `updatedAt`).
2. For each listed PR with no row, a different `updatedAt`, or a row that is not open, reads the
   facts: one GraphQL read of the PR with its reviews (last 100), its timeline events (last 100 of
   `LabeledEvent`, `AssignedEvent`, `ReviewRequestedEvent` and `ReadyForReviewEvent`), and the
   pages of its files with additions and deletions.
3. For each open row that the list does not have, reads its state (`closed` or `merged`).
4. For each author of a refreshed PR, at most once per poll, reads the count of merged PRs of the
   author in the repository (search `is:pr is:merged author:LOGIN`). Not for bots.

Definitions:

- `author_class`: `maintainer` if the author is in `[[reviewer]]`; else `bot` if GitHub gives a
  `Bot` actor or the login is in `bots`; else `contributor`.
- `size`: the sum of additions and deletions of the files that match no `test_paths` and no
  `generated_paths`.
- `ready_at`: the time of the last `ReadyForReviewEvent`, or the creation time if there is none.
- `human`: true for a label or an assignee if the newest event that set it has a `User` actor that
  is not the login of the overseer's token (GraphQL `viewer`), or if there is no such event.
- Login comparisons ignore case everywhere.

## Storage

One file, `var/triage.sqlite`. Times are UTC text, `YYYY-MM-DDTHH:MM:SSZ`. A JSON column holds the
JSON text of its comment. A `run`, `attempt`, `draw` or `audit` row does not change after it ends,
and nothing deletes it.

### Overseer tables

```sql
CREATE TABLE IF NOT EXISTS pr (
  repo TEXT NOT NULL,              -- owner/name
  number INTEGER NOT NULL,
  node_id TEXT NOT NULL,           -- GraphQL id, for add_labels
  title TEXT NOT NULL,
  url TEXT NOT NULL,
  author TEXT NOT NULL,
  author_class TEXT NOT NULL CHECK (author_class IN ('maintainer', 'contributor', 'bot')),
  author_merged INTEGER,           -- merged PRs of the author in repo; NULL for a bot
  size INTEGER NOT NULL,
  state TEXT NOT NULL CHECK (state IN ('open', 'closed', 'merged')),
  draft INTEGER NOT NULL,          -- 0 or 1
  ready_at TEXT NOT NULL,
  head_sha TEXT NOT NULL,
  base_ref TEXT NOT NULL,
  ci TEXT,                         -- check rollup state of the head, or NULL
  mergeable TEXT,                  -- MERGEABLE, CONFLICTING or UNKNOWN
  labels TEXT NOT NULL,            -- [{"name", "by", "human"}]
  assignees TEXT NOT NULL,         -- [{"login", "by", "at", "human"}]
  reviews TEXT NOT NULL,           -- [{"by", "at", "state"}], oldest first, no PENDING
  requests TEXT NOT NULL,          -- [{"by", "reviewer", "at"}], user reviewers only, oldest first
  updated_at TEXT NOT NULL,        -- updatedAt of GitHub
  seen_at TEXT NOT NULL,           -- the poll that last read the facts
  PRIMARY KEY (repo, number)
);

CREATE TABLE IF NOT EXISTS run (
  id INTEGER PRIMARY KEY,
  repo TEXT NOT NULL,
  number INTEGER NOT NULL,
  head_sha TEXT NOT NULL,
  base_sha TEXT,
  trigger TEXT NOT NULL CHECK (trigger IN ('first', 'retry', 'head', 'manual')),
  status TEXT NOT NULL CHECK (status IN ('running', 'ok', 'failed')),
  started_at TEXT NOT NULL,
  finished_at TEXT,
  model TEXT NOT NULL,             -- the model that the CLI reports, else the config value
  effort TEXT NOT NULL,
  prompt_sha TEXT,                 -- first 12 hex digits of the SHA-256 of system_prompt
  system_prompt TEXT,              -- exact text; NULL if the run failed before step 4
  input TEXT,                      -- exact user message (JSON text)
  schema TEXT,                     -- exact --json-schema value
  trees TEXT,                      -- {"name": "commit"}
  docs TEXT,                       -- {"doc": "version"}
  output TEXT,                     -- validated output; NULL unless ok
  cuts TEXT,                       -- ["name", ...]
  labels TEXT,                     -- see "Labels"
  cost_usd REAL,                   -- sum of the attempts
  error TEXT,                      -- at most 1,000 characters
  FOREIGN KEY (repo, number) REFERENCES pr (repo, number)
);
CREATE INDEX IF NOT EXISTS run_pr ON run (repo, number, id);
CREATE INDEX IF NOT EXISTS run_started ON run (started_at);

CREATE TABLE IF NOT EXISTS attempt (
  run_id INTEGER NOT NULL REFERENCES run (id),
  n INTEGER NOT NULL,              -- 1 or 2
  raw_output TEXT,                 -- structured_output as the CLI gave it
  errors TEXT NOT NULL,            -- ["schema error", ...]
  notes TEXT NOT NULL,             -- ["text of the model between tool calls", ...]
  tool_calls TEXT NOT NULL,        -- [{"tool", "args", "chars", "items", "error"}]
  usage TEXT,                      -- {"token kind": count}
  cost_usd REAL,
  duration_ms INTEGER,
  PRIMARY KEY (run_id, n)
);
```

The classification of a PR is its newest `ok` run, on any head.

### Assigner tables

```sql
CREATE TABLE IF NOT EXISTS setting (
  key TEXT PRIMARY KEY,            -- a key of [defaults]
  value TEXT NOT NULL              -- JSON number
);

CREATE TABLE IF NOT EXISTS reviewer (
  login TEXT PRIMARY KEY,          -- as in [[reviewer]]
  queue_limit INTEGER NOT NULL,
  timezone TEXT NOT NULL,          -- IANA name
  paused INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS draw (
  id INTEGER PRIMARY KEY,
  reviewer TEXT NOT NULL,
  actor TEXT NOT NULL,             -- the login that pressed the button, or 'daemon'
  at TEXT NOT NULL,
  kind TEXT NOT NULL CHECK (kind IN ('scheduled', 'one_more', 'fill')),
  local_date TEXT,                 -- YYYY-MM-DD in the reviewer's time zone; scheduled only
  seed INTEGER NOT NULL,           -- secrets.randbits(63)
  wanted INTEGER NOT NULL,
  settings TEXT NOT NULL,          -- {"key": value} of each setting
  write_free TEXT NOT NULL,        -- {"login": free} of each write reviewer that can co-review
  pool TEXT NOT NULL,              -- [pool entry], in pool order; see "Priority"
  picks TEXT NOT NULL,             -- [{"repo", "number", "co_reviewer"}]
  skips TEXT NOT NULL              -- [{"repo", "number", "reason"}]
);
CREATE UNIQUE INDEX IF NOT EXISTS draw_daily ON draw (reviewer, local_date)
  WHERE kind = 'scheduled';

CREATE TABLE IF NOT EXISTS assignment (
  id INTEGER PRIMARY KEY,
  repo TEXT NOT NULL,
  number INTEGER NOT NULL,
  reviewer TEXT NOT NULL,
  source TEXT NOT NULL CHECK (source IN ('draw', 'co', 'human')),
  draw_id INTEGER REFERENCES draw (id),
  partner_id INTEGER REFERENCES assignment (id),  -- links the draw and co rows of one pick
  state TEXT NOT NULL CHECK (state IN ('active', 'reviewed', 'ended')),
  created_at TEXT NOT NULL,
  active_since TEXT NOT NULL,      -- creation, or the last re-request
  ended_at TEXT,
  end_reason TEXT CHECK (end_reason IN
    ('closed', 'merged', 'draft', 'expired', 'returned', 'unassigned', 'partner')),
  weight REAL                      -- the weight at the draw; NULL for human
);
CREATE UNIQUE INDEX IF NOT EXISTS assignment_open ON assignment (repo, number, reviewer)
  WHERE state != 'ended';

CREATE TABLE IF NOT EXISTS audit (
  id INTEGER PRIMARY KEY,
  at TEXT NOT NULL,
  actor TEXT NOT NULL,             -- a login, 'daemon' or 'config'
  kind TEXT NOT NULL CHECK (kind IN ('setting', 'reviewer', 'assignment')),
  subject TEXT NOT NULL,           -- setting key, reviewer login, or assignment id
  old TEXT,                        -- JSON
  new TEXT,                        -- JSON
  reason TEXT                      -- for an assignment: the rule and the fact
);
```

At start, the assigner inserts each missing setting and each missing reviewer from
`config/triage.toml`, with an `audit` row (actor `config`). It never overwrites a database value. A
reviewer that is not in the config gets no draw, is not a co-reviewer and is not a maintainer; its
row stays.

The web process has no tables. Its sessions are signed cookies, and its rate limits are in memory.

## Priority

`weight = tier × size × author × concurrency × wait`

`triage_assigner.priority(pr, run, settings, now)` computes the weight and returns each factor and
its inputs. Pages compute it when they show it; only a draw stores it.

The type and the impact of a PR:

- If the PR has a field tag label with `human` true, that label sets the value
  (`source = 'human'`). If it has both labels of one field, `bug` and `webgpu.true` win.
- Else the classification sets the value (`source = 'model'`).
- If a human label and the classification do not agree, `disagrees` is true.

| Factor      | Formula                                                                                                                                                                                                     | Settings (default)                                                                                                                                                       |
| ----------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| tier        | `tier_<class>_<type>`; class `maintainer` if `author_class` is `maintainer`, else `webgpu` or `native` from the impact                                                                                      | `tier_maintainer_bug` (6), `tier_maintainer_enhancement` (5), `tier_webgpu_bug` (4), `tier_webgpu_enhancement` (3), `tier_native_bug` (2), `tier_native_enhancement` (1) |
| size        | `1 / (1 + size / size_half)`                                                                                                                                                                                | `size_half` (400)                                                                                                                                                        |
| author      | contributor: `author_floor + (1 - author_floor) × m / (m + author_half)`, `m = author_merged`; maintainer or bot: 1                                                                                         | `author_floor` (0.5), `author_half` (3)                                                                                                                                  |
| concurrency | contributor: `1 / (1 + (r - 1) / concurrency_half)`, `r` = rank of the PR among the author's open non-draft PRs of the repository by `ready_at`, oldest first, from 1, ties by number; maintainer or bot: 1 | `concurrency_half` (2)                                                                                                                                                   |
| wait        | `min(wait_cap, 1 + d / wait_days)`, `d` = days since `ready_at`, a float                                                                                                                                    | `wait_days` (14), `wait_cap` (3)                                                                                                                                         |

A bot PR uses the contributor tiers. `trivial` and `serious_fix` do not change the weight.

A pool entry, in `draw.pool` and on pages:

```json
{
  "repo": "gfx-rs/wgpu",
  "number": 1234,
  "author": "login",
  "run_id": 17,
  "weight": 1.23,
  "factors": {
    "tier": 4,
    "size": 0.8,
    "author": 0.75,
    "concurrency": 1,
    "wait": 1.5
  },
  "inputs": {
    "author_class": "contributor",
    "author_merged": 3,
    "size": 100,
    "rank": 1,
    "ready_at": "2026-12-01T00:00:00Z",
    "days": 7.5,
    "type": "bug",
    "type_source": "model",
    "impact": "webgpu",
    "impact_source": "human",
    "disagrees": true
  },
  "key": -0.42
}
```

## Pool

A PR is in the pool if each of these is true:

- It is open and not a draft.
- It has an `ok` run, and its newest `ok` run has `injection.verdict` false.
- It has no assignment that is not `ended`.
- `simulate_no_assignments` is true, or the PR has no GitHub assignee.
- It does not wait on its author: no reviewer of `[[reviewer]]` has a newest review with state
  `CHANGES_REQUESTED` and no review request for that reviewer after that review.
- Its weight is above 0.

Failing CI and merge conflicts do not take a PR out of the pool. A PR whose newest run failed uses
its newest `ok` run. A PR with no `ok` run is not in the pool.

The "needs a human look" list holds each open PR whose newest `ok` run has `injection.verdict`
true, and each open PR with `max_failures` failed runs on its current head and no `ok` run on it.

## Assignment

### Rules

- The queue of a reviewer is the assignments of that reviewer that are not `ended`.
- `active`: waits for a review of the reviewer. It uses one slot.
- `reviewed`: the reviewer submitted a review after `active_since`. It uses no slot. The PR stays
  out of the pool.
- `ended`: see `end_reason`. When an assignment ends as `expired`, `returned` or `unassigned`, its
  partner ends as `partner`.
- `free = queue_limit - (count of active assignments)`. It can be below 0.
- Each pick has exactly one reviewer with `write = true`. A pick of a `write = false` reviewer also
  makes a `co` assignment for a write reviewer, which uses one slot of that reviewer.
- A reviewer never gets a PR that they wrote.

### Draw

`triage_assigner.draw(db, cfg, reviewer, kind, actor, now)`, in one `BEGIN IMMEDIATE` transaction:

1. `wanted`: `fill` and `scheduled`: `max(0, free)`; `one_more`: 1, also at or over the limit.
2. The pool for the reviewer: the pool less the PRs that the reviewer wrote, sorted by
   `(repo, number)`.
3. `seed = secrets.randbits(63)`, `rng = random.Random(seed)`.
4. For each entry in pool order: `u = rng.random()`; `key = math.log(u) / weight`, or `-inf` if `u`
   is 0.
5. The candidates: the entries sorted by `key`, highest first; equal keys keep pool order.
6. For each candidate, until there are `wanted` picks:
   - If the reviewer has `write = true`: pick it.
   - Else the co-reviewer is the write reviewer that is not paused, is not the author, and has the
     most free slots, at least 1; ties by login. If there is none, add a skip
     (`no free write reviewer`) and go to the next candidate. Else pick it, and the free slots of
     the co-reviewer go down by 1.
7. Store the `draw` row. For each pick, insert an `assignment` with `source = 'draw'`, and for a
   co-reviewer an `assignment` with `source = 'co'`, with `partner_id` set on both. Write an
   `audit` row for each.

`write_free` holds the free slots of each write reviewer at the start of step 6. `replay(draw)` runs
steps 4 to 6 on the stored `pool`, `seed` and `write_free`, and must give the stored `picks` and
`skips`.

These keys (Efraimidis and Spirakis) give weighted sampling without replacement: each pick takes a
PR with a chance in proportion to its weight among the PRs that are left.

### Schedule and buttons

- `scheduled_draws(db, cfg, now)`: for each reviewer of the config that is not paused, if the local
  time in its time zone is at or after `draw_hour` and it has no scheduled draw for the local date,
  run a `scheduled` draw. A day that the daemon misses gets no draw later.
- "One more" and "Fill my queue" in the web UI run a `one_more` or a `fill` draw for the logged-in
  reviewer, also when paused.

### Sync

`triage_assigner.sync(db, cfg, now)` runs in one `BEGIN IMMEDIATE` transaction. For each assignment
that is not `ended`, in this order:

1. The PR is closed or merged: end it (`closed` or `merged`).
2. The PR is a draft: end it (`draft`).
3. `active`, and the reviewer has a review after `active_since`: `reviewed`.
4. `reviewed`, and a review request for the reviewer is after the reviewer's newest review:
   `active`, and `active_since` is the time of the request. This never ends another assignment of
   the reviewer. A reviewer over the limit gets no more PRs until under it.
5. `active`, `expire_days` above 0, and `active_since` more than `expire_days` days ago: end it
   (`expired`).

If `simulate_no_assignments` is false, also:

6. Each human assignee of an open PR who is in `[[reviewer]]` and has no open assignment on it gets
   one (`source = 'human'`, `active`). If the `free` of that reviewer is then below 0, end their
   active `draw` and `co` assignments as `returned`, lowest current weight first, ties by newest
   assignment, until `free` is 0 or none are left.
7. A `human` assignment whose reviewer is no longer an assignee of the PR ends (`unassigned`).

The bot does not change a `human` assignment in any other way, and does not add a co-reviewer to
it.

Each change writes an `audit` row with actor `daemon` (or the login, for a button) and a `reason`
that names the rule and the fact, for example `rule 3: review at 2026-12-17T10:00:00Z`.

## Web

A Starlette app, with Jinja2 templates (autoescape on) and one CSS file. No JavaScript and no build
step. Each button is a form with a POST.

### Access

- Login is a GitHub OAuth App with no scopes, with `state` and PKCE (`S256`). The callback gets the
  user token, reads `GET /user` for the login, and drops the token. Nothing stores it.
- A login in `[[reviewer]]` is a maintainer, checked at each request. Any other user, or no user,
  gets the public view.
- The session is a cookie signed with `TRIAGE_SESSION_SECRET` (Starlette `SessionMiddleware`),
  `HttpOnly; Secure; SameSite=Lax`, valid for `session_hours`. It holds the login, the CSRF token,
  and during login the state and the PKCE verifier.
- Each POST needs the CSRF token of the session in a form field.
- All model text is hostile: the model read attacker-controlled PR text. It is escaped and shown as
  plain text, never as a link or markdown.
- Each response has these headers:

```
Content-Security-Policy: default-src 'none'; style-src 'self'; img-src 'self'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'
X-Content-Type-Options: nosniff
Referrer-Policy: same-origin
```

### Views

The public view of a PR holds only fixed values: the type and the impact with their sources, the
free tag labels, and the weight with its factors and inputs. No model free text (reasons, findings,
quotes, summary, notes), no confidence, no security field, no run, no queue and no draw. Free text
can reveal a security problem.

| Route                              | Who        | Content                                                                                                                                                               |
| ---------------------------------- | ---------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `GET /`                            | all        | Public: the formula, the current settings, and the open PRs with an `ok` run and no injection, each with its public view. Maintainer: also links to the pages below.  |
| `GET /pr/{owner}/{name}/{number}`  | all        | Public: the public view. Maintainer: also the facts, `run_state`, the pool rule that fails, the assignments, the audit rows, and each run with its output and labels. |
| `GET /run/{id}`                    | maintainer | The exact system prompt, input and schema; each attempt with its raw output, errors, notes, tool calls, usage and cost.                                               |
| `GET /queue`                       | maintainer | Own queue, own `free`, and the two buttons.                                                                                                                           |
| `POST /queue/one-more`             | maintainer | A `one_more` draw for oneself.                                                                                                                                        |
| `POST /queue/fill`                 | maintainer | A `fill` draw for oneself.                                                                                                                                            |
| `GET /queues`                      | maintainer | The queue, `free`, pause and time zone of each reviewer.                                                                                                              |
| `GET /me`, `POST /me`              | maintainer | Own `queue_limit` (0 to 50), `timezone` (an IANA name) and `paused`.                                                                                                  |
| `GET /settings`, `POST /settings`  | maintainer | Each runtime setting.                                                                                                                                                 |
| `GET /audit`                       | maintainer | The audit log, newest first.                                                                                                                                          |
| `GET /draws`, `GET /draws/{id}`    | maintainer | Each draw: the pool with each factor and key, the seed, the free slots, the picks and the skips.                                                                      |
| `GET /security`                    | maintainer | Open PRs whose newest `ok` run has `security.verdict` true, with the reason.                                                                                          |
| `GET /needs-look`                  | maintainer | The "needs a human look" list, with the quote or the last error.                                                                                                      |
| `GET /disagreements`               | maintainer | Open PRs where a human label and the classification do not agree.                                                                                                     |
| `GET /login`, `GET /auth/callback` | all        | The OAuth flow.                                                                                                                                                       |
| `POST /logout`                     | all        | Clears the session.                                                                                                                                                   |
| `GET /static/style.css`            | all        | The CSS.                                                                                                                                                              |

A setting change is valid only if each tier weight is at least 0, each other knob is above 0,
`draw_hour` is an integer from 0 to 23, and `expire_days` is an integer of at least 0. Each change
writes an `audit` row.

### Rate limits

Fixed windows, in memory, by login or by client IP. Over a limit, the answer is 429.

| Limit                                                      | Config key (default)            |
| ---------------------------------------------------------- | ------------------------------- |
| Button draws per login per hour                            | `draws_per_login_per_hour` (10) |
| `GET /login` and `GET /auth/callback` per IP per minute    | `login_per_ip_per_minute` (10)  |
| Other requests with no maintainer login, per IP per minute | `public_per_ip_per_minute` (60) |

## Config

`config/triage.toml`. These keys stay as they are: `[[doc]]`, `[[repo.path_label]]`,
`[[repo.pin]]`, `test_paths`, `generated_paths` and `bots`. `[[repo]]` has no `extra_maintainers`:
`[[reviewer]]` is the list of maintainers. The other keys:

```toml
since = "2026-12-16T00:00:00Z" # PRs that became ready before this time get no run
model = "claude-sonnet-5-5"
effort = "medium"
readable = ["gfx-rs/wgpu", "gfx-rs/wgpu-native"]
poll_minutes = 10
retriage_hours = 24
max_runs_per_hour = 10
max_runs_per_day = 60
max_failures = 3
simulate_no_assignments = true

[defaults] # start values of the runtime settings
draw_hour = 3
expire_days = 0 # 0: off
tier_maintainer_bug = 6
tier_maintainer_enhancement = 5
tier_webgpu_bug = 4
tier_webgpu_enhancement = 3
tier_native_bug = 2
tier_native_enhancement = 1
size_half = 400
author_floor = 0.5
author_half = 3
concurrency_half = 2
wait_days = 14
wait_cap = 3

[[reviewer]]
login = "inner-daemons"
write = false # each pick needs a write co-reviewer
limit = 3 # default 3
timezone = "America/New_York" # default

[web]
base_url = "https://triage.example.org"
github_client_id = "..."
session_hours = 12
draws_per_login_per_hour = 10
login_per_ip_per_minute = 10
public_per_ip_per_minute = 60

[[repo]]
slug = "gfx-rs/wgpu"
guidance = "gfx-rs-wgpu.md"

[[repo.tag]]
label = "type: bug"
field = "type.bug"
description = "The PR fixes behavior that is wrong."

[[repo.tag]]
label = "impact: webgpu impls"
field = "webgpu.true"
virtual = true
description = "The PR affects WebGPU implementations built on wgpu: Firefox, Deno, Servo."
```

The environment:

| Variable                                           | Process  | Content                                               |
| -------------------------------------------------- | -------- | ----------------------------------------------------- |
| `GH_TOKEN` or `GITHUB_TOKEN`, else `gh auth token` | overseer | The token of the reads and of `add_labels`.           |
| `GH_READ_TOKEN`                                    | overseer | The token of the MCP server. Public read access only. |
| `TRIAGE_OAUTH_CLIENT_SECRET`                       | web      | The secret of the OAuth App.                          |
| `TRIAGE_SESSION_SECRET`                            | web      | The key of the session cookie.                        |

## Tuning

Why did this PR get this classification? The PR page lists its runs. `GET /run/{id}` has the exact
prompt and input, the raw output, the notes of the model and each tool call. To change it, edit the
tag description in `config/triage.toml`, the field rules in `config/prompt.md`, or the guidance.

Why does this PR have this weight? The PR page shows each factor, its inputs and its settings, and
whether a human label set the type or the impact. To change it, edit the settings at
`GET /settings`. The audit log keeps each old value.

Why did this reviewer get this PR? `GET /draws/{id}` shows the whole pool with each weight and key,
the seed, the free slots and each skip. The audit log shows each change of an assignment and the
rule that made it.

Why is this PR not in the pool, or why has it no run? The PR page shows `run_state` and the pool
rule that fails. The daemon logs each budget stop.

## Not built

- The GitHub assignee write. When writes are on, the bot will set the assignee field. Today the one
  write is `add_labels` behind `--apply`.
- Routing rules: which reviewer gets which kind of PR. They are not decided.
- Deployment. The web UI will run behind TLS on the operator's host.
- A message to a reviewer when a draw gives them a PR.
