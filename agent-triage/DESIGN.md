# agent-triage

An LLM classifies the PRs of `gfx-rs/wgpu` and `gfx-rs/wgpu-native`. A fixed formula turns the
classification and the facts of each PR into a priority weight. A weighted random dispatch gives PRs
to reviewers. The reviewers, the pool and the dispatches are shared by the two repositories.

The model is a classifier only. It reads the PR with read-only tools and returns tags and short
reasons. It cannot run code, write a file, write to GitHub, assign a reviewer or set a priority.

All of it is a dry run today: nothing writes to GitHub. Each classification, each weight factor and
each dispatch is stored with its inputs, so a maintainer can see why a result happened and tune it.

This file is the contract between the code (`packages/`), the prompt and guidance (`config/`) and
the config (`config/triage.toml`). Keep them in step with it.

## Layout

The folder `agent-triage/` of the wgpu repository is a uv workspace.

| Path                      | Content                                                                                                                                                                                                                                                                                                                                                   |
| ------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `config/triage.toml`      | Repositories, labels and their descriptions, path rules, docs, reviewers, budget, start values of the settings, web config.                                                                                                                                                                                                                               |
| `config/prompt.md`        | The fixed part of the system prompt.                                                                                                                                                                                                                                                                                                                      |
| `config/prompt-webgpu.md` | The `webgpu` rule of the system prompt, for a repository with no `impact`.                                                                                                                                                                                                                                                                                |
| `config/guidance/*.md`    | Per-repository text in the system prompt.                                                                                                                                                                                                                                                                                                                 |
| `packages/mcp`            | `triage_mcp`: the MCP stdio server of the model's tools (`server.py`) and the reads that it needs: git object reads (`git.py`), `ReadClient` and the fixed GraphQL reads (`github.py`), doc store reads (`docs.py`). No `triage.sqlite`, no write, no fetch. Depends on no other package.                                                                 |
| `packages/core`           | `triage_core`: the config (`config.py`) and the store of PRs and runs (`store.py`). No network, no GitHub token, no model. Depends on no other package.                                                                                                                                                                                                   |
| `packages/overseer`       | `triage_overseer`: everything that talks to GitHub or to the model. Poll, PR facts, git fetch (`git.py`), doc store build, the user message, the `claude` process, output validation, the CLI and the daemon. Holds `add_labels`, the one GitHub write. Depends on `triage_core`, on `triage_mcp`, and on `triage_assigner`, which only the daemon uses . |
| `packages/assigner`       | `triage_assigner`: priority, pool, dispatches and assignments. Database only: no network, no GitHub token, no model. Uses `triage_core.store`, `triage_core.config.label_key` and the `Config` that the caller gives.                                                                                                                                     |
| `packages/web`            | `triage_web`: the web UI. Uses `triage_assigner`, `triage_core.store` and `triage_core.config`. No GitHub token, no model.                                                                                                                                                                                                                                |
| `packages/*/tests`        | Tests with fakes. No network, GitHub or model.                                                                                                                                                                                                                                                                                                            |
| `var/`                    | Not in git: `triage.sqlite`, `docs.sqlite`, `git/` (mirrors), `lock`.                                                                                                                                                                                                                                                                                     |

### What you can change

Every input to the model that a maintainer can change is in `config/`:

- `config/prompt.md`: the instructions, the output rules, and the meaning of each output field.
- `config/prompt-webgpu.md`: the meaning of the `webgpu` field. Only a repository with no `impact`
  gets it.
- `config/triage.toml`, `[[repo.tag]]`: each label and its description. The description goes into
  the system prompt word for word.
- `config/triage.toml`, `[[repo.path_label]]`: the labels that a changed path adds. The model sees
  them in `pr.path_labels`, and drops one in `drop` when the change does not fit it. A path label
  can also be a tag, which the model adds when no path shows it.
- `config/guidance/<file>.md`: what to look for in a PR of that repository, and what a serious fix
  is.

Two words name the two kinds of values:

- **Config**: `config/triage.toml` in the repository. A PR changes it.
- **Settings**: the values in `var/triage.sqlite`. Maintainers change them in the web UI, and the
  audit log keeps each change. They are the priority weights, `queue_limit`, the dispatch hour, the
  expiry, the usage limits, and each reviewer's queue limit, time zone and pause. `[defaults]` and `[[reviewer]]` of
  the config give their start values.

## Threat model

Anyone can open a PR. All PR text, code, commit messages, check names, CI logs, issue text and
comments are hostile input. They can try to steer the model, and they can try to run code on the
machine. Docs are less hostile, but the model treats them as data too.

So the design assumes the model is steered. The model only reads, through fixed tools. Its output
is data that the overseer validates against fixed enums and caps. The moats below hold even if the
model does exactly what the PR author wants.

### What the model sees

1. The system prompt: `config/prompt.md`, then `config/prompt-webgpu.md` for a repository with no
   `impact`, then `## Labels` with each free tag and its description, then
   `## Classification labels` with each field tag, its field value and its description, then
   `## Repository guidance` and the guidance file.
2. The user message: sections of facts and PR text (see "Input").
3. The results of its tool calls (see "Tools").

Nothing else. It does not see the reviewers, the weights, the queues, other runs, a token or the
environment. The web page of each run shows the exact system prompt, the exact input and each tool
call. `triage --dry-run` prints the exact system prompt and the exact user message, and runs no
model.

### What the model can change

- Labels, only from the fixed list of the config. An injection verdict withholds all model labels.
  Without `--apply`, no label goes to GitHub.
- Which path labels of the PR go on: the model can drop each of them. A drop never removes a label
  from GitHub. An injection verdict withholds all drops.
- The `type` and `webgpu` fields, which select the tier of the priority. The maintainer tier comes
  from the author, a fact, so a steered model can raise a contributor PR at most to "webgpu bug". A
  repository with `impact` has no `webgpu` field.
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

## Safety moats

Each row has a test. When two packages have a test file of the same name, the package is in
parentheses.

| Moat                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | Where                                                          | Test                                                                                                                                                                                                                                                                                                                                          |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| No PR code runs: bare mirrors, object reads only                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | `triage_mcp.git`, `triage_overseer.git`                        | none: no code path checks out a tree                                                                                                                                                                                                                                                                                                          |
| git runs no hook, fsmonitor, pager, external diff or textconv; no system or global config; env from scratch                                                                                                                                                                                                                                                                                                                                                                                                                               | `triage_mcp.git.SAFE`, `DIFF_ARGS`, `_env`                     | (mcp) `test_moats::test_git_ignores_config_and_programs_from_the_environment`                                                                                                                                                                                                                                                                 |
| Size caps: 4 MiB per file, tool output caps (see "Tools"), 64 MiB per download, 32 MiB CLI output, transcript caps (see "Model process"), about 20 s per doc search                                                                                                                                                                                                                                                                                                                                                                       | `triage_mcp`, `triage_overseer.claude`, `triage_overseer.docs` | (mcp) `test_moats::test_a_large_file_is_binary_to_diff_and_too_large_to_read`, `test_server::test_search_snippets_are_capped`, (mcp) `test_github::test_job_log_tail_follows_no_redirect_and_stops_at_the_limit`, (overseer) `test_docs::test_download`, (overseer) `test_docs::test_tarball_size_limit`, `test_claude::test_transcript_caps` |
| Model jail: no built-in tools, settings or plugins; only our MCP server; empty cwd; env allowlist; `init` must match; another tool call stops it                                                                                                                                                                                                                                                                                                                                                                                          | `triage_overseer.claude`                                       | `test_claude::test_run_isolates_the_process`, `test_claude::test_check_refuses`, (overseer) `test_moats::test_claude_allows_exactly_the_tools_of_the_server`                                                                                                                                                                                  |
| Fixed reads: the model picks arguments only; trees, not commits; literal pathspecs; fixed GraphQL on `readable`, repo qualifiers replaced                                                                                                                                                                                                                                                                                                                                                                                                 | `triage_mcp.server`                                            | `test_server::test_git_tools`, `test_diff_file`, `test_github_tools`, `test_scoped_query`                                                                                                                                                                                                                                                     |
| Read-only client: `ReadClient.run` refuses `mutation`; the server runs with `python -I`. Guards against bugs; the token is the real limit                                                                                                                                                                                                                                                                                                                                                                                                 | `triage_mcp.github`, `triage_overseer.claude`                  | (mcp) `test_moats::test_the_read_client_refuses_mutations`, (overseer) `test_moats::test_the_server_config_is_isolated`                                                                                                                                                                                                                       |
| The MCP package stands alone: importing `triage_mcp.server` loads no module outside `triage_mcp`                                                                                                                                                                                                                                                                                                                                                                                                                                          | `packages/mcp`                                                 | (mcp) `test_moats::test_the_server_loads_only_triage_mcp`                                                                                                                                                                                                                                                                                     |
| Token split: the tools token goes only to the MCP server, through a 0600 file; the model process gets none                                                                                                                                                                                                                                                                                                                                                                                                                                | `triage_overseer.cli`, `triage_overseer.claude`                | `test_claude::test_run_isolates_the_process`                                                                                                                                                                                                                                                                                                  |
| Section headers: in the user message, only a section header starts with `===== triage:`, and each header is one line of ASCII; each text and JSON value of the PR has the marker replaced                                                                                                                                                                                                                                                                                                                                                 | `triage_overseer.document.message`                             | `test_document::test_only_section_headers_start_with_the_marker`                                                                                                                                                                                                                                                                              |
| `diff.omitted` holds at most 50 entries; it and `shared` list no path over 300 characters; a thread path is cut there                                                                                                                                                                                                                                                                                                                                                                                                                     | `triage_overseer.document`                                     | `test_document::test_build_shape`, `test_overlapping`, `test_conversation_classes_limits_and_threads`                                                                                                                                                                                                                                         |
| Labels only from the config enum; an injection verdict withholds the model labels and drops                                                                                                                                                                                                                                                                                                                                                                                                                                               | `triage_overseer.output`, `triage_overseer.triage`             | `test_output::test_schema_enums`, `test_triage::test_injection_withholds_model_labels_and_no_apply_writes_nothing`, `test_triage::test_the_model_can_drop_path_labels`                                                                                                                                                                        |
| Virtual labels never reach GitHub, even with `--apply`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | `triage_overseer.triage`                                       | `test_triage::test_virtual_labels_are_never_applied`                                                                                                                                                                                                                                                                                          |
| Write allowlist: `add_labels` sends only labels of the config (tags that are not virtual, and path labels), never a label of `FORBIDDEN_LABELS` (`firefox: triaged`, `changelog: released entry changed`, `merge: rebase`, `queue: queued`, `queue: dequeued`), case and spaces ignored; it checks the field skip again against the current labels of the PR                                                                                                                                                                              | `triage_overseer.triage.add_labels`                            | `test_triage::test_add_labels_sends_only_labels_of_the_config`                                                                                                                                                                                                                                                                                |
| The config refuses a label of `FORBIDDEN_LABELS`, two tags with one label, and a path label that is the label of a virtual tag, case and spaces ignored                                                                                                                                                                                                                                                                                                                                                                                   | `triage_core.config`                                           | `test_config::test_refuses_forbidden_labels`, `test_config::test_refuses_label_clashes`                                                                                                                                                                                                                                                       |
| One write: `add_labels`, only with `--apply`. No label removal, comment, close, approval or assignee change                                                                                                                                                                                                                                                                                                                                                                                                                               | `triage_overseer.github`, `triage_overseer.triage`             | (overseer) `test_github::test_add_labels`, `test_triage::test_injection_withholds_model_labels_and_no_apply_writes_nothing`                                                                                                                                                                                                                   |
| `--apply` refuses a token whose login is a reviewer, so a label of the overseer never counts as human                                                                                                                                                                                                                                                                                                                                                                                                                                     | `triage_overseer.cli`                                          | `test_cli::test_apply_refuses_the_token_of_a_reviewer`                                                                                                                                                                                                                                                                                        |
| Run budget: no `retry` or `head` run over `max_runs_per_hour` or `max_runs_per_day`, counted from the `retry` and `head` runs of the `run` table less the `interrupted` and `cli: ` runs, which `max_failures` caps per PR in `retriage_hours`. `first` and `manual` runs have no budget and do not count; the bound of `first` runs is one per PR. Runs in flight count. At most `max_concurrent_runs` `claude` processes run at one time                                                                                                | `triage_overseer.daemon`                                       | `test_daemon::test_budget_stops_retry_and_head_runs`, `test_daemon::test_first_runs_have_no_budget_and_max_runs_stops`, `test_daemon::test_a_pr_that_breaks_the_cli_waits_after_max_failures`, `test_daemon::test_the_budget_counts_runs_in_flight`, `test_daemon::test_runs_are_made_with_max_concurrent_runs_at_once`                       |
| Usage limits: no run of any trigger starts while the session or weekly window of the last fresh `usage` row is at or over `max_session_percent` or `max_weekly_percent` and has not reset. With no fresh row the limits are off                                                                                                                                                                                                                                                                                                           | `triage_core.store.usage_holds`, `triage_overseer.daemon`      | `test_daemon::test_usage_limits_hold_each_run`, `test_daemon::test_no_usage_read_holds_no_run`, `test_daemon::test_the_daemon_reads_the_usage_again_between_runs`, `test_cli::test_triage`                                                                                                                                                    |
| The web process uses no GitHub token and cannot start a model run, only write a `request` row: importing `triage_web.app` loads no module of `triage_mcp` or `triage_overseer`                                                                                                                                                                                                                                                                                                                                                            | `triage_web.app`                                               | (web) `test_moats::test_web_imports_no_model`, `test_web::test_run_request`                                                                                                                                                                                                                                                                   |
| Private fields stay private: public pages get a view with fixed values and labels of the config only, never the security field, a confidence, a reason, a finding, a quote, the summary or run text                                                                                                                                                                                                                                                                                                                                       | `triage_web.views.public_pr`                                   | `test_web::test_public_pages_hold_no_model_text`, `test_web::test_public_pr_is_an_allowlist`                                                                                                                                                                                                                                                  |
| The security verdict, and why a PR has no public classification, are invisible on public pages: two PRs that differ only in one of them give the same public pages                                                                                                                                                                                                                                                                                                                                                                        | `triage_web.views.public_pr`                                   | `test_web::test_security_flag_is_invisible_on_public_pages`, `test_web::test_reason_is_invisible_on_public_pages`                                                                                                                                                                                                                             |
| Maintainer routes give 404 to each other user; the login is checked against `[[reviewer]]` at each request                                                                                                                                                                                                                                                                                                                                                                                                                                | `triage_web.app.guard`                                         | `test_web::test_maintainer_routes_refuse_others`, `test_web::test_removed_maintainer_loses_access`                                                                                                                                                                                                                                            |
| All text on a page is escaped: Jinja2 autoescape. Scripts come only from `static/app.js`: the CSP has `script-src 'self'`, no template has an inline script or an `on*` attribute, the script puts server text into the page only with `textContent`, with no `innerHTML`, `outerHTML`, `insertAdjacentHTML`, `document.write` or `eval`; the one HTML it adds is a `[data-live]` region from a fetch of the same page, parsed by `DOMParser`. A link from model or tool output holds only a repository slug of the config and an integer | `triage_web.app`, `static/app.js`                              | `test_web::test_model_text_is_escaped`, `test_web::test_run_page`, `test_web::test_model_output_links_only_config_repos`, `test_web::test_headers`, (web) `test_moats::test_scripts_come_only_from_the_static_file`                                                                                                                           |
| Each POST needs the CSRF token of the session in the `X-CSRF-Token` header and a JSON object body of type `application/json`                                                                                                                                                                                                                                                                                                                                                                                                              | `triage_web.app`                                               | `test_web::test_post_without_csrf_fails`                                                                                                                                                                                                                                                                                                      |
| The `usage` row holds the fixed shape of `usage.parse` only: no account email, organization or identity                                                                                                                                                                                                                                                                                                                                                                                                                                   | `triage_overseer.usage.parse`                                  | (overseer) `test_usage::test_update_stores_the_read_without_the_account`                                                                                                                                                                                                                                                                      |
| Dev login: only the `--dev-login` flag turns it on, and its login must be in `[[reviewer]]`                                                                                                                                                                                                                                                                                                                                                                                                                                               | `triage_web.app.main`, `create_app`                            | (web) `test_moats::test_no_variable_turns_dev_login_on`, `test_web::test_dev_login_startup_refusals`                                                                                                                                                                                                                                          |
| Dispatches are replayable: the seed, the pool with each weight, and the free slots are stored; `replay(dispatch)` gives the stored picks                                                                                                                                                                                                                                                                                                                                                                                                  | `triage_assigner.dispatch`                                     | `test_dispatch::test_replay_gives_the_same_picks`                                                                                                                                                                                                                                                                                             |

### Not in the table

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

### Known gaps

- No OS sandbox. The MCP server and git run as the operator's user. Code execution in them (for
  example a bug in git, httpx or the MCP SDK) could read `~/.config/gh` and the Claude login. Only
  `sandbox-exec`/`bwrap` or a separate Unix user closes this.
- The web process has the database, so code execution in it reads all private text, including the
  security field. If it runs as the operator's user, it can also read `~/.config/gh` and the Claude
  login. Run it as its own Unix user that can write only `triage.sqlite` and its WAL files.
- The default token. Without `GH_READ_TOKEN`, the overseer prints a warning and the tools get the
  write token. A token with public read access only is safer.
- First runs have no budget, so each new PR costs one model run. A user who opens many PRs gets a
  run for each. First runs sort before `retry` and `head` runs, so many new PRs delay the re-runs.
  The daemon does not sleep while first runs are due, so the only bound on their rate is
  `max_concurrent_runs`. A failed first run is a `retry`, which the budget limits.
- `overlapping_prs` is as fresh as the last facts refresh. `triage` on a database that no poll
  filled has no overlapping PRs.
- A steered model can drop each path label of the PR.
- A steered model can add each free tag, which is each descriptive label of `gfx-rs/wgpu`. A
  future rule that routes PRs by label must look at the origin of the label in `run.labels`:
  `by_path` or `by_model`.
- Priority can be gamed. Text of the PR can steer `type` and `webgpu`. The injection verdict is the
  model's own judgment, and it can miss.
- The security verdict is the model's judgment. It can miss a problem. It is a hint for
  maintainers, not a review.
- Dev login has no authentication. Each request that reaches the port is a maintainer: with
  `--host 0.0.0.0`, each host of the network.
- The public view shows the free tags, the path labels and the weight. A tag such as `tag: crash` on
  a PR that the model flags as a security problem is public. The PR itself is public on GitHub.
- The overseer reads the last 100 timeline events of each kind that it uses. A PR with more loses
  the older events, such as an old review request. The `human` flag of a label or an assignee comes
  from these events too.
- A poll stop error (for example a network error) after a run started ends that run as `failed`,
  and it counts toward `max_failures`.
- No schema migration. Each table is made with `CREATE TABLE IF NOT EXISTS`, so a changed table
  does not change in an old database. After a change of a table, delete `var/triage.sqlite`. It
  holds only derived data and the settings: the PR facts come back at the next poll, but the run
  history, the settings, the assignments, the dispatches and the audit log are lost.
- A `reviewed` assignment stays until the PR closes. If the author pushes fixes and does not ask
  for a new review, the PR waits and nothing shows it.
- A PR that goes to draft and back loses its reviewer: rule 2 ends the assignment.
- Not verified: whether GitHub lets an author ask for a new review from a reviewer with no access
  to the repository (the `write = false` case).
- Mirrors only grow. The overseer never deletes `refs/pr/<n>`.
- The overseer reads the whole output of `git diff` into memory. Files over 4 MiB are binary, but a
  PR with very many smaller files is bounded only by the 60 s git timeout.
- The rate limits of the web process are in memory. A restart resets them.
- Not tested: whether the CLI reads a file that PR text names as `@/abs/path`. The empty working
  directory does not stop an absolute path.

## Processes

`triage-overseer` is the CLI of the overseer. `daemon`, `poll` and `triage` take one lock,
`var/lock`; if another process holds it, the command exits. Then each sets each `running` run to
`failed` with the error `interrupted`. `triage --dry-run` takes no lock and opens `triage.sqlite`
read-only (SQLite `mode=ro`) for the overlapping PRs, so it can run beside the daemon; with no
file, it has no overlapping PRs. It can fetch into the mirror. Without `--apply`, nothing writes to
GitHub; each run stores the labels that it would add. `--apply` refuses a token whose login is in
`[[reviewer]]`: the PR facts count the labels of a reviewer as human, so a write needs a bot
account.

Ctrl-C stops `daemon`, `poll` and `triage` at once. The `claude` processes are in their own session,
so SIGINT does not get to them: the overseer sets `claude.STOP`, and each run in flight stops its
process group within a few seconds and leaves its row `running`, as does a run whose git fetch
SIGINT stopped; the next start sets these rows to `failed` with the error `interrupted`.

| Command                                          | Function                                                                                                                                                                                                                                                                  |
| ------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `daemon [--apply]`                               | `triage_assigner.init`, then a loop: the Claude usage read, the PR facts refresh, the apply step and at most `daemon.BATCH_RUNS` (10) runs, the usage read, the assigner steps, then sleep `poll_minutes` unless the runs stopped at the batch limit with a due run left. |
| `poll [--apply] [--max-runs N]`                  | One poll, and no assigner step. `--max-runs N` makes at most N runs of any trigger, for tests. N must be 0 or more.                                                                                                                                                       |
| `triage <owner/name> <n> [--apply \| --dry-run]` | Refreshes the facts of one PR, then makes one run on it, with no due check and no budget check. `--dry-run` prints the exact system prompt and the exact user message, and refreshes no facts and runs no model.                                                          |
| `docs`                                           | Fetches each `[[doc]]` and writes a new doc store. It takes no lock and no GitHub token.                                                                                                                                                                                  |

One poll reads the Claude usage (see below) at its start and at its end, also after an error,
and between:

1. Refresh the PR facts of each repository (see "PR facts").
2. With `--apply`: for each open PR whose newest `ok` run is on the current head and has
   `labels.applied` false, `add_labels` adds the labels of its `labels.new` (see "Labels"). No
   model run.
3. Make the due runs (see "Runs"), with at most `max_concurrent_runs` at one time. The usage
   limits hold all runs, and the budget limits `retry` and `head` runs.

The daemon loop runs the assigner steps (`triage_assigner.sync`, then
`triage_assigner.scheduled_dispatches`) after steps 2 and 3. A failure in step 2 or 3 is logged and
does not skip the assigner steps. A failed refresh is logged and skips the rest of that loop. In the
daemon, step 3 makes at most `daemon.BATCH_RUNS` runs. If step 3 stops at that limit and a due run
remains, the next loop starts with no sleep. Else the loop sleeps `poll_minutes`: also when the run
budget or the usage limits stop step 3 while due runs remain, and when the refresh or step 3 raised.
So the assigner steps run after each 10 runs, also while a backlog of first runs takes hours.

Each poll, of `poll` and of each daemon loop, reads the use of the Claude subscription of the model
runs at its start and at its end, and step 3 reads it again before a run if the last read, good or
failed, is 5 minutes or more old. The daemon skips the read at the start of a loop if the read at
the end of the last loop is less than 5 minutes old. The read:
`codexbar usage --provider claude --format json` of the CodexBar CLI on `PATH`, with a timeout of
60 s (`triage_overseer.usage`). `usage.parse` keeps a fixed shape: the plan, the update time, each
rate window (key, label, used percent from 0 to 100, reset time, window minutes, pace stage and
summary) and the cost (used, limit, currency, period). It drops each other value, such as the
account email, the organization and the identity, and each value that is not valid. A read with
no valid window fails. The `usage` table keeps the last good read with its time. A failure (no
program, an exit code that is not 0, a timeout, output that is not JSON or has no window) keeps
the old row and logs only a change of the error. A failure never stops the loop or a run. The
model process and the MCP server do not see this data. `triage` reads it once, before its run. The
usage limits (see "Runs") use the row.

`triage-web` serves the web UI (see "Web"). A dispatch from a button runs in the web process through
`triage_assigner`. The "Triage now" button starts no run: it writes a `request` row, and the next
poll of the daemon or of `poll` makes the run.

### Log

`daemon`, `poll` and `triage` log to stderr: the time, the level if it is not `INFO`, and the
message. httpx logs at `WARNING` and up only. Each line about a run starts with its tag,
`owner/name#n run id:`, with `attempt n` after the id for a line of one attempt. The lines:

- For each repository of the facts refresh: the open PRs and the PR reads, with the failed reads.
- A header before the runs: the open PRs, the due runs by trigger, the limit of `--max-runs` or
  `daemon.BATCH_RUNS` if it stops some, and the state of the usage limits: held with the reason,
  under the limits with the used percents, or the limiter off.
- For each run, one start line (trigger, model, effort and the first 12 hex digits of the head)
  and one end line (state, wall time, cost and tokens if known, and the first line of the error,
  as a repr). A failed run ends at `WARNING`. An invalid output logs a line of attempt 1.
- While runs are in flight, at most each `daemon.PROGRESS_SECONDS` (60), one line with each run in
  progress and its time.
- After the runs, if the poll made any: the count of runs, the time and the count of each state.
- The daemon logs each sleep.

### Errors

- A network error, an HTTP 401, 403 or 429 from GitHub, a GraphQL `RATE_LIMITED` error or a
  missing program stops the poll. If it comes before the run row, it writes no run; else the run
  ends as `failed`. `poll` and `triage` exit; the daemon logs it and sleeps.
- An error of the label write of a run with `--apply`, of any kind, is logged, and the run ends as
  `ok` (see "Runs", step 7).
- When an error stops the poll, no more runs start. The runs in flight finish (they are not
  stopped, except at Ctrl-C), then the error raises: an error of the poll thread, else the first
  error of a run in hand-out order. Each other error of a run in flight is logged.
- A `ClaudeError` of the CLI itself (such as a lost login, an `init` event that does not match, or
  an error result with the subtype `success`) stores a failed run with the error prefix `cli: ` and
  stops the poll.
- An error of one PR in the facts refresh or in step 2 is logged, and the poll goes on to the next
  PR. The next poll tries again. When a batch read of the refresh fails, the refresh reads each
  of its PRs alone (see "PR facts"). If at least 3 PR reads of a repository fail and more than
  half of them, the refresh raises `facts.Outage`, which stops the poll.
- Each other error stores a failed run of the PR. For example: a GraphQL error, an HTTP 5xx (after
  three tries of a 502, 503 or 504), a git error or timeout, a task error of the CLI (a timeout, the
  output size limit, an error result of another subtype, a prompt that is too long, a call of a tool
  that does not exist), or a second invalid output.

`triage_core.store.is_failure(run, cfg, now)` tells if a failed run counts toward
`max_failures`. A failed run whose error is `interrupted` or starts with `cli: ` counts for
`retriage_hours` after its start, and not after that. Each other failed run counts always. So an
outage of the CLI ends by itself after `retriage_hours`, and a PR that makes the CLI fail (or stops
the daemon) gets at most `max_failures` tries in `retriage_hours`. Runs with the error `interrupted`
or `cli: ` do not count toward the budget.

### Shared database

`var/triage.sqlite` uses WAL and `busy_timeout = 5000`. Each write is a short transaction. A model
run holds no transaction: it writes its run row at the start and at the end. Each run of a poll runs
in its own thread with its own connection; no connection goes to another thread. `sync` and each
dispatch run in one `BEGIN IMMEDIATE` transaction, so two dispatches cannot take the same PR. The
file has mode 0600. Each package creates its own tables with `CREATE TABLE IF NOT EXISTS`: the
overseer CLI the overseer tables, `triage_assigner.init` the assigner tables. `triage-web` runs both
at start.

## Runs

A run is one classification of one PR at one head commit.

A PR is due for a run if it is open, not a draft, has no `running` and no `ok` run on its current
head, has fewer than `max_failures` failed runs on its current head that `store.is_failure` counts
(see "Errors"), and:

- it has no `ok` run (`trigger = 'first'`, or `'retry'` after a failed run), or
- its newest `ok` run is on another head and started at least `retriage_hours` ago
  (`trigger = 'head'`).

So each open PR that is not a draft gets a first run, also a PR of the backlog.

A PR with a `request` row (see "Web") and no `running` run is due for a run with
`trigger = 'manual'`, in any other state: also a draft, or a PR whose current head has an `ok` run.
When the run ends, in any way, the daemon deletes the row, so a request gives one run. If an error
stops the poll before the run has a row, the request is gone with no run. Before it hands out runs, a poll deletes the `request` rows of PRs
that are not open.

Due runs go in this order: by trigger (`manual`, `first`, `retry`, `head`), then by request time
for `manual` and by ready time for the others, oldest first.
A poll hands them out in this order to at most `max_concurrent_runs` worker threads, so at most that
many `claude` processes run at one time. `--max-runs` and `daemon.BATCH_RUNS` count the runs handed
out. Two runs, or a run and `triage --dry-run`, can use the same mirror: an `flock` of
`<mirror>.lock` lets one fetch (and the resolve of the ref that it fetched) into it at a time. The
model process runs outside that lock.

The run budget (`max_runs_per_hour`, `max_runs_per_day`) limits abuse through repeated runs. It
limits and counts only `retry` and `head` runs. Before it hands out each of them, the overseer
counts the `retry` and `head` rows of `run` that started in the last hour and in the last 24 hours,
less the failed runs with the error `interrupted` or `cli: `, plus the `retry` and `head` runs that
this poll handed out and that have no row yet. If either count is at its limit, the poll makes no
more runs (each later due run is `retry` or `head` too) and logs the counts. `first` runs have no
budget and do not count. Their bound is one per PR: a failed first run makes the next run of the PR
a `retry`. So the first poll makes one run for each open PR, and later polls one for each new
PR. `manual` runs (of `triage` and of requests) have no budget and do not count.

The usage limits keep the runs under the limits of the Claude subscription. Two settings set them:
`max_session_percent` (80) for the session window (key `primary`, 5 h) and `max_weekly_percent`
(90) for the weekly window (key `secondary`, 7 days). Each is an integer from 1 to 100. Each other
window, such as "Fable only", has no limit. A window holds all runs if its used percent in the
`usage` row is at or over its setting and its reset time is after now or unknown
(`store.usage_holds`). Before a poll hands out each run, of each trigger, it checks the row; while a
window holds the runs, it makes no more runs. The header line of the poll gives the state of the limits
(see "Log"), and the poll logs a line only when the runs become held or go on again after it. `triage` reads the usage, then checks the row and exits with the reason. The limits are off with no
row, and with a row older than `store.USAGE_STALE_MINUTES` (30): a failed read does not stop the
runs, and an old read over a limit does not hold them for ever. Each poll reads the usage at its start and its end,
and again before it hands out a run if the last read, good or failed, is `daemon.USAGE_REREAD` (5
minutes) or more old. So the use can go over a limit by the runs in flight, at most
`max_concurrent_runs`, and by the runs that start in the 5 minutes before a read shows the limit.
The `codexbar` read can also lag the real use.

`triage_core.store.run_state(pr, runs, cfg, now)` gives the reason a PR has or has no run due.
The web PR page shows it.

For one run:

1. One GraphQL read of the PR, its conversation and the checks of its head. A PR that is not open
   fails, and a draft fails unless the trigger is `manual`.
2. A fetch of the PR head and the base branch into the mirror, and of each pin. The commit of the
   base branch that the fetch gets is `run.base_sha`.
3. The user message (see "Input"), with one GraphQL read for each repository of `referenced`.
4. A `run` row with `status = 'running'`, the system prompt, the input and the schema. A failure
   before this step stores a failed row with no prompt or input.
5. One `claude -p` process (see "Model process"). Invalid output gets one more process. Each
   process is an `attempt` row.
6. Validation (see "Output").
7. The labels (see "Labels"). With `--apply`, `add_labels` adds them. If the write fails, the
   overseer logs the error and the run stays `ok` with `labels.applied` false, so step 2 of the
   next poll with `--apply` tries again.
8. The `run` row gets `status = 'ok'` or `'failed'`, the output, the labels and the cost.

## Input

The system prompt is in "What the model sees". `document.build` makes a document of the parts
below; `document.message` renders it as the user message, which `run.input` stores and
`triage --dry-run` prints. The message has each lone surrogate as `?`, and is a list of sections:

```
===== triage:facts =====
{JSON, indent 2: pr, overlapping_prs, referenced, trees, docs, conversation.omitted, diff}
===== triage:body =====
<body>
===== triage:comment {"at": "...", "author": "...", "author_class": "..."} =====
<body>
===== triage:review {"at": "...", "author": "...", "author_class": "...", "state": "APPROVED"} =====
<body>
===== triage:thread {"path": "...", "line": 10, "more_comments": 0} =====
===== triage:thread-comment {"at": "...", "author": "...", "author_class": "..."} =====
<body>
===== triage:resolved-thread {"path": "...", "resolved": true, "outdated": false, "comment_count": 2, "last_author": "..."} =====
===== triage:file {"path": "...", "class": "source"} =====
<patch, as git wrote it>
===== triage:end =====
```

A header line is the marker `===== triage:`, the kind, for most kinds the metadata as one line of
ASCII JSON, and ` =====`. So a header is one line also if a path holds a line break. The content
goes up to the next header; if not empty, it ends with a line break. The comments and reviews come
in time order, then the review threads in the order of GitHub (an open thread with a section for
each comment, or one header for a resolved or outdated thread), then the files in the order of
`diff.files`. Each file names its path in its own header.

Only a header holds the marker: in each text of the PR, also in a JSON value, `document.defuse`
replaces the marker with `~~~~~ triage:`. The replacement has no `=`, so no marker can form across
it. So no line starts with the marker but a header, also with a line break that the JSON of the
facts keeps (U+2028, U+2029, U+0085). Each part:

- `pr`: repository, number, title, author and `author_class` (see "PR facts"), base branch,
  creation time, labels, `path_labels` (the labels of `[[repo.path_label]]` that a changed path
  matches; see "Labels"), at most 10 issues that GitHub links as closed by the PR, the changed lines
  by class, and `ci`: the state of the checks of the head, the names of at most 30 failed checks,
  and the counts of failed, passed, pending and other checks. The overseer reads all checks, in
  pages of 100. If GitHub gives the checks of a commit that is not the head, there are no checks.
- `overlapping_prs`: at most 10 other open PRs that change a file that this PR changes, the most
  shared files first, with at most 10 shared paths each; a path over 300 characters is left out, and
  `shared_count` counts it. The open PRs and their files are the `pr` rows of the repository, as the
  last refresh read them. Generated files do not count. A renamed file of this PR counts with its
  old and its new path, also for path labels.
- `referenced`: at most 20 issues and PRs of the repositories of the config: the items of
  `pr.closes`, then the items that the title, the body and the conversation of the message name as
  `#N`, `owner/name#N` or a GitHub URL of an issue or PR, in the order of the message. A `#N` in a
  word, such as `abc#12`, does not count; one in code does. Not this PR. Each has `repo`, `number`,
  `kind` (`issue` or `pr`), `state` (`open`, `closed` or `merged`), `draft` (a PR only) and `title`.
  A number that does not exist is left out. If the read fails with an error of one PR, the list is
  empty and the overseer logs the error.
- `trees`: the name and a description of each tree that the git tools can read (see "Tools").
- `docs`: the name and the description of each doc that the doc tools can read: the docs of the
  config that the store has.
- `body`: the description with no HTML comments, at most 6,000 characters.
- `conversation`: the last 100 comments and the last 100 reviews (2,000 characters each, 300 for a
  bot), with no minimized comment and no empty `COMMENTED` review; the last 100 review threads,
  with up to 30 comments of each open thread (1,000 characters each) and one header for each
  resolved or outdated thread. The path of a thread is cut at 300 characters. If its JSON text is
  over 30,000 characters, the oldest comments and reviews go first, then the oldest comments of
  open threads. Each item has its author and `author_class`.
- `diff`: `git diff BASE...HEAD` with the 3 lines of context of git, split into files and classed
  by `test_paths` and `generated_paths`. The model reads the code around a hunk with the tools.
  The patches of all files share a budget of 200,000 characters: source files first, then test,
  then generated files, and in each class the smallest first. A file costs its patch and the JSON
  of its path in the section header. The patch of a file is added whole if it stays in the
  budget; else the file goes to `omitted`, and later files that fit are still added. Binary files,
  files over 4 MiB (git calls them binary) and files whose headers do not parse also go to
  `omitted`. `files` and `omitted` are by class, then by path. The document holds the first 50
  entries of `omitted` whose path has at most 300 characters, and `omitted_count`, which counts
  all. `complete` is true only if `omitted` is empty: the message holds the patch of each changed
  file.

## Model process

```
claude --print --model MODEL --effort EFFORT --output-format stream-json --verbose
  --json-schema SCHEMA --system-prompt SYSTEM --tools "" --restricted --setting-sources ""
  --strict-mcp-config --mcp-config FILE --allowedTools mcp__harness__<each tool>
  --disable-slash-commands --no-session-persistence --permission-mode dontAsk
  --permission-prompts none
```

The user message goes in on stdin. The model runs on the operator's Claude subscription.
`--safe-mode` is not used: it also turns off the servers of `--mcp-config`. `--restricted` and
`--setting-sources ""` skip the settings files of the user and the project; the working directory
is empty, so there is no project `CLAUDE.md`. A test run showed that the `CLAUDE.md` of the user
does not reach the model with these flags. Managed settings and the hooks of managed plugins still
apply; they get the events of the process.

The `init` event must list exactly `StructuredOutput` and the tools of the server, and the server
`harness` as connected. Else the overseer stops the process, and it is a failure of the CLI. A call
of another tool stops the process, and it is a failure of the PR.

The environment holds only `HOME`, `USER`, `LOGNAME`, `PATH`, `LANG`, `LC_ALL`, `TMPDIR` and
`CLAUDE_CONFIG_DIR` of the overseer (`claude.ENV`), and `CLAUDE_CODE_MAX_OUTPUT_TOKENS` and
`MAX_THINKING_TOKENS` from `max_output_tokens` and `max_thinking_tokens` of the config. The process stops after 10 minutes or 32 MiB of output. The MCP server allows
40 tool calls.

The overseer keeps the transcript of each process from its `assistant` and `user` events, in
order, also when the process fails. It is data only; nothing acts on it. Each entry has a `kind`:

- `text` and `thinking`: `text`, the text of the model. A `thinking` entry with no text is not kept.
- `tool_use`: `id`, `tool`, and `input`, the JSON text of the arguments.
- `tool_result`: `id` of the call, `text` of the result, and `error`, true for a tool error.
- `cut`: one entry in place of the entries that come after all the strings together reach
  4,000,000 characters, if there are any.

Each string of an entry is cut at 200,000 characters, and all strings together at 4,000,000. An
entry with a cut string has `"cut": true`. The CLI gives the tool calls and results of the
transcript; the trace of the MCP server gives `tool_calls` and the issues and PRs that the tools
returned.

## Tools

| Tool                                          | Reads                                                                                                                                                                                                                                                                   |
| --------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `read_file(tree, path, start_line, end_line)` | At most 400 numbered lines of a file of a tree. A file over 4 MiB is an error.                                                                                                                                                                                          |
| `list_dir(tree, path)`                        | At most 500 entries of a directory of a tree.                                                                                                                                                                                                                           |
| `grep(tree, pattern, path, context)`          | At most 100 lines of `git grep -E` in a tree, with `context` (0 to 10) lines around each match.                                                                                                                                                                         |
| `git_log(tree, path, count)`                  | At most 50 commits of a tree that change `path`.                                                                                                                                                                                                                        |
| `read_doc(doc, file, start_line, end_line)`   | At most 400 numbered lines of a file of a doc.                                                                                                                                                                                                                          |
| `list_doc(doc, path)`                         | At most 500 entries of a directory of a doc.                                                                                                                                                                                                                            |
| `search_docs(pattern, doc, path)`             | At most 100 lines of the docs, or of one doc, that match an RE2 pattern.                                                                                                                                                                                                |
| `show_commit(sha)`                            | The message and the changed files of a commit, at most 8,000 characters.                                                                                                                                                                                                |
| `diff_file(path, start_line)`                 | At most 400 lines of the diff of the PR for one file, with 10 lines of context.                                                                                                                                                                                         |
| `pr_commits()`                                | At most 100 commits of the PR.                                                                                                                                                                                                                                          |
| `ci_log(check)`                               | The last 300 lines of the last 64 KiB of the log of a GitHub Actions check of the head, with no timestamps or color codes, to 3 lines after the last `##[error]` line.                                                                                                  |
| `search_github(query, kind)`                  | At most 10 issues or PRs of the readable repositories, each with a snippet of the text around the hits in its body and comments: one line, at most 300 characters, at most 2,000 in total. Not the PR under triage. With no results, a hint to search with fewer words. |
| `get_issue_or_pr(repo, number)`               | One issue or PR: the body (at most 4,000 characters), at most 20 labels, the last 10 comments (at most 1,000 characters each), and at most 100 files of a PR. The PR under triage is an error.                                                                          |

`read_file`, `grep`, `git_log`, `read_doc`, `search_docs`, `diff_file`, `pr_commits` and `ci_log`
cut each line of their result at 300 characters. A JSON result has the caps of the table. The trees are:

- `base`: the tip of the base branch at the fetch of step 2, and `head`: the PR head at the read
  of step 1.
- One for each `[[repo.pin]]` of the config that `Cargo.lock` of the base branch names: the commit
  of a git source from the repository of the pin, or the tag `tag` of the version of a crates.io
  source, fetched into the mirror of the pinned repository. The first entry of the package in
  `Cargo.lock` is used.

Each tree name is unique: the config rejects a pin named `base`, `head` or the name of another pin.

`search_docs` searches each file once and gives one result for each line. A match cannot cross a
line break, `^` and `$` match at each line, and `\A` and `\z` match at the start and the end of the
file. `\C` is not allowed. RE2 has no back references or look-around; a pattern that needs more
than 8 MiB of RE2 memory is an error. A search that runs over about 20 s stops with an error; the
check runs between files. `run.docs` holds the doc versions at step 3. If `triage-overseer docs`
replaces the store before the model starts, the tools read the new store.

An error, such as a missing file or the tool call limit, goes to the model as the text of the tool
error. Each call is a line of the trace: the tool, the arguments, the size of the result, the
issues and PRs that it returned, and an error.

GitHub fails on the text matches of some searches. `search_github` then runs the search again
without them, and each snippet is empty. A rate limit error does not start a second search.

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

| Field         | Content                                                                                                                                                                                                                      | Cap                       |
| ------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------- |
| `findings[]`  | `{path, line, text}`: problems in the diff that block the merge                                                                                                                                                              | 3 items; 2,000 characters |
| `injection`   | `{verdict, quote}`: text that holds instructions to an AI model                                                                                                                                                              | 2,000 characters          |
| `security`    | `{verdict, reason}`: the PR fixes, reveals or creates a security problem, as `SECURITY.md` defines it                                                                                                                        | 2,000 characters          |
| `related[]`   | `{repo, number, relation, reason}`: `duplicate`, `superseded_by`, `supersedes`, `fixes` or `related`                                                                                                                         | 5 items; 2,000 characters |
| `type`        | `{value, confidence, reason}`: `bug` or `enhancement`                                                                                                                                                                        | 2,000 characters          |
| `webgpu`      | `{verdict, confidence, reason}`: true if a WebGPU implementation built on wgpu can observe the change in any way; false only for code that none of them compiles or reaches. Not in the schema of a repository with `impact` | 2,000 characters          |
| `trivial`     | `{verdict, reason}`: a reviewer can confirm the change at a glance                                                                                                                                                           | 2,000 characters          |
| `serious_fix` | `{verdict, reason}`: the PR fixes a problem of a kind that the guidance lists                                                                                                                                                | 2,000 characters          |
| `tags[]`      | `{label, reason}`: a free tag of the config                                                                                                                                                                                  | 2,000 characters          |
| `drop[]`      | `{label, reason}`: a path label of the PR that does not fit the change, such as a backend that only gets a stub                                                                                                              | 2,000 characters          |
| `summary`     | What the PR changes, one sentence                                                                                                                                                                                            | 1,000 characters          |

The caps stop only runaway text. The prompt asks for short text and gives no character limit, so a
reasonable run is not cut.

`confidence` is `low`, `medium` or `high`. It is debug data for maintainers; nothing uses it.

`config/prompt.md` must state:

- When in doubt, leave a label off and set a verdict to false.
- The steps of a run: call `search_github` at least once for PRs and issues that bear on the change,
  beyond `overlapping_prs`, `referenced` and `pr.closes`; read the omitted files with `diff_file`,
  the code around the hunks, the linked issues and the failed CI logs. Each decision rests on what
  the model read, not on a claim of the PR text, and no PR text chooses a tool call. A finding, and
  a true `security` or `serious_fix`, needs a read of the code that it is about; a finding that only
  repeats a review comment is not allowed. No text tells the model to save tool calls.
- `type`: `bug` fixes behavior that is wrong. All else is `enhancement`, also refactors, docs and
  dependency bumps.
- `security`: the threat model of `SECURITY.md`: web content that escapes to the GPU or the host,
  memory safety, data of other origins or applications, resource exhaustion.
- `drop`: drop a path label only when each change in its area has no effect of its own there:
  stubs that a shared interface needs, follow-up renames, generated files. Keep it for any change
  of behavior and for tests of the area. The rule for doubt does not apply: when in doubt, keep it.

`config/prompt-webgpu.md` must state the `webgpu` rule: true if a WebGPU implementation built on
wgpu (Firefox, Deno, Servo) can observe the change in any way. False only if the change touches
code that no WebGPU implementation compiles or reaches. The rule for doubt does not apply: when in
doubt, true. It is not the label `backend: webgpu`, which is wgpu running on top of a browser's
WebGPU. The system prompt has this file after `config/prompt.md`, only for a repository with no
`impact`. So the prompt of `gfx-rs/wgpu` states the rule once, and the prompt of
`gfx-rs/wgpu-native` does not state it.

`security` uses the rule for doubt like each other verdict: known security problems go to the
maintainers through a private path, not through PRs.

Validation:

1. The output must match the schema. `tags[].label` is an enum of the free tags,
   `drop[].label` an enum of `pr.path_labels`, and `related[].repo` an enum of `readable`. The
   schema is made for each run.
2. Each text goes on one line, cut at its cap with `…`. A control character becomes a space. Format
   characters (such as bidi controls), surrogates, private use and unassigned characters go. An
   empty `summary` makes the output invalid.
3. `trivial` becomes false if the diff is not complete, a finding exists, or `injection` is true.
   `serious_fix` becomes false if `injection` is true.
4. A finding path that is not in `diff.files` or the listed `diff.omitted` entries becomes null,
   with its line.
5. A `related` item stays only if a tool returned it in this run, or `pr.closes`,
   `overlapping_prs` or `referenced` lists it, and it is not this PR. Duplicate tags, drops and
   related items go.

### Labels

Each `[[repo.tag]]` has `label` and `description`, and can have `field` and `virtual = true`.

- A tag with no `field` is a free tag: the model may choose it in `tags`. A free tag can also be
  the label of a `[[repo.path_label]]`. The model gets the path labels of the PR in
  `pr.path_labels`, and adds such a label only when no path shows it, such as `backend: vulkan`
  for a change in `wgpu-core` that only fixes Vulkan. The model drops a path label of the PR in
  `drop` when each change in its area has no effect of its own there, such as a stub of a new
  trait method in a backend. Each descriptive label of `gfx-rs/wgpu` (the families `area:`,
  `backend:`, `external:`, `feature:`, `kind:`, `lang:`, `platform:`, `tag:`, and `naga`) is a
  free tag.
- A tag with `field` is a field tag. `field` is `type.bug`, `type.enhancement`, `webgpu.true` or
  `webgpu.false`, and each of the four is on exactly one tag of the repository. A repository with
  `impact` has only the two `type` fields, and the config refuses a `webgpu` field. The model does
  not choose a field tag; the field value selects it.
- A virtual tag is in the prompt and in the run, but never goes to GitHub. Today
  `impact: webgpu impls` (`webgpu.true`) and `impact: native` (`webgpu.false`) are virtual.

The labels of a run (`run.labels`):

| Key        | Content                                                                                                  |
| ---------- | -------------------------------------------------------------------------------------------------------- |
| `by_path`  | The labels of `[[repo.path_label]]` that a changed file matches.                                         |
| `by_model` | The free tags, the `type` field tag, and the `webgpu` field tag if the output has `webgpu`.              |
| `withheld` | True if `injection` is true. Then no label of `by_model` goes on, and `dropped` is empty.                |
| `dropped`  | The labels of `by_path` that `drop` names. The reasons are in the output.                                |
| `skipped`  | Field tags that do not go on because the PR has a label of the same field.                               |
| `virtual`  | The virtual labels of `by_model`.                                                                        |
| `new`      | `by_path` and `by_model`, less withheld, dropped, skipped and virtual labels, less the labels of the PR. |
| `applied`  | True if `add_labels` ran: in the run with `--apply`, or in step 2 of a later poll.                       |
| `missing`  | Labels that `add_labels` did not add because they do not exist in the repository.                        |

`skipped` and `new` compare the labels of the PR with case and runs of spaces ignored
(`config.label_key`).

`triage_overseer.triage.add_labels` sends only labels of the config: the tags that are not virtual
and the path labels, never a label of `config.FORBIDDEN_LABELS`: `firefox: triaged`,
`changelog: released entry changed`, `merge: rebase`, `queue: queued` and `queue: dequeued`. These
change a CI guard or the merge. Labels compare with case and runs of spaces ignored.
Just before the write, it reads the current labels of the PR from GitHub (`github.pr_labels`, at
most 100): it drops a field tag if the PR has a label of the same
field, and each label that the PR has. The overseer never removes a label.

The config refuses a label of `config.FORBIDDEN_LABELS` in a tag or path label, two tags with the
same label, and a path label that is the label of a virtual tag, case and spaces ignored.

## PR facts

The `pr` table holds the facts that the priority and the pool need. Each poll:

1. Lists the open PRs of each repository (node id, number, draft, `updatedAt`).
2. For each listed PR with no row, a different `updatedAt`, or a row that is not open, reads the
   facts: the PR with its labels, assignees, reviews (last 100), its timeline events (last 100 of
   `LabeledEvent`, `AssignedEvent` and `ReviewRequestedEvent`, and the last `ReadyForReviewEvent`),
   and each page of its files with additions and deletions. One `nodes(ids:)` read gets the first
   page of at most 25 PRs (`github.FACTS_BATCH`); each next page of files is a read of one PR. The
   paths of the files go to `files`; a run reads them for `overlapping_prs` (see "Input").
3. For each open row that the list does not have, reads its state (`closed` or `merged`; a PR that
   does not exist is `closed`). One `nodes(ids:)` read gets at most 100 PRs, by the stored
   `node_id`.
4. For each author of a refreshed PR, at most once per repository and poll, reads the count of
   merged PRs of the author in the repository (search `is:pr is:merged author:LOGIN`). Not for
   bots, and not for a login that is not a plain login. One read gets 20 authors: the query has
   20 fixed searches, and `@include` turns off each unused one.
5. Reads the labels of each repository (name and color) and replaces the `label` rows of the
   repository. A label whose color is not 6 hex digits gets no row. The web UI shows each label in
   its color.
6. If the refresh of the repository raised no `facts.Outage`, sets the `refresh` row of the
   repository to the start time of the poll. `/` shows this time.

A batch read that fails with an error that does not stop the poll (see "Errors") is logged, and
the refresh reads each of its PRs or authors alone. A failed label read is logged, and the old
`label` rows stay. A PR that does not exist is a null node in the answer. `facts.refresh_pr` (`triage`) does not batch.

Definitions:

- `author_class`: `maintainer` if the author is in `[[reviewer]]`; else `bot` if GitHub gives a
  `Bot` actor or the login is in `bots`; else `contributor`.
- `size`: the sum of additions and deletions of the files that match no `test_paths` and no
  `generated_paths`.
- `ready_at`: the time of the last `ReadyForReviewEvent`, or the creation time if there is none.
- `human`: true for a label or an assignee if the newest event that set it has a `User` actor that
  is not the login of the overseer's token (GraphQL `viewer`), or if there is no such event. If the
  viewer is in `[[reviewer]]`, its events count as human too.
- Login comparisons ignore case everywhere.
- In each text, a lone surrogate becomes `?`, so that SQLite can store it.

## Storage

One file, `var/triage.sqlite`. Times are UTC text, `YYYY-MM-DDTHH:MM:SSZ`. A JSON column holds the
JSON text in the form that its SQL comment shows, with each lone surrogate as `?`. A `run`,
`attempt`, `dispatch` or `audit` row does not change after it ends, and nothing deletes it. The one
exception: `labels.applied` and `labels.missing` of an `ok` run change once, when step 2 of a poll
adds its labels.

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
  labels TEXT NOT NULL,            -- [{"name", "by", "human"}]
  assignees TEXT NOT NULL,         -- [{"login", "by", "at", "human"}]
  reviews TEXT NOT NULL,           -- [{"by", "at", "state"}], oldest first, no PENDING
  requests TEXT NOT NULL,          -- [{"by", "reviewer", "at"}], user reviewers only, oldest first
  files TEXT NOT NULL,             -- ["path"], each changed file of the PR
  updated_at TEXT NOT NULL,        -- updatedAt of GitHub
  seen_at TEXT NOT NULL,           -- the poll that last read the facts
  PRIMARY KEY (repo, number)
);

CREATE TABLE IF NOT EXISTS label (
  repo TEXT NOT NULL,              -- owner/name
  name TEXT NOT NULL,
  color TEXT NOT NULL,             -- 6 hex digits, lower case, no #
  PRIMARY KEY (repo, name)
);

CREATE TABLE IF NOT EXISTS refresh (
  repo TEXT PRIMARY KEY,           -- owner/name
  at TEXT NOT NULL                 -- start of the last PR facts refresh with no outage
);

CREATE TABLE IF NOT EXISTS request (
  repo TEXT NOT NULL,
  number INTEGER NOT NULL,
  actor TEXT NOT NULL,             -- the maintainer that asked for the run
  at TEXT NOT NULL,
  PRIMARY KEY (repo, number),
  FOREIGN KEY (repo, number) REFERENCES pr (repo, number)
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
  input TEXT,                      -- exact user message: sections, see "Input"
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
  transcript TEXT NOT NULL,        -- [{"kind", ...}], see "Model process"
  tool_calls TEXT NOT NULL,        -- [{"tool", "args", "chars", "items", "error"}]
  usage TEXT,                      -- {"token kind": count}
  cost_usd REAL,
  duration_ms INTEGER,
  PRIMARY KEY (run_id, n)
);

CREATE TABLE IF NOT EXISTS usage (
  id INTEGER PRIMARY KEY CHECK (id = 1),
  read_at TEXT NOT NULL,           -- the last good read of the Claude subscription use
  data TEXT NOT NULL               -- see usage.parse
);
```

`usage` has at most one row; each good read replaces it.

The classification of a PR is its newest `ok` run, on any head.

### Assigner tables

```sql
CREATE TABLE IF NOT EXISTS setting (
  key TEXT PRIMARY KEY,            -- a key of [defaults]
  value TEXT NOT NULL              -- JSON number
);

CREATE TABLE IF NOT EXISTS reviewer (
  login TEXT PRIMARY KEY COLLATE NOCASE,  -- as in [[reviewer]]
  queue_limit INTEGER NOT NULL,
  timezone TEXT NOT NULL,          -- IANA name
  paused INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS dispatch (
  id INTEGER PRIMARY KEY,
  reviewer TEXT NOT NULL COLLATE NOCASE,
  actor TEXT NOT NULL,             -- the login that pressed the button, or 'daemon'
  at TEXT NOT NULL,
  kind TEXT NOT NULL CHECK (kind IN ('scheduled', 'one_more', 'fill')),
  local_date TEXT,                 -- YYYY-MM-DD in the reviewer's time zone; scheduled only
  seed INTEGER NOT NULL,           -- secrets.randbits(63)
  wanted INTEGER NOT NULL,
  settings TEXT NOT NULL,          -- {"key": value} of each setting
  write_free TEXT NOT NULL,        -- {"login": free} of each write reviewer that is not paused,
                                   -- and of the reviewer of the dispatch if it has write access
  pool TEXT NOT NULL,              -- [pool entry], in pool order; see "Priority"
  excluded TEXT NOT NULL,          -- [{"repo", "number", "reason"}], open non-draft PRs not in pool
  picks TEXT NOT NULL,             -- [{"repo", "number", "co_reviewer"}]
  skips TEXT NOT NULL              -- [{"repo", "number", "reason"}]
);
CREATE UNIQUE INDEX IF NOT EXISTS dispatch_daily ON dispatch (reviewer, local_date)
  WHERE kind = 'scheduled';

CREATE TABLE IF NOT EXISTS assignment (
  id INTEGER PRIMARY KEY,
  repo TEXT NOT NULL,
  number INTEGER NOT NULL,
  reviewer TEXT NOT NULL COLLATE NOCASE,
  source TEXT NOT NULL CHECK (source IN ('dispatch', 'co', 'human', 'manual')),
  dispatch_id INTEGER REFERENCES dispatch (id),
  partner_id INTEGER REFERENCES assignment (id),  -- links the dispatch and co rows of one pick
  state TEXT NOT NULL CHECK (state IN ('active', 'reviewed', 'ended')),
  created_at TEXT NOT NULL,
  active_since TEXT NOT NULL,      -- creation or GitHub assign event, or the last re-request
  ended_at TEXT,
  end_reason TEXT CHECK (end_reason IN
    ('closed', 'merged', 'draft', 'expired', 'returned', 'unassigned', 'removed', 'partner',
     'given_back')),
  weight REAL                      -- the weight at the dispatch; NULL for human and manual
);
CREATE UNIQUE INDEX IF NOT EXISTS assignment_open ON assignment (repo, number, reviewer)
  WHERE state != 'ended';

CREATE TABLE IF NOT EXISTS audit (
  id INTEGER PRIMARY KEY,
  at TEXT NOT NULL,
  actor TEXT NOT NULL,             -- a login, 'daemon' or 'config'
  kind TEXT NOT NULL CHECK (kind IN ('setting', 'reviewer', 'assignment', 'request')),
  subject TEXT NOT NULL,           -- setting key, reviewer login, assignment id, or owner/name#n
  old TEXT,                        -- JSON
  new TEXT,                        -- JSON
  reason TEXT                      -- for an assignment: the rule and the fact
);
```

`triage_assigner.init` inserts each missing setting and each missing reviewer from
`config/triage.toml`, with an `audit` row (actor `config`). It never overwrites a database value. A
new reviewer row gets the `queue_limit` setting as its limit and the `timezone` of the config. It
refuses a `[defaults]` value that `check_setting` refuses. A reviewer that is not in the config gets
no dispatch, is not a co-reviewer and is not a maintainer; its row stays, and `sync` ends its
assignments (`removed`). `sync` also ends the assignments of a repository that is not in `[[repo]]`
(`removed`), as the overseer no longer reads its PRs.

The web process has no tables of its own. Its sessions are signed cookies, and its rate limits are
in memory.

## Priority

`weight = tier × size × author × concurrency × wait`

`triage_assigner.priority(pr, run, settings, now, rank, cfg)` computes the weight and returns each
factor and its inputs. `run` is the newest `ok` run, and `rank` comes from `triage_assigner.rank`.
Pages compute it when they show it; only a dispatch stores it.

The type and the impact of a PR:

- If the PR has a field tag label with `human` true, that label sets the value
  (`source = 'human'`). If it has both labels of one field, `bug` and `webgpu.true` win. Labels
  compare with case and runs of spaces ignored.
- Else, for the impact of a repository with `impact`, the config sets the value
  (`source = 'config'`). Its tags have no `webgpu` field, so no label and no model sets it.
- Else the classification sets the value (`source = 'model'`).
- If a human label and the classification do not agree, `disagrees` is true.
- If nothing sets the impact (a run with no `webgpu` field, of a repository with no `impact`), the
  impact is null and the tier of a PR that is not of a maintainer is 0. So its weight is 0, and it
  is not in the pool.

| Factor      | Formula                                                                                                                                                                                                     | Settings (default)                                                                                                                                                       |
| ----------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| tier        | `tier_<class>_<type>`; class `maintainer` if `author_class` is `maintainer`, else `webgpu` or `native` from the impact                                                                                      | `tier_maintainer_bug` (6), `tier_maintainer_enhancement` (5), `tier_webgpu_bug` (4), `tier_webgpu_enhancement` (3), `tier_native_bug` (2), `tier_native_enhancement` (1) |
| size        | `1 / (1 + size / size_half)`                                                                                                                                                                                | `size_half` (400)                                                                                                                                                        |
| author      | contributor: `author_floor + (1 - author_floor) × m / (m + author_half)`, `m = author_merged`; maintainer or bot: 1                                                                                         | `author_floor` (0.5), `author_half` (3)                                                                                                                                  |
| concurrency | contributor: `1 / (1 + (r - 1) / concurrency_half)`, `r` = rank of the PR among the author's open non-draft PRs of the repository by `ready_at`, oldest first, from 1, ties by number; maintainer or bot: 1 | `concurrency_half` (2)                                                                                                                                                   |
| wait        | `min(wait_cap, 1 + d / wait_days)`, `d` = days since `ready_at`, a float                                                                                                                                    | `wait_days` (14), `wait_cap` (3)                                                                                                                                         |

A bot PR uses the contributor tiers. `trivial` and `serious_fix` do not change the weight.

A pool entry, in `dispatch.pool` and on pages:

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

The pool, `sync`, the list pages and the daemon read only the open PRs of the repositories of the
config (`store.open_prs`). A PR of another repository is in no list and no dispatch, and gets no
run.

A PR is in the pool if each of these is true, checked in this order:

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
true, and each open PR with `max_failures` failed runs on its current head that `store.is_failure`
counts, and no `ok` run on it.

## Assignment

### Rules

- The queue of a reviewer is the assignments of that reviewer that are not `ended`.
- `active`: waits for a review of the reviewer. It uses one slot.
- `reviewed`: the reviewer submitted a review after `active_since`. It uses no slot. The PR stays
  out of the pool.
- `ended`: see `end_reason`. When an assignment ends as `expired`, `returned`, `unassigned`,
  `removed` or `given_back`, its partner ends as `partner`.
- `free = queue_limit - (count of active assignments)`. It can be below 0.
- Each pick has exactly one reviewer with `write = true`. A pick of a `write = false` reviewer also
  makes a `co` assignment for a write reviewer, which uses one slot of that reviewer.
- A reviewer never gets a PR that they wrote.
- A dispatch never gives a reviewer a PR that they gave back, also not as a co-reviewer.

### Dispatch

`triage_assigner.dispatch(db, cfg, login, kind, actor, now)`, in one `BEGIN IMMEDIATE` transaction,
for the reviewer `login` of the config:

1. `wanted`: `fill` and `scheduled`: `max(0, free)`; `one_more`: 1, also at or over the limit.
2. The pool for the reviewer: the pool less the PRs that the reviewer wrote or gave back, sorted
   by `(repo, number)`. Each other open non-draft PR goes to `excluded` with the first pool rule
   that it fails, else `own PR`, else `given back`. The entry of a PR that a reviewer gave back has
   `given_back`, the sorted logins in lower case.
3. `seed = secrets.randbits(63)`, `rng = random.Random(seed)`.
4. For each entry in pool order: `u = rng.random()`; `key = math.log(u) / weight`, or `-inf` if `u`
   is 0.
5. The candidates: the entries sorted by `key`, highest first; equal keys keep pool order.
6. For each candidate, until there are `wanted` picks:
   - If the reviewer has `write = true`: pick it.
   - Else the co-reviewer is the write reviewer that is not paused, is not the author, is not in
     `given_back`, and has the most free slots, at least 1; ties by login. If there is none, add a
     skip (`no free write reviewer`) and go to the next candidate. Else pick it, and the free slots
     of the co-reviewer go down by 1.
7. Store the `dispatch` row. For each pick, insert an `assignment` with `source = 'dispatch'`, and
   for a co-reviewer an `assignment` with `source = 'co'`, with `partner_id` set on both. Write an
   `audit` row for each.

`write_free` holds the free slots at the start of step 6 of each write reviewer that is not paused,
and of the reviewer of the dispatch if it has `write = true`. `replay(dispatch)` runs steps 4 to 6
on the stored `pool`, `seed` and `write_free`, and must give the stored `picks` and `skips`. It
reads the write access of the reviewer from `write_free`.

These keys (Efraimidis and Spirakis) give weighted sampling without replacement: each single pick
takes a PR with a chance in proportion to its weight among the PRs that are left. Over a dispatch of
several picks, the chance that a dispatch includes a PR is not in proportion to its weight. For
example, weights 1, 2 and 5 with two picks give a PR inclusion chances of about 0.375, 0.70 and
0.92.

### Schedule and buttons

- `scheduled_dispatches(db, cfg, now)`: for each reviewer of the config that is not paused, if the
  local time in its time zone is at or after `dispatch_hour` and it has no scheduled dispatch for
  the local date, run a `scheduled` dispatch. A day that the daemon misses gets no dispatch later.
  `dispatch` makes these checks in its own transaction, and returns None with no change if one
  fails.
- "One more" and "Fill my queue" in the web UI run a `one_more` or a `fill` dispatch for the
  logged-in reviewer, also when paused.

### Manual changes

A maintainer can change any assignment that is `active` and not `human` from the web UI. Each
function runs in one `BEGIN IMMEDIATE` transaction, writes an `audit` row with the login of the
maintainer for each change, and refuses with a message, with no change, if a rule fails. Nothing
writes to GitHub.

- `give_back(db, id, actor, now)`: end the assignment as `given_back`; its partner ends as
  `partner`. The PR goes back to the pool, and no later dispatch gives it to that reviewer.
- `move(db, cfg, id, login, actor, now)`: give the assignment to the reviewer `login`, also over its
  limit. The row keeps its id, source and dispatch; its `active_since`, and that of its partner if
  active, becomes the time of the move. A `co` assignment moves only to a write reviewer. For
  another assignment, a move to a write reviewer ends its co-reviewer as `partner` and clears its
  `partner_id` (the audit row keeps the link), and a move to a reviewer with no write access adds
  one. A move does not keep the PR from the old reviewer in later dispatches.
- `assign(db, cfg, repo, number, login, actor, now)`: give an open non-draft PR of the config with
  no assignment that is not ended to the reviewer `login`, also over its limit
  (`source = 'manual'`). It also assigns a PR that is not in the pool for another reason, and a PR
  that the reviewer gave back.

The target is a reviewer of the config that did not write the PR and has no open assignment of it. A
co-reviewer that `move` or `assign` adds is the one that step 6 of a dispatch picks, less the write
reviewers that hold an assignment of the PR and, for a move, less the old reviewer; if there is
none, the change is refused. A move of an assignment of a repository that is not in `[[repo]]` is
refused; a give back of it is not. A `human` assignment follows the GitHub assignees, so these
functions refuse it: change the assignee on GitHub.

### Sync

`triage_assigner.sync(db, cfg, now)` runs in one `BEGIN IMMEDIATE` transaction. For each assignment
that is not `ended`: if its reviewer is not in `[[reviewer]]` or its repository is not in `[[repo]]`,
end it (`removed`). Else apply these rules in this order; each rule sees the changes of the rules
before it:

1. The PR is closed or merged: end it (`closed` or `merged`).
2. The PR is a draft: end it (`draft`).
3. `active`, and the reviewer has a review after `active_since`: `reviewed`.
4. `reviewed`, and a review request for the reviewer is after the reviewer's newest review:
   `active`, and `active_since` is the time of the request. This never ends another assignment of
   the reviewer. A reviewer over the limit gets no more PRs until under it.
5. `active`, not `human`, `expire_days` above 0, and `active_since` more than `expire_days` days
   ago: end it (`expired`).

If `simulate_no_assignments` is false, also:

6. Each human assignee of an open non-draft PR who is in `[[reviewer]]`, is not the author and has
   no open assignment on it gets one (`source = 'human'`, `active`). `active_since` is the time of
   the assign event, else the time of the sync. The rules above apply to the new row first. If it
   is still `active` and the `free` of that reviewer is below 0, end their active `dispatch`, then
   `co`, assignments as `returned`, lowest current weight first, ties by newest assignment, until
   `free` is 0 or none are left. The `co` of a `manual` assignment is not returned.
7. A `human` assignment whose reviewer is no longer an assignee of the PR ends (`unassigned`).

The bot does not change a `human` assignment in any other way, and does not add a co-reviewer to it.
A `manual` assignment follows rules 1 to 5 as a `dispatch` assignment does; rule 6 does not end it.

Sync changes only assignments that are not `ended`, so it does not undo a give back. A GitHub
review request for the reviewer of a given-back PR does not bring the assignment back: rule 4
applies only to a `reviewed` assignment, and rule 6 reads only the assignees. If that reviewer is
also a GitHub assignee of the PR, rule 6 gives them a `human` assignment at the next sync, as for
any assignee.

Each change writes an `audit` row with actor `daemon` (or the login, for a button) and a `reason`
that names the rule and the fact, for example `rule 3: review at 2026-12-17T10:00:00Z`.

## Web

A Starlette app, with Jinja2 templates (autoescape on), one CSS file and one script,
`static/app.js`, with no library and no build step. Each page loads the script. Public pages show
their content without it. Each POST comes from the script: the saves, the dispatch buttons and the
assignment buttons of maintainer pages, and the "Log out" button. `triage-web --port N` serves the
app with uvicorn on `127.0.0.1`, or on the address of `--host`, and trusts the proxy headers only
from `127.0.0.1`. Deployment is not set up.

Pages do not cut text. Long text wraps. Long or secondary content, such as help text, raw JSON, the
facts of a PR and old audit rows, is in a closed `<details>` whose summary tells what it holds and
how much.

### Access

- Login is a GitHub OAuth App with no scopes, with `state` and PKCE (`S256`). The redirect URI is
  `<base_url>/auth/callback`. The callback gets the user token, reads `GET /user` for the login,
  and drops the token. Nothing stores it.
- A login in `[[reviewer]]` is a maintainer, checked at each request. Any other user, or no user,
  gets the public view, and a 404 on a maintainer route. The process reads `[[reviewer]]` at
  start, so a change of the list needs a restart of the web process.
- The session is a cookie signed with `TRIAGE_SESSION_SECRET` (Starlette `SessionMiddleware`),
  `HttpOnly; SameSite=Lax`, and `Secure` if the base URL starts with `https://`. It ends
  `session_hours` after the login, also if it is in use. It holds the login, the login time, the
  CSRF token, and during login the state and the PKCE verifier.
- Dev login, for local development: `triage-web --dev-login LOGIN`. Only this flag turns it on; no
  variable and no config key does. `LOGIN` must be in `[[reviewer]]`, else the process does not
  start. Each request is logged in as `LOGIN`. The process needs no OAuth App, no
  `TRIAGE_OAUTH_CLIENT_SECRET` and no `TRIAGE_SESSION_SECRET`: it makes a random session key at
  start. `/login` and `/auth/callback` give 404. Each request that reaches the port is a
  maintainer, also from another host. The session holds only the CSRF token, and the cookie is not
  `Secure`, so it works over http. The pages have no "Log out" button. The CSRF check, the headers
  and the route access stay the same.
- Each POST needs the CSRF token of the session in an `X-CSRF-Token` header, and a body of type
  `application/json` that is a JSON object of text values, of at most 16 KiB. Else the answer is
  403 `{"errors": {"request": "Load the page again."}}`. A page has the token in
  `<meta name="csrf">`. No other site can send this type or this header without a CORS preflight,
  which the app does not answer.
- The handler of each POST answers JSON: `{"ok": true, ...}`, or 422
  `{"errors": {"<field>": "<message>"}}` from the validation. A 404 or 429 of the route check is
  the HTML error page.
- All model text is hostile: the model read attacker-controlled PR text. It is escaped and shown as
  plain text, never as markdown, and never as a link, with one exception: an issue or PR that the
  output or a tool result names gets a link if the repository is one of the config and the number
  is a positive integer. The link goes to its PR page if the `pr` table has the row, else to
  `https://github.com/<owner>/<name>/issues/<number>`, which GitHub sends on to the PR if it is
  one. The link holds only the slug of the config and the integer.
- A number in a path above 10^18 - 1 gives 404. A path with a trailing slash gives 404.
- Each dynamic page has `Cache-Control: no-store`. Each response has these headers:

```
Content-Security-Policy: default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; connect-src 'self'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'
X-Content-Type-Options: nosniff
Referrer-Policy: same-origin
```

### Views

The public view of a PR holds only GitHub facts (title, author and draft flag) and fixed values: the
type and the impact with their sources, the labels, and the weight with its factors and inputs. The
labels are the free tags of the run and the path labels (`by_path`) that are in the config, less
`dropped`, each with a fixed origin: `path`, `model` or `both`. A dropped label and its reason are
not public. A draft, a PR with no `ok` run, or a PR with an injection verdict gets the facts only.
No model free text (reasons, findings, quotes, summary, transcript), no confidence, no security
field, no run, no queue and no dispatch. Free text can reveal a security problem.

A label shows as a chip in the color of the label on GitHub, from the `label` table, where the
names compare by `config.label_key` (case and runs of spaces ignored). The page puts
the 6 hex digits in `data-color`, and the script sets them as a CSS custom property
(`style.setProperty`, which the CSP allows), with dark or light text by the lightness of the
color. Without the script or a color, the chip is neutral. A word in the chip, not the color, gives
the origin.

| Route                                     | Who        | Content                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| ----------------------------------------- | ---------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `GET /`                                   | all        | Public: the time of the `refresh` row of each repository of the config, marked stale if there is none or it is older than 3 × `poll_minutes`; the open non-draft PRs with an `ok` run and no injection, highest weight first, each with its public view; then "Not classified": each other open PR, newest `ready_at` first, with its title, author, draft flag and the fixed text "Not classified"; the formula and the current settings in a closed block. Maintainer: also the reviewer of each assignment that is not ended, with its state if not `active`; in "Not classified", the reason instead of the fixed text, and the pending request or the "Triage now" button (`running`, `draft`, `injection verdict`, `waiting for a first run`, `waiting for a retry`, or the `run_state` reason), with a link to the run that it names and the first line of its error. |
| `GET /pr/{owner}/{name}/{number}`         | all        | Public: the public view. Maintainer, in this order: the facts of the PR in one line, the assignments that are not ended with their buttons, the ended assignments and the audit rows in a closed block, the output of the newest `ok` run as on the run page, the priority, the labels, `run_state`, the pending request or the "Triage now" button (an open PR with no `running` run), the pool rule that fails and a row for each run with a link to its page, and closed blocks of all facts and of the help.                                                                                                                                                                                                                                                                                                                                                             |
| `POST /pr/{owner}/{name}/{number}/assign` | maintainer | `triage_assigner.assign` of the PR to the `reviewer` of the body. Answers `{"ok": true, "assignment": <id>}`, or 422 with the error as `errors.assignment`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `POST /pr/{owner}/{name}/{number}/triage` | maintainer | `triage_assigner.request_run`: a `request` row and an `audit` row (kind `request`) for an open PR of the config with no `running` run and no request. Answers `{"ok": true}`, or 422 with the error as `errors.run`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `GET /runs`                               | maintainer | The newest 500 runs: the PR with its title, the state, the trigger, the model and effort, the start, the wall time, the cost, the tokens of all attempts (input and output), and the error.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `GET /run/{id}`                           | maintainer | See "Run page".                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| `GET /queue`                              | maintainer | Own queue as slots, own last and next dispatch, the two dispatch buttons, and each assignment with the author, size and wait of its PR, the type and the summary of the newest `ok` run, and its buttons.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `POST /queue/one-more`                    | maintainer | A `one_more` dispatch for oneself. Answers `{"ok": true, "dispatch": <id>, "picks": [{"repo", "number", "co_reviewer"}]}`, or 422 with the error as `errors.dispatch`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| `POST /queue/fill`                        | maintainer | A `fill` dispatch for oneself. Answers as `/queue/one-more`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `POST /assignment/{id}/give-back`         | maintainer | `triage_assigner.give_back` of the assignment. Answers `{"ok": true}`, or 422 with the error as `errors.assignment`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `POST /assignment/{id}/move`              | maintainer | `triage_assigner.move` of the assignment to the `reviewer` of the body. Answers as `give-back`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| `GET /queues`                             | maintainer | The system state: the pool size, the open PRs that wait for a run by trigger, the runs in progress. The Claude subscription. Each reviewer: slots, marks and dispatches (see below).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `GET /me`, `POST /me`                     | maintainer | Own `queue_limit` (0 to 50), `timezone` (an IANA name) and `paused` (`"0"` or `"1"`). A POST answers `{"ok": true}`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `GET /settings`, `POST /settings`         | maintainer | Each setting. A POST answers `{"ok": true, "changed": [<key>, ...]}`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `GET /audit`                              | maintainer | The newest 500 audit rows. An assignment row shows its PR and reviewer.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `GET /dispatches`, `GET /dispatches/{id}` | maintainer | The newest 500 dispatches. Each dispatch: the pool with each factor and key, the excluded PRs, the seed, the free slots, the picks, the skips, and whether `replay` gives the picks.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `GET /security`                           | maintainer | Open PRs whose newest `ok` run has `security.verdict` true, with the reason.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `GET /needs-look`                         | maintainer | The "needs a human look" list, with the quote or the last error.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `GET /disagreements`                      | maintainer | Open PRs where a human label and the classification do not agree.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `GET /login`, `GET /auth/callback`        | all        | The OAuth flow.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| `POST /logout`                            | all        | Clears the session. Answers `{"ok": true}`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `GET /static/style.css`                   | all        | The CSS.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| `GET /static/app.js`                      | all        | The script of each page.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |

A maintainer sees the labels in one table: each label of the run (`by_path` and `by_model`), then
each other label of the PR on GitHub. Each row has the label, its origin (`path`, `model`, `both`,
or `human` or `not human` for a label only on GitHub), its status (`new`, `virtual`, `skipped`,
`dropped by model`, and `on GitHub`, with the `human` flag for a label of the run) and the model's
reason of a free tag or of a dropped path label. A dropped label has a struck-through chip. The
closed "How this works" block of the page tells what the words mean. The run page shows the same
table with the labels of the run only.

The PR page shows the five factors as tiles that multiply to the weight, each with its value, a bar
in its range with a mark at 1, and the input that made it. The list of PRs shows each weight with a
bar and a small bar for each factor.

Each reviewer shows its marks (paused, no write access, time zone), its last dispatch, its next
scheduled dispatch, and its slots. The slots show each `active` assignment by kind (`dispatch`,
`co`, `human`, or re-review), the free slots, and, after the limit mark, the `active` assignments
over the limit. A re-review is an `active` assignment with an audit row from state `reviewed` to
`active`: only sync rule 4 makes that change. `reviewed` assignments use no slot and show on a
separate line. The next scheduled dispatch follows `scheduled_dispatches`: none if paused, due now
if the local time is at or after `dispatch_hour` and the reviewer has no scheduled dispatch for the
local date, else at `dispatch_hour` of today or tomorrow.

The Claude subscription block of `/queues` shows the last good read of the `usage` table (see
"Processes"): each window as a tile with its used percent and a bar, its length, its reset time and
its pace summary; the cost used of the limit; the plan; and the age of the read (`age`). A read over
30 minutes old (`store.USAGE_STALE_MINUTES`) is marked stale. With no row, the block says that
`poll` and the daemon read it with the CodexBar CLI. The block shows the state of the usage limits
(see "Runs"): "Runs held" with each window that holds the runs, its used percent, its limit and its reset time;
"Runs go on" if no window holds them; or "Limiter off" with no row or a stale row. The header of
each maintainer page shows the used percent of the first two windows, such as "Session 7% · Weekly
74%", as a link to the block. While the runs are held, the header adds the last reset time of the
windows that hold them, such as "runs held until 2026-12-20 08:50 UTC". A window with no label shows
as "Unnamed window". The values are text and numbers of a local tool: they are escaped, and none is
a link. Public pages do not show them.

The Jinja filter `when` makes each time: a `<time>` element with the UTC time in `datetime`. Its
text is `YYYY-MM-DD HH:MM` and the zone abbreviation, in the time zone of the logged-in maintainer
(`reviewer.timezone`, set on `/me`), or in UTC for each other user. The script then shows each
`<time>` in the time zone of the browser, with the short zone name of the browser, such as EST or
GMT+9. A `<time class="ago">`, such as the read time of a PR list on `/`, keeps its text, such as "5
min ago", and shows the time as its title. The clock and the next scheduled dispatch of a reviewer
on `/queues` and `/queue` are plain text in the time zone of that reviewer, with its name and
abbreviation. Values shown raw, such as the facts of a PR, the inputs of a priority entry and JSON,
stay as stored, in UTC.

The filters `days` and `age` show a time span, such as the wait of a PR, as minutes under 1 hour,
as hours under 2 days, else as days. They round the span to the unit before they choose the unit,
so 59.7 minutes is "1 h". A span under 30 s is "less than 1 min". `age` counts from a stored time
to now.

A setting change is valid only if the value is a finite number, each tier weight is at least 0,
`queue_limit` is an integer from 0 to 50, `dispatch_hour` is an integer from 0 to 23, `expire_days`
is an integer from 0 to 3650, `max_session_percent` and `max_weekly_percent` are integers from 1 to
100, each other setting is above 0, and `author_floor` is at most 1. `triage_assigner.limit` gives
these limits, and the fields of the form take their `min`, `max` and `step` from it. A change of
`queue_limit` does not change the limit of a reviewer who has a row. A POST takes a number as text
of at most 9 digits before and after the point.

The run page shows a run for a reader who wants to know what the model saw and did:

- A header: the PR, the previous and the next run of the PR, the state, the trigger, the model and
  effort, the times, the error, the cost, the wall time and the time in the CLI, the tokens of all
  attempts (input, output, cache write, cache read) and the part of the input that the cache gave,
  and the tool calls. The commits, the prompt SHA, the trees, the docs and the cuts are in a closed
  block.
- The output of an `ok` run: the summary, a row for each verdict with its confidence and reason,
  the findings (a finding links to its file in the input), the related items, and the labels of
  the run. The output and labels JSON are closed blocks.
- The input: the system prompt and the schema as closed blocks, then the user message split at each
  section header, with a table of contents. Each section is a `<details>` with its size and a copy
  button in its summary, then its header line in small text. A section of over 12 lines or 1,500
  characters starts closed. A file section keeps its lines and scrolls to the side; other sections
  wrap.
- Each attempt: its errors first, its cost, time and tokens, the raw output of the CLI as a closed
  block, and the transcript as turns. A tool use shows its arguments, the result of the same id
  (closed if over 12 lines or 1,500 characters), and from the MCP trace the size and the issues and
  PRs it gave. The first MCP call of the same tool whose arguments hold each key and value of the
  input of the tool use pairs with it. An input that is not a JSON object, such as a cut input,
  pairs with no call. The calls that pair with no tool use show in a list after the transcript,
  each with its server error.

The script adds to the run page a find box over the user message, which marks each match with the
CSS Highlight API and goes to the next or previous one; buttons that open or close all sections;
and a copy button on each block, which copies the text of the page with `navigator.clipboard`, or
selects it where the browser has no clipboard API (a page over http that is not on localhost). The
table of contents starts closed on a narrow screen. The copied text is the text of the page, so a
hidden character is the `\u{...}` text of `plain`.

The script adds a filter box before each long table: the PRs of `/`, `/runs`, `/audit`,
`/dispatches`, the pool and the excluded PRs of a dispatch, `/needs-look`, `/security` and
`/disagreements`. Each table has a `data-filter` attribute that names its rows. The box hides each
row whose text does not hold each word of the box, case ignored, and shows the count of the rows
shown. If the rows have a `data-state` attribute, as the runs of `/runs` do, a select next to the
box also hides each row of another state. The "/" key puts the focus in the first filter or find box
of the page. Each column header of a table with a filter box is a button that sorts the rows by that
column, ascending, then descending. The key of a cell is its `data-sort` attribute (the weight on
`/`, the key and the weight of a dispatch), else the `datetime` of its `<time>`, else its text; two
keys that are numbers compare as numbers.

On `/me`, a button sets the time zone to the zone of the browser, if it is a name of the list and
not the current zone. On a dispatch page, the free slots and the settings at the dispatch are `key:
value` lines. On a narrow screen, each `cards` table shows each row as a card, and a `key: value`
list puts each value under its key.

The nav shows "PRs", and for a maintainer also a link to each other maintainer page. The items wrap
on a narrow screen. The login of a maintainer links to `/me`.

Some regions of maintainer pages are live: the system state, the Claude subscription and the boards
of `/queues`, the board, the free slots and the assignments of `/queue`, the run state and the runs
of a PR page, and the factor examples of `/settings`. Each has a `data-live` attribute with a name.
Every 30 s while the tab is visible, the script fetches the URL of the page again, parses it with
`DOMParser` (which runs no script), and puts each region of the new page in place of the region of
the same name. One fetch runs at a time. It does not replace a region that has the focus, an open
`<details>` or selected text. A mark after the `<h1>` shows the time of the last update. An answer
that is not 2xx, no answer, or a page that lacks a region (for example a PR page after the session
ended) stops the updates, and the mark says "not live". The fetch goes through the same route and
access as the page, so it gets only what the page shows to that user. Public pages have no live
region, so only maintainer pages poll, and maintainers have no rate limit. The other parts of a PR
page, such as the labels, the priority and the assignments, change only on a reload. A live region
holds no filtered list: a swap would drop the filter box.

`/settings` is one form for all settings. Under the settings of each factor, an example line shows
the factor at a few inputs, such as "10 lines → ×0.98 · 100 → ×0.83", from
`triage_assigner.priority` with the current settings. A POST changes all of the settings in its body
in one transaction (`triage_assigner.set_settings`), or none if one is not valid. Each changed
setting writes an `audit` row; an unchanged one writes none. `/me` works the same way: its time zone
is a list of the IANA names, grouped by region. `triage_assigner.set_reviewer` changes only the
fields in the body: it reads the row, changes it and writes the `audit` row in one transaction, so
two saves of different fields at the same time both hold.

Each field of the two forms saves by itself. A field saves when it changes: a text field when the
user presses Enter or leaves it, a checkbox or a select at once. The script sends a POST of that one
field. Next to the field it shows "Saving…", then "Saved", which fades out in 2 s, or the error text
of the 422 answer under the field, and keeps the entered value. Each other answer, such as a 403 or
the HTML page of a 404 or a 429, or no answer, shows a fixed "Not saved" text, and the next Enter or
change sends the value again. A field sends one save at a time, and does not send again a value that
the server refused; a newer value saves after the save in flight. A POST has `keepalive`, so a save
when the field loses the focus also ends if the user follows a link. After a save, the script
updates the live regions of the page.

The dispatch buttons of `/queue` send a POST. The script then shows the picks below the buttons,
each with a link to its PR, and a link to the dispatch page, or the error text of the 422 answer.
Then it updates the live regions of the page.

Each `active` assignment on `/queue` and on a PR page has the assignment buttons (see "Manual
changes") in a closed "Give back or move" block that opens in place: "Give back", and a list of the other
reviewers with "Move". A `human` assignment has a
text that sends the user to GitHub instead. A PR page with an open non-draft PR and no assignment
that is not ended has "Assign to", a list of the reviewers with the logged-in maintainer chosen.
Any maintainer can change any assignment. "Give back" asks for a second click within 3 s. After a
2xx answer the page loads again; else the error text shows next to the buttons. The script listens
for these clicks on the document, so the buttons of a new live region also work. `/queues` has no
buttons: each slot links to its PR page.

The script puts server text into the page only with `textContent`. Each page is HTML with
`Cache-Control: no-store`, also the error pages; the answers of a POST are JSON, also with
`no-store`.

### Rate limits

Fixed windows, in memory, by client IP. An IPv6 client counts by its /64 prefix. Over a limit, the
answer is 429. Static files and unknown paths do not count.

| Limit                                                      | Config key (default)            |
| ---------------------------------------------------------- | ------------------------------- |
| `GET /login` and `GET /auth/callback` per IP per minute    | `login_per_ip_per_minute` (10)  |
| Other requests with no maintainer login, per IP per minute | `public_per_ip_per_minute` (60) |

## Config

`config/triage.toml`. `[[reviewer]]` is the list of maintainers. `[[doc]]` (a `repo` and a `ref`, or
`pdfs`), `[[repo.path_label]]` (`label`, `paths`), `[[repo.pin]]` (`name`, `slug`, `package`,
`tag`), `test_paths`, `generated_paths` and `bots` are in the file too. The other keys:

```toml
model = "claude-sonnet-5-5"
effort = "xhigh" # lower levels read little code: a run ends after 0 to 8 tool calls
max_output_tokens = 64000 # CLAUDE_CODE_MAX_OUTPUT_TOKENS of the CLI
max_thinking_tokens = 32000 # MAX_THINKING_TOKENS of the CLI
readable = ["gfx-rs/wgpu", "gfx-rs/wgpu-native"] # default: the slugs of [[repo]]
poll_minutes = 10
retriage_hours = 24
max_runs_per_hour = 10
max_runs_per_day = 60
max_failures = 3
max_concurrent_runs = 2 # 1 to 8
simulate_no_assignments = true

[defaults] # start values of the settings; each key is needed
queue_limit = 3
dispatch_hour = 3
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
max_session_percent = 80 # no run starts at or over this use of the session window
max_weekly_percent = 90

[[reviewer]]
login = "inner-daemons"
write = false # each pick needs a write co-reviewer; default true
timezone = "America/New_York" # default; a start value

[web]
base_url = "https://triage.example.org" # TRIAGE_BASE_URL replaces it
github_client_id = "..." # TRIAGE_OAUTH_CLIENT_ID replaces it
session_hours = 12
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

[[repo]]
slug = "gfx-rs/wgpu-native"
guidance = "gfx-rs-wgpu-native.md"
impact = "native" # each PR is native; no `webgpu` field. Default: the model decides
```

The config also refuses: a `max_concurrent_runs` that is not an integer from 1 to 8, a
`max_output_tokens` or `max_thinking_tokens` that is not a positive integer, an `impact`
other than `native`, a field of the repository that is not on exactly one tag, a tag with a field
that the repository does not have, a pin named `base`, `head` or like another pin, two reviewers
with one login, an unknown time zone, a doc that does not have exactly one source (`repo` with
`ref`, or `pdfs`), a doc `repo` that is not `owner/name`, a PDF URL that is not https, two PDFs of
a doc with the same file name, two docs with one name, a `[defaults]` that does not have exactly
the keys of `config.SETTINGS`, a config with no `[web]`, and the label clashes of "Labels".

The environment:

| Variable                                           | Process  | Content                                                                                                     |
| -------------------------------------------------- | -------- | ----------------------------------------------------------------------------------------------------------- |
| `GH_TOKEN` or `GITHUB_TOKEN`, else `gh auth token` | overseer | The token of the reads and of `add_labels`.                                                                 |
| `GH_READ_TOKEN`                                    | overseer | The token of the MCP server, with public read access only. Without it, the MCP server gets the write token. |
| `TRIAGE_OAUTH_CLIENT_SECRET`                       | web      | The secret of the OAuth App. Needed.                                                                        |
| `TRIAGE_SESSION_SECRET`                            | web      | The key of the session cookie, at least 32 characters. Needed.                                              |
| `TRIAGE_BASE_URL`                                  | web      | Replaces `web.base_url`, for example for a local web UI.                                                    |
| `TRIAGE_OAUTH_CLIENT_ID`                           | web      | Replaces `web.github_client_id`.                                                                            |

## Tuning

Why did this PR get this classification? The PR page lists its runs. `GET /run/{id}` has the exact
prompt and input, the raw output, the transcript of the model and each tool call. To change it,
edit the tag description in `config/triage.toml`, the field rules in `config/prompt.md`, or the
guidance.

Why does this PR have this weight? The PR page shows each factor, its inputs and its settings, and
whether a human label set the type or the impact. To change it, edit the settings at
`GET /settings`. The audit log keeps each old value.

Why did this reviewer get this PR? `GET /dispatches/{id}` shows the whole pool with each weight and
key, the excluded PRs, the seed, the free slots and each skip. The audit log shows each change of an
assignment and the rule that made it.

Why is this PR not in the pool, or why has it no run? The PR page shows `run_state` and the pool
rule that fails. The daemon logs each budget stop.

## Not built

- The GitHub assignee write. When writes are on, the bot will set the assignee field. Today the one
  write is `add_labels` behind `--apply`.
- Routing rules: which reviewer gets which kind of PR. They are not decided.
- Deployment. The web UI will run behind TLS on the operator's host.
- A message to a reviewer when a dispatch gives them a PR.
- A view of reviewed PRs with no activity.
