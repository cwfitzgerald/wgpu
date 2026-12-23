# agent-triage

An LLM classifies the PRs of `gfx-rs/wgpu` and `gfx-rs/wgpu-native`. A fixed formula turns the
classification and each PR's facts into a priority weight. A weighted random dispatch gives PRs to
reviewers. The two repositories share the reviewers, the pool and the dispatches.

The model reads the PR with read-only tools and returns tags, short reasons and findings, which are
a code review. Most of its output is public. It cannot run code, write a file, write to GitHub,
assign a reviewer or set a priority.

Nothing writes to GitHub without `--apply`. Each classification, weight factor and dispatch is
stored with its inputs, so a maintainer can see why a result happened.

This file is the contract between the code (`packages/`), the prompt and guidance (`config/`) and
the config (`config/triage.toml`). Keep them in step with it. `README.md` lists what a maintainer can
change and the environment variables.

## Layout

The folder `agent-triage/` of the wgpu repository is a uv workspace.

| Path                      | Content                                                                                                      |
| ------------------------- | ------------------------------------------------------------------------------------------------------------ |
| `config/triage.toml`      | The config (see "Config").                                                                                   |
| `config/prompt.md`        | The fixed part of the system prompt.                                                                         |
| `config/prompt-webgpu.md` | The `webgpu` rule of the system prompt, for a repository with no `impact`.                                   |
| `config/guidance/*.md`    | Per-repository text in the system prompt.                                                                    |
| `packages/mcp`            | `triage_mcp`: the MCP stdio server of the model's tools and its reads. No database, write or fetch. No deps. |
| `packages/core`           | `triage_core`: the config (`config.py`) and the store (`store.py`). No network, token or model. No deps.     |
| `packages/overseer`       | `triage_overseer`: all GitHub and model access, the CLI and the daemon. Holds the two GitHub writes.         |
| `packages/assigner`       | `triage_assigner`: priority, pool, dispatches and assignments. Database only: no network, token or model.    |
| `packages/web`            | `triage_web`: the web UI. Reads the PR facts through `triage_overseer`. No GitHub write, no model.           |
| `packages/*/tests`        | Tests with fakes. No network, GitHub or model.                                                               |
| `var/`                    | Not in git: `triage.sqlite`, `docs/`, `git/` (mirrors), `lock`.                                              |

`triage_overseer` depends on `triage_core`, `triage_mcp`, `triage_assigner` (the daemon only) and
`agent_docs`, the package in `../agent-docs` that fetches the docs.

## Threat model

Anyone can open a PR. All PR text, code, commit messages, check names, CI logs, issue text and
comments are hostile input. They can try to steer the model and to run code on the machine. Docs
are less hostile, but the model treats them as data too.

So the design assumes the model is steered. The model only reads, through fixed tools. The overseer
validates its output against fixed enums and caps. The moats below hold even if the model does
exactly what the PR author wants.

### What the model sees

1. The system prompt: `config/prompt.md`; then `config/prompt-webgpu.md` for a repository with no
   `impact`; then `## Labels` with each free tag and its description; then
   `## Classification labels` with each field tag, its field value and its description; then
   `## Repository guidance` and the guidance file.
2. The user message (see "Input").
3. The results of its tool calls (see "Tools").

Nothing else: not the reviewers, the weights, the queues, other runs, a token or the environment.
`triage --dry-run` prints the exact system prompt and user message, and runs no model.

### What the model can change

- Labels, only from the config's fixed list. An injection verdict withholds all model labels.
- Which of the PR's path labels go on: the model can drop each one. A drop never removes a label
  from GitHub. An injection verdict withholds all drops.
- The `type` and `webgpu` fields, which select the priority category. A steered model can choose the
  category that gives its PR the best chance, such as one with few PRs. The maintainer category
  comes from the author, a fact, so a steered model cannot put a contributor PR in it. A repository
  with `impact` has no `webgpu` field.
- The injection verdict, which takes the PR out of the pool until a maintainer dismisses it
  ("Manual changes").
- The texts of its output. Most are public ("Public view").

### Why the MCP server is safe

The tools run in their own process, `python -I -m triage_mcp.server`, which `claude` starts over
stdio. The model picks only the arguments of fixed reads: git objects of mirrors that the overseer
fetched, the files of the doc store, fixed GraphQL queries on the `readable` repositories, and
the CI logs of the checks of the PR head. It cannot choose a host, a URL, a commit outside the PR's
mirror, a path outside the doc store or a query. GraphQL goes only through `ReadClient`, which refuses a mutation;
the server's token should be read-only. The server has no access to `triage.sqlite`, no write and no
shell. `triage_mcp` imports nothing from the other packages. Each call is a line of the trace, which
the run stores.

## Safety moats

Each row has a test. When two packages have a test file of the same name, the package is in
parentheses.

| Moat                                                                                                                        | Where                                                          | Test                                                                                                                                                                                                                                                                                                                                          |
| --------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| No PR code runs: bare mirrors, object reads only, no checkout                                                               | `triage_mcp.git`, `triage_overseer.git`                        | (overseer) `test_moats::test_git_has_no_command_that_makes_a_working_tree`                                                                                                                                                                                                                                                                    |
| git runs no hook or program, reads no machine config, gets a fresh env ("Not in the table")                                 | `triage_mcp.git.SAFE`, `DIFF_ARGS`, `_env`                     | (mcp) `test_moats::test_git_ignores_config_and_programs_from_the_environment`                                                                                                                                                                                                                                                                 |
| Crates only from crates.io, with the checksum of the base branch's `Cargo.lock` ("Not in the table")                        | `triage_overseer.crates`                                       | `test_crates::test_a_crate_that_does_not_match_the_lock_file_is_not_in_the_tree`                                                                                                                                                                                                                                                              |
| Size caps ("Tools", "Model process", "Doc store")                                                                           | `triage_mcp`, `triage_overseer.claude`, `agent_docs.fetch`     | (mcp) `test_moats::test_a_large_file_is_binary_to_diff_and_too_large_to_read`, `test_server::test_search_snippets_are_capped`, (mcp) `test_github::test_job_log_follows_no_redirect_and_stops_at_the_limit`, (agent-docs) `test_fetch::test_download`, `test_fetch::test_tarball_size_limit`, `test_claude::test_transcript_caps`        |
| Model jail ("Model process")                                                                                                | `triage_overseer.claude`                                       | `test_claude::test_run_isolates_the_process`, `test_claude::test_check_refuses`, (overseer) `test_moats::test_claude_allows_exactly_the_tools_of_the_server`                                                                                                                                                                                  |
| Fixed reads: arguments only, trees not commits, literal pathspecs, scoped GraphQL ("Tools")                                 | `triage_mcp.server`                                            | `test_server::test_git_tools`, `test_diff_file`, `test_github_tools`, `test_scoped_query`                                                                                                                                                                                                                                                     |
| Read-only client and `python -I` ("Why the MCP server is safe")                                                             | `triage_mcp.github`, `triage_overseer.claude`                  | (mcp) `test_moats::test_the_read_client_refuses_mutations`, (overseer) `test_moats::test_the_server_config_is_isolated`                                                                                                                                                                                                                       |
| `triage_mcp.server` loads no module outside `triage_mcp`                                                                    | `packages/mcp`                                                 | (mcp) `test_moats::test_the_server_loads_only_triage_mcp`                                                                                                                                                                                                                                                                                     |
| Token split ("Model process")                                                                                               | `triage_overseer.cli`, `triage_overseer.claude`                | `test_claude::test_run_isolates_the_process`                                                                                                                                                                                                                                                                                                  |
| The app token of the tools can only read, and that of the overseer writes only with `--apply` ("GitHub tokens")             | `triage_overseer.github_app`                                   | (overseer) `test_github_app::test_only_apply_gets_a_token_that_can_write`                                                                                                                                                                                                                                                                     |
| Only a section header starts with the marker ("Input")                                                                      | `triage_overseer.document.message`                             | `test_document::test_only_section_headers_start_with_the_marker`                                                                                                                                                                                                                                                                              |
| A doc read stays in the directory of its doc ("Doc store")                                                                  | `triage_mcp.docs`                                              | (mcp) `test_docs::test_a_read_stays_in_the_directory_of_the_doc`, `test_server::test_doc_tools`                                                                                                                                                                                                                                               |
| Path caps of `diff.omitted`, `shared` and threads ("Input")                                                                 | `triage_overseer.document`                                     | `test_document::test_build_shape`, `test_overlapping`, `test_conversation_classes_limits_and_threads`                                                                                                                                                                                                                                         |
| Labels only from the config enum; injection withholds labels and drops ("Labels")                                           | `triage_overseer.output`, `triage_overseer.triage`             | `test_output::test_schema_enums`, `test_triage::test_injection_withholds_model_labels_and_no_apply_writes_nothing`, `test_triage::test_the_model_can_drop_path_labels`                                                                                                                                                                        |
| Only a maintainer dismisses an injection verdict, for one run ("Manual changes") | `triage_assigner.dismiss_injection`, `triage_web.app` | (assigner) `test_manual::test_dismiss_injection`, (web) `test_dismiss_injection` |
| Virtual labels never reach GitHub ("Labels")                                                                                | `triage_overseer.triage`                                       | `test_triage::test_virtual_labels_are_never_applied`                                                                                                                                                                                                                                                                                          |
| Write allowlist of `send_labels` ("Labels")                                                                                 | `triage_overseer.triage.send_labels`                           | `test_triage::test_send_labels_sends_only_labels_of_the_config`                                                                                                                                                                                                                                                                               |
| The config refuses forbidden labels and label clashes ("Labels")                                                            | `triage_core.config`                                           | `test_config::test_refuses_forbidden_labels`, `test_config::test_refuses_label_clashes`                                                                                                                                                                                                                                                       |
| Two writes, `add_labels` and `describe_label`, only with `--apply` ("Processes")                                            | `triage_overseer.github`, `triage_overseer.triage`, `cli`      | (overseer) `test_github::test_add_labels`, `test_describe_label_sets_only_the_description`, `test_cli::test_labels_sets_descriptions_only_with_apply`, `test_triage::test_injection_withholds_model_labels_and_no_apply_writes_nothing`                                                                                                                                                                                                                   |
| `--apply` refuses a reviewer's token ("Processes")                                                                          | `triage_overseer.cli`                                          | `test_cli::test_apply_refuses_the_token_of_a_reviewer`                                                                                                                                                                                                                                                                                        |
| Run budget and `max_concurrent_runs` ("Runs")                                                                               | `triage_overseer.daemon`                                       | `test_daemon::test_budget_stops_retry_and_head_runs`, `test_daemon::test_first_runs_have_no_budget_and_max_runs_stops`, `test_daemon::test_a_pr_that_breaks_the_cli_waits_after_max_failures`, `test_daemon::test_the_budget_counts_runs_in_flight`, `test_daemon::test_runs_are_made_with_max_concurrent_runs_at_once`                       |
| Usage limits ("Runs")                                                                                                       | `triage_core.store.usage_holds`, `triage_overseer.daemon`      | `test_daemon::test_usage_limits_hold_each_run`, `test_daemon::test_no_usage_read_holds_no_run`, `test_daemon::test_the_daemon_reads_the_usage_again_between_runs`, `test_cli::test_triage`                                                                                                                                                    |
| The web process gets a token that can only read, and starts no run: it loads no code that does ("GitHub tokens")            | `triage_web.app`                                               | (web) `test_moats::test_web_imports_no_model`, `test_moats::test_the_web_token_can_only_read`, `test_web::test_run_request`                                                                                                                                                                                                                   |
| Public pages show only the public view ("Public view")                                | `triage_web.views.public_pr`                                   | `test_web::test_public_pages_hold_only_the_public_view`, `test_web::test_public_pr_is_an_allowlist`                                                                                                                                                                                                                                                  |
| Two PRs that differ only in the security verdict or the no-classification reason give the same public pages ("Public view") | `triage_web.views.public_pr`                                   | `test_web::test_security_flag_is_invisible_on_public_pages`, `test_web::test_reason_is_invisible_on_public_pages`                                                                                                                                                                                                                             |
| Maintainer routes give 404 to others; the account ID checked at each request ("Access")                                     | `triage_web.app.guard`                                         | `test_web::test_maintainer_routes_refuse_others`, `test_web::test_removed_maintainer_loses_access`, `test_web::test_a_maintainer_is_an_account_id`                                                                                                                                                                                            |
| Escaping, CSP and script rules; links hold only a config slug and an integer ("Access")                                     | `triage_web.app`, `static/app.js`                              | `test_web::test_model_text_is_escaped`, `test_web::test_run_page`, `test_web::test_model_output_links_only_config_repos`, `test_web::test_headers`, (web) `test_moats::test_scripts_come_only_from_the_static_file`                                                                                                                           |
| CSRF token header and JSON body on each POST ("Access")                                                                     | `triage_web.app`                                               | `test_web::test_post_without_csrf_fails`                                                                                                                                                                                                                                                                                                      |
| The `usage` row holds no account data ("Processes")                                                                         | `triage_overseer.usage.parse`                                  | (overseer) `test_usage::test_update_stores_the_read_without_the_account`                                                                                                                                                                                                                                                                      |
| Only `--dev-login` turns dev login on, with a login of `[[reviewer]]` ("Access")                                            | `triage_web.app.main`, `create_app`                            | (web) `test_moats::test_no_variable_turns_dev_login_on`, `test_web::test_dev_login_startup_refusals`                                                                                                                                                                                                                                          |
| Dispatches are replayable ("Dispatch")                                                                                      | `triage_assigner.dispatch`                                     | `test_dispatch::test_replay_gives_the_same_picks`, `test_replay_uses_the_stored_shares`                                                                                                                                                                                                                                                       |

### Not in the table

- The model cannot choose the host or URL of a request. Doc URLs come from the list of `agent-docs`,
  and only the daemon and `triage-overseer docs` fetch them. The model never makes the overseer
  download or parse anything. A PDF URL must be a source that the operator trusts: pdfplumber parses
  it in a child process of the overseer.
- A pin comes from `Cargo.lock` of the base branch, not of the PR head, so only a user with push
  access to the upstream repository can change it. Its source must be crates.io or the pin's git
  repository, and its version or commit id must match a strict pattern.
- The crates of `deps` also come from `Cargo.lock` of the base branch. The overseer takes only
  crates.io crates, checks each download against the checksum of `Cargo.lock`, and writes the files
  into a bare git repository. Nothing builds a crate or runs its code.
- `read_ci_log` and `grep_ci_log` read only the jobs of the checks that the overseer read for the PR
  head, by check name. GitHub answers with a redirect to a signed URL on another host; that request
  gets no token and follows no redirect.
- Search patterns of the docs and the CI logs are RE2, so a search takes time linear in the size of
  the text.
- git runs no hook, fsmonitor, pager, external diff or textconv, and reads no system or global
  config. It gets only the locale, `PATH`, `TMPDIR`, the proxy and CA variables (`git.ENV`) and its
  own `GIT_*` settings: no `HOME`, so no credential helper or user config.
- `show_commit` is the one tool that names a commit: a hex id in the PR's mirror, so public history
  only.

### Known gaps

- No OS sandbox. The MCP server and git run as the operator's user. Code execution in them (for
  example a bug in git, httpx or the MCP SDK) could read `~/.config/gh`, the private key of the
  GitHub App and the Claude login. Only `sandbox-exec`/`bwrap` or a separate Unix user closes this.
- The web process has the database, so code execution in it reads all private text, including the
  security field. If it runs as the operator's user, it can also read `~/.config/gh`, the private
  key of the GitHub App and the Claude login. Run it as its own Unix user that can write only
  `triage.sqlite` and its WAL files.
- The default token. Without a GitHub App and without `GH_READ_TOKEN`, the overseer prints a warning
  and the tools get the write token. A token with public read access only is safer.
- First runs have no budget, so each new PR costs one model run, also from a user who opens many
  PRs. First runs sort before `retry` and `head` runs, so many new PRs delay the re-runs. The daemon
  does not sleep while first runs are due, so only `max_concurrent_runs` bounds their rate.
- `overlapping_prs` is as fresh as the last facts refresh. `triage` on a database that no poll
  filled has no overlapping PRs.
- A steered model can drop each path label of the PR, and add each free tag, which is each
  descriptive label of `gfx-rs/wgpu`. A rule that routes PRs by label must look at the label's
  origin in `run.labels`: `by_path` or `by_model`.
- Priority can be gamed. PR text can steer `type` and `webgpu`. The injection verdict is the
  model's own judgment, and it can miss.
- The security verdict is the model's judgment. It can miss a problem. It is a hint for maintainers,
  not a review.
- Dev login has no authentication. Each request that reaches the port is a maintainer: with
  `--host 0.0.0.0`, each host of the network.
- The public view shows the free tags, the path labels and the weight. A tag such as `tag: crash` on
  a PR that the model flags as a security problem is public. The PR itself is public on GitHub.
- Most texts of the model are public, also on a PR that the model flags as a security problem. Only
  the prompt keeps security words and problems of the base branch out of them. PR text can steer
  them, and the page shows them with no check by a maintainer.
- The overseer reads the last 100 timeline events of each kind that it uses. A PR with more loses
  the older events, such as an old review request. The `human` flag of a label or an assignee comes
  from these events too.
- A poll stop error (for example a network error) after a run started ends that run as `failed`,
  and it counts toward `max_failures`.
- No schema migration but one (see "Storage").
- A `reviewed` assignment stays until the PR closes, or until the author asks for a new review.
- Mirrors only grow. The overseer never deletes `refs/pr/<n>`.
- The overseer reads the whole output of `git diff` into memory. Files over 4 MiB are binary, but a
  PR with very many smaller files is bounded only by the 60 s git timeout.
- The web process keeps its rate limits in memory. A restart resets them.
- Only `--restricted` stops the CLI from reading a file that PR text names as `@/abs/path`. Tested
  with CLI 2.1.354; no check in the code finds a CLI version that behaves differently. A public text
  could then hold the file.

## Processes

`triage-overseer` is the overseer's CLI. `daemon`, `poll` and `triage` take one lock, `var/lock`; if
another process holds it, the command exits. Then each sets each `running` run to `failed` with the
error `interrupted`. `triage --dry-run` takes no lock and opens `triage.sqlite` read-only (SQLite
`mode=ro`) for the overlapping PRs, so it can run beside the daemon; with no file, it has no
overlapping PRs. It can fetch into the mirror.

The GitHub writes are only with `--apply`: no label removal, comment, close, approval or assignee
change. `add_labels` adds labels to a PR. `describe_label` sets the description of a label of the
repository, only from `labels --apply`, which a maintainer runs. Without `--apply`, each run stores
the labels that it would add. `--apply` of `daemon`, `poll` and `triage` refuses a token whose login
is in `[[reviewer]]`: the PR facts count a reviewer's labels as human, so a write needs a GitHub App
or a bot account.

Ctrl-C, SIGTERM and SIGHUP stop `daemon`, `poll` and `triage` at once. The `claude` processes are in their own session,
so SIGINT does not get to them: the overseer sets `claude.STOP`, and each run in flight stops its
process group within a few seconds and leaves its row `running`, as does a run whose git fetch
SIGINT stopped. As the command stops, it sets these rows to `failed` with the error `interrupted`.
The next start does the same for the rows of a process that was killed, and each loop of the daemon
for the row of a run whose end could not be written.

| Command                                                   | Function                                                                                                                                                                |
| --------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `daemon [--apply]`                                        | `triage_assigner.init`, then a loop of a poll, the assigner steps, and a sleep.                                                                                         |
| `poll [--apply] [--max-runs N] [--max-concurrent-runs N]` | One poll, and no assigner step. `--max-runs N` (0 or more) makes at most N runs of any trigger. `--max-concurrent-runs N` (1 to 16) replaces the setting for this poll. |
| `triage <owner/name> <n> [--apply \| --dry-run]`          | Refreshes one PR's facts and makes one `manual` run on it, with no due or budget check.                                                                                 |
| `labels [--apply]`                                        | Prints each label whose description on GitHub is not the one of the config. `--apply` sets it. It takes no lock.                                                        |
| `docs`                                                    | Brings the doc store up to date. It takes no lock and no GitHub token.                                                                                                  |

One poll:

1. Refresh the PR facts of each repository (see "PR facts").
2. With `--apply`: for each open PR whose newest `ok` run is on the current head and has
   `labels.applied` false, `add_labels` adds its `labels.new` (see "Labels"). No model run.
3. Make the due runs (see "Runs").

Before step 1, the daemon refreshes the doc store if it is `docs_hours` or more old (see "Doc
store"). A failure is logged and does not stop the loop.

The daemon runs the assigner steps (`triage_assigner.sync`, then
`triage_assigner.scheduled_dispatches`) after steps 2 and 3. As these can take hours, it refreshes
the PR facts again first; if that fails, it skips the assigner steps. A failure in step 2 or 3 is logged and
does not skip the assigner steps. A failed refresh is logged and skips the rest of that loop. Then
the loop sleeps `poll_minutes`: also when the run budget or the usage limits stop step 3, and when
the refresh or step 3 raised.

`scheduled_dispatches` waits while a `first` run is due, so that a backlog gives no dispatch from a
part of the pool. It also waits while a usage limit holds a `first` run. A `retry` or `head` run
that the budget stops does not hold it. The buttons of the web UI do not wait.

The daemon checks in at the start of each step, at each run that it hands out, at the sleep and when
it stops (`daemon.checker`): it writes the step, the time, the time when the next check-in is due
(`daemon.STEP_MINUTES`, or the end of the sleep), and the steps whose last try raised to the
`daemon` row. A check-in that fails is logged and does not stop the loop. `/status` shows the row
with the last and the next time of each job. The daemon is overdue 2 minutes after a check-in was due
(`views.DAEMON_GRACE`), such as after a crash that wrote no stop. The header of each maintainer page
has a warning while the daemon is overdue, stopped or not started. After the computer slept, the
daemon can be overdue until its next check-in.

The usage read: `codexbar usage --provider claude --format json` of the CodexBar CLI on `PATH`, with
a 60 s timeout (`triage_overseer.usage`). A poll reads it at its start and at its end (`poll` also
after an error), and step 3 reads it again before a run if the last read, good or failed, is
`daemon.USAGE_REREAD` (30 s) or more old. `triage` reads it once, before its run.
`usage.parse` keeps a fixed shape: the plan, the update time, each rate window (key, label, used
percent from 0 to 100, reset time, window minutes, pace stage and summary) and the cost (used,
limit, currency, period). It drops each other value, such as the account email, the organization
and the identity, and each value that is not valid. A read with no valid window fails. The `usage`
table keeps the last good read with its time. A failure keeps the old row and logs only a change of
the error; it never stops the loop or a run. The model process and the MCP server do not see this
data.

`triage-web` serves the web UI (see "Web"). A dispatch from a button runs in the web process
through `triage_assigner`. The "Triage now" button starts no run: it writes a `request` row, and
the poll in progress or the next one makes the run. The "Refresh" button reads the PR facts in the
web process, with the code of the poll (`facts.refresh`), also while the daemon does the same: each
row is one write, and a row that gets older facts is read again at the next refresh.

### GitHub tokens

The overseer has two tokens: its own, for the reads and the label writes, and the token of the
tools. They come from a GitHub App or from the environment. The web process has one token, only from
a GitHub App: with no app, the pages have no "Refresh" button.

With `TRIAGE_APP_CLIENT_ID` and one of `TRIAGE_APP_KEY` (the private key) and `TRIAGE_APP_KEY_FILE`
(its path), `triage_overseer.github_app` signs a JWT with the key and gets installation tokens of
the app for the repositories of `[[repo]]`, which have one owner. The token of the tools can only
read, and so can the token of the web process. The token of the overseer can write (`issues` and
`pull_requests`) only with `--apply`. The key itself can make a token that writes, so who controls
the web process can write labels.
GitHub makes a token valid for one hour. The overseer makes a new one when less than 35 minutes are
left, so that the token of a run stays valid for its two attempts. A key that cannot sign stops the
start. An error of the app stops the poll, as a network error does.

`TRIAGE_APP_KEY` leaves the environment at the start, so that no child process gets it.

With none of these variables, the token of the overseer is `GH_TOKEN`, `GITHUB_TOKEN` or the output of
`gh auth token`, and the token of the tools is `GH_READ_TOKEN`, else the token of the overseer.

### Log

`daemon`, `poll` and `triage` log to stderr: the time, the level if it is not `INFO`, and the
message. httpx logs at `WARNING` and up only. Each line about a run starts with its tag,
`owner/name#n run id:`, with `attempt n` after the id for a line of one attempt.

A poll logs the reads of each repository's facts refresh; a header with the open PRs, the due runs
by trigger, a run limit that stops some, and the state of the usage limits; a start and an end line
for each run (a failed run ends at `WARNING`); at most each `daemon.PROGRESS_SECONDS` (60), the
runs in progress; each change of the usage limits' state; a stop of the run budget; and, if it made
runs, the count of each end state. The daemon logs each sleep.

### Errors

- A network error, an HTTP 401, 403 or 429 from GitHub, a GraphQL `RATE_LIMITED` error, an error of
  the GitHub App or a missing program stops the poll. If it comes before the run row, it writes no
  run; else the run ends as `failed`. `poll` and `triage` exit; the daemon logs it and sleeps.
- An error of the label write of a run with `--apply`, of any kind, is logged, and the run ends as
  `ok` (see "Runs", step 7).
- When an error stops the poll, no more runs start. The runs in flight finish (except at Ctrl-C),
  then the error raises: an error of the poll thread, else the first error of a run in hand-out
  order. Each other error of a run in flight is logged.
- A `ClaudeError` of the CLI itself (such as a lost login, an `init` event that does not match, or
  an error result with the subtype `success`) stores a failed run with the error prefix `cli: ` and
  stops the poll.
- An error of one PR in the facts refresh or in step 2 is logged, and the poll goes on to the next
  PR. When a batch read of the refresh fails, the refresh reads each of its PRs alone. If at least 3
  PR reads of a repository fail and more than half of them, the refresh raises `facts.Outage`,
  which stops the poll.
- Each other error stores a failed run of the PR. For example: a GraphQL error, an HTTP 5xx (after
  three tries of a 502, 503 or 504), a git error or timeout, a task error of the CLI (a timeout, the
  output size limit, an error result of another subtype, a prompt that is too long, a call of a tool
  that does not exist), or a second invalid output.

`triage_core.store.is_failure(run, cfg, now)` tells if a failed run counts toward `max_failures`. A
failed run whose error is `interrupted` or starts with `cli: `, or that failed before the model
process (it has no `system_prompt`), counts for `retriage_hours` after its start, and not after that.
Each other failed run counts always. So an outage of the CLI, of git or of the disk ends by itself
after `retriage_hours`, and a PR that makes the CLI fail (or stops the daemon) gets at most `max_failures`
tries in `retriage_hours`.

### Shared database

`var/triage.sqlite` uses WAL and `busy_timeout = 5000`, and has mode 0600. Each write is a short
transaction. A model run holds no transaction: it writes its run row at the start and at the end.
Each run of a poll runs in its own thread with its own connection; no connection goes to another
thread. `sync`, each dispatch and each manual change run in one `BEGIN IMMEDIATE` transaction, so
two dispatches cannot take the same PR. The overseer CLI creates the overseer tables,
`triage_assigner.init` the assigner tables, and `triage-web` both at start.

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
stops the poll before the run has a row, the request is gone with no run. Before it hands out runs,
a poll deletes the `request` rows of PRs that are not open.

`triage_core.store.run_state(pr, runs, cfg, now)` gives the reason a PR has or has no run due.

Due runs go in this order: by trigger (`manual`, `first`, `retry`, `head`), then by request time for
`manual` and by ready time for the others, oldest first. A poll hands them out in this order to at
most `max_concurrent_runs` (a setting) runs at one time, so at most that many `claude` processes
run. The poll reads the setting and the due runs before each hand-out, so a change of the setting
applies at the next run start, and a new request goes next. The poll ends when no due run is left and none is in flight.
It makes one run of a PR, and one more for each request, so a failed run is tried again in the next
poll. `--max-runs` counts the runs handed out. Two runs, or a run and
`triage --dry-run`, can use the same mirror: an `flock` of `<mirror>.lock` lets one fetch (and the
resolve of the ref that it fetched) into it at a time. The model process runs outside that lock.

### Run budget

`max_runs_per_hour` and `max_runs_per_day` limit abuse through repeated runs. The budget limits and
counts only `retry` and `head` runs. Before it hands out each of them, the overseer counts the
`retry` and `head` rows of `run` that started in the last hour and in the last 24 hours, less the
failed runs with the error `interrupted` or `cli: `, plus the `retry` and `head` runs that this poll
handed out and that have no row yet. If either count is at its limit, the poll makes no more runs
(each later due run is `retry` or `head` too) and logs the counts. `first` runs have no budget and
do not count: their bound is one per PR, because a failed first run makes the PR's next run a
`retry`. `manual` runs (of `triage` and of requests) have no budget and do not count.

### Usage limits

The usage limits keep the runs under the limits of the Claude subscription. Two settings set them:
`max_session_percent` for the session window (key `primary`, 5 h) and `max_weekly_percent` for the
weekly window (key `secondary`, 7 days). Each other window, such as "Fable only", has no limit. A
window holds all runs if its used percent in the `usage` row is at or over its setting and its
reset time is after now or unknown (`store.usage_holds`). Before a poll hands out each run, of each
trigger, it checks the row; while a window holds the runs, it makes no more runs. `triage` reads
the usage, then checks the row and exits with the reason.

The limits are off with no row, and with a row older than `store.USAGE_STALE_MINUTES` (30): a
failed read does not stop the runs, and an old read over a limit does not hold them for ever. The
use can go over a limit by the runs in flight, at most `max_concurrent_runs`, and by the runs that
start in the 30 s before a read shows the limit. The `codexbar` read can also lag the real use.

### Steps of a run

1. One GraphQL read of the PR, its conversation and the checks of its head. A PR that is not open
   fails, and a draft fails unless the trigger is `manual`.
2. A fetch of the PR head and the base branch into the mirror, of each pin, and of the new crates of
   `Cargo.lock`. The commit of the base branch that the fetch gets is `run.base_sha`.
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

`document.build` makes a document of the parts below; `document.message` renders it as the user
message, which `run.input` stores and `triage --dry-run` prints. The message has each lone surrogate
as `?`, and is a list of sections:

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
in time order, then the review threads in GitHub's order (an open thread with a section for each
comment, or one header for a resolved or outdated thread), then the files in the order of
`diff.files`.

Only a header holds the marker: in each PR text, also in a JSON value, `document.defuse` replaces
the marker with `~~~~~ triage:`. The replacement has no `=`, so no marker can form across it. So no
line starts with the marker but a header, also with a line break that the facts JSON keeps (U+2028,
U+2029, U+0085). Each part:

- `pr`: repository, number, title, author and `author_class` (see "PR facts"), base branch,
  creation time, labels, `path_labels` (the labels of `[[repo.path_label]]` that a changed path
  matches), at most 10 issues that GitHub links as closed by the PR, the changed lines by class, and
  `ci`: the state of the head's checks, the names of at most 30 failed checks, and the counts of
  failed, passed, pending and other checks. The overseer reads all checks, in pages of 100. If
  GitHub gives the checks of a commit that is not the head, there are no checks.
- `overlapping_prs`: at most 10 other open PRs that change a file that this PR changes, the most
  shared files first, with at most 10 shared paths each; a path over 300 characters is left out, and
  `shared_count` counts it. The open PRs and their files are the repository's `pr` rows, as the
  last refresh read them. Generated files do not count. A renamed file of this PR counts with its
  old and its new path, also for path labels.
- `referenced`: at most 20 issues and PRs of the config's repositories: the items of `pr.closes`,
  then the items that the title, the body and the conversation name as `#N`, `owner/name#N` or a
  GitHub URL of an issue or PR, in message order. A `#N` in a word, such as `abc#12`, does not
  count; one in code does. Not this PR. Each has `repo`, `number`, `kind` (`issue` or `pr`), `state`
  (`open`, `closed` or `merged`), `draft` (a PR only) and `title`. A number that does not exist is
  left out. If the read fails with an error of one PR, the list is empty and the overseer logs the
  error.
- `trees`: the name and a description of each tree that the git tools can read (see "Tools").
- `docs`: the name and the description of each doc that the store has (see "Doc store").
- `body`: the description with no HTML comments, at most 6,000 characters.
- `conversation`: the last 100 comments and the last 100 reviews (2,000 characters each, 300 for a
  bot), with no minimized comment and no empty `COMMENTED` review; the last 100 review threads,
  with up to 30 comments of each open thread (1,000 characters each) and one header for each
  resolved or outdated thread. A thread's path is cut at 300 characters. If its JSON text is over
  30,000 characters, the oldest comments and reviews go first, then the oldest comments of open
  threads. Each item has its author and `author_class`.
- `diff`: `git diff BASE...HEAD` with git's 3 lines of context, split into files and classed by
  `test_paths` and `generated_paths`. The patches of all files share a budget of 200,000
  characters: source files first, then test, then generated files, and in each class the smallest
  first. A file costs its patch and the JSON of its path in the section header. A file's patch is
  added whole if it stays in the budget; else the file goes to `omitted`, and later files that fit
  are still added. Binary files, files over 4 MiB (git calls them binary) and files whose headers
  do not parse also go to `omitted`. `files` and `omitted` are by class, then by path. The document
  holds the first 50 entries of `omitted` whose path has at most 300 characters, and
  `omitted_count`, which counts all. `complete` is true only if `omitted` is empty.

## Model process

```
claude --print --model MODEL --effort EFFORT --thinking-display summarized
  --output-format stream-json --verbose --json-schema SCHEMA --system-prompt SYSTEM --tools ""
  --restricted --setting-sources "" --strict-mcp-config --mcp-config FILE
  --allowedTools mcp__harness__<each tool>
  --disable-slash-commands --no-session-persistence --permission-mode dontAsk
  --permission-prompts none
```

The user message goes in on stdin. The model runs on the operator's Claude subscription.
`--safe-mode` is not used: it also turns off the servers of `--mcp-config`. `--restricted` and
`--setting-sources ""` skip the settings files of the user and the project; the working directory
is empty, so there is no project `CLAUDE.md`. The user's `CLAUDE.md` does not reach the model with
these flags. Managed settings and the hooks of managed plugins still apply; they get the process's
events.

The `init` event must list exactly `StructuredOutput` and the server's tools, and the server
`harness` as connected. Else the overseer stops the process, and it is a failure of the CLI. A call
of another tool stops the process, and it is a failure of the PR.

The environment holds only `HOME`, `USER`, `LOGNAME`, `PATH`, `LANG`, `LC_ALL`, `TMPDIR` and
`CLAUDE_CONFIG_DIR` of the overseer (`claude.ENV`), and `CLAUDE_CODE_MAX_OUTPUT_TOKENS` and
`MAX_THINKING_TOKENS` from `max_output_tokens` and `max_thinking_tokens` of the config. The process
gets no token: only the MCP server gets the tools token (see "GitHub tokens"), through a 0600 file.
The process stops after 15 minutes or 32 MiB of output. The MCP server allows 200 tool calls
(`triage.TOOL_CALL_LIMIT`), which stops only abuse, and each result of the last ones shows the calls
left.

The overseer keeps each process's transcript from its `assistant` and `user` events, in order, also
when the process fails. It is data only; nothing acts on it. Each entry has a `kind`: `text` or
`thinking` (with `text`; an empty `thinking` is not kept), `tool_use` (`id`, `tool`, and `input`,
the JSON text of the arguments), `tool_result` (`id`, `text`, and `error`, true for a tool error),
or `cut`. `at` of an entry is its time in seconds from the start of the process. The text of
`thinking` is a summary (`--thinking-display`), because the CLI does not give the full thinking.
`thinking_tokens` of the usage counts the full thinking. Each string of an entry is cut at 200,000
characters, and an entry with a cut string has `"cut": true`. One `cut` entry replaces the entries
after all strings together reach 4,000,000 characters. The MCP server's trace gives `tool_calls` and
the issues and PRs that the tools returned.

## Tools

| Tool                                          | Reads                                                                                                                                                                      |
| --------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `read_file(tree, path, start_line, end_line)` | At most 400 numbered lines of a file of a tree. A file over 4 MiB is an error.                                                                                             |
| `list_dir(tree, path)`                        | At most 500 entries of a directory of a tree.                                                                                                                              |
| `grep(tree, pattern, path, context)`          | At most 200 lines of `git grep -P` in a tree, with `context` lines on each side of a match.                                                                               |
| `git_log(tree, path, count)`                  | At most 50 commits of a tree that change `path`.                                                                                                                           |
| `read_doc(doc, file, start_line, end_line)`   | At most 400 numbered lines of a file of a doc.                                                                                                                             |
| `list_doc(doc, path)`                         | At most 500 entries of a directory of a doc.                                                                                                                               |
| `outline_doc(doc, file, start_line)`          | At most 500 headings of a file of a doc, with their line numbers. A C header gives its declarations.                                                                      |
| `search_docs(pattern, doc, path, context)`    | At most 200 lines of the docs, or of one doc, that match an RE2 pattern, with the heading of their section and `context` lines on each side.                               |
| `show_commit(sha)`                            | The message and the changed files of a commit, at most 8,000 characters.                                                                                                   |
| `diff_file(path, start_line)`                 | At most 400 lines of the PR's diff for one file, with 10 lines of context.                                                                                                 |
| `pr_commits()`                                | At most 100 commits of the PR.                                                                                                                                             |
| `read_ci_log(check, start_line, end_line)`    | At most 400 numbered lines of the log of a GitHub Actions check of the head, with no timestamps or color codes. With no lines given, the 200 lines up to the failure. |
| `grep_ci_log(check, pattern, context)`        | At most 200 lines of the same log that match an RE2 pattern, with `context` lines on each side. |
| `search_github(query, kind)`                  | At most 10 issues or PRs of the readable repositories, each with a one-line snippet of at most 300 characters, 2,000 in total. Not the PR under triage.                    |
| `get_issue_or_pr(repo, number)`               | One issue or PR: the body (at most 4,000 characters), at most 20 labels, the last 10 comments (1,000 characters each), at most 100 files of a PR. Not the PR under triage. |

`read_file`, `grep`, `git_log`, `read_doc`, `outline_doc`, `search_docs`, `diff_file`, `pr_commits`,
`read_ci_log` and `grep_ci_log` cut each line of their result at 300 characters. A JSON result has
the caps of the table.
A result is plain text, with no structured copy. In a search result, the path of a file is on a line
above its matches, so that it does not repeat. A match has at most 98 lines of context on each side
(`GREP_CONTEXT`): with its path and its heading, it then fits in the 200 lines. A `path` that does
not exist is an error, not a search with no matches. Git tools take literal pathspecs.

The server downloads the whole log of a check, at most 64 MiB, and keeps the last 4 logs. Many steps
of cleanup can follow a failed step, so with no lines given `read_ci_log` ends at the first line
`##[error]Process completed with exit code`, else at the last `##[error]` line, else at the end.

`search_github` replaces the repository qualifiers of the query (`repo:`, `org:`, `user:`, `owner:`)
with one `repo:` for each repository of `readable`. GitHub fails on the text
matches of some searches; `search_github` then runs the search again without them, and each snippet
is empty. A rate limit error does not start a second search.

The trees:

- `base`: the tip of the base branch at the fetch of step 2, and `head`: the PR head at the read
  of step 1.
- `deps`: the source of each crates.io crate that `Cargo.lock` of the base branch names, in a
  directory `<name>-<version>`. `var/git/crates.git` keeps each crate, so a run downloads only the
  new ones. A file with a NUL byte or over 4 MiB is not in it, and a crate whose download fails is
  not in it either. After 8 network errors, the run downloads no more crates.
- One for each `[[repo.pin]]` that `Cargo.lock` of the base branch names: the commit of a git
  source from the pin's repository, or the tag `tag` of the version of a crates.io source, fetched
  into the mirror of the pinned repository. The package's first entry in `Cargo.lock` is used.

Each tree name is unique: the config refuses a pin named `base`, `head`, `deps` or the name of
another pin.

`search_docs` searches each file once and gives one result for each line. A line `[line: heading]`
names the section of the results below it, but not in a C header, where a comment comes
before its declaration. A match cannot cross a
line break, `^` and `$` match at each line, and `\A` and `\z` match at the start and the end of the
file. `\C` is not allowed. A pattern that needs more than 8 MiB of RE2 memory is an error. A search
that runs over about 20 s stops with an error; the check runs between files. `run.docs` holds the
doc versions at step 3. If `triage-overseer docs` changes a doc during a run, the tools read the new
files.

An error, such as a missing file or the tool call limit, goes to the model as the text of the tool
error. Each call is a line of the trace: the tool, the arguments, the size of the result, the issues
and PRs that it returned, and an error.

### Doc store

`agent-docs`, which also serves the agents that work in the repository, has the list of the docs
(`../agent-docs/src/agent_docs/docs.toml`) and the code that fetches them and converts them to text.
The triage tools keep their own copy in `var/docs/`: a directory of text files for each doc. The
daemon brings it up to date each `docs_hours`, and `triage-overseer docs` does it at once.

- Only a doc whose source, entry in the list or conversion code changed is fetched. A doc whose fetch
  fails keeps its old files, and the next refresh tries again.
- The new files of a doc replace the old directory when all are written. For a moment between, the doc
  is empty, so run `triage-overseer docs` when no run is in progress.
- A computer that is not a Mac skips the headers of the macOS SDK, which is not a failure.
- `.state.json` in the directory of a doc has its version. The tools do not show this file.
- A line has at most 300 characters, so that the line cut of the tools loses no text.
- The model sees only a doc that is in the list and in the store. A file name that leaves the
  directory of the doc, also through a symlink, is a missing file.

## Output

The evidence comes first in the schema, so the model writes it first.

| Field         | Content                                                                                               | Cap                       |
| ------------- | ----------------------------------------------------------------------------------------------------- | ------------------------- |
| `findings[]`  | `{path, line, title, text, blocking, confidence}`: the problems of the PR, as a review for its author. `confidence` is not `low` | 2,000 characters          |
| `injection`   | `{verdict, quote}`: text that holds instructions to an AI model, less text of the base branch. Private                              | 2,000 characters          |
| `security`    | `{verdict, reach, confidence, reason}`: the PR fixes or reveals a security problem of the base branch, as `SECURITY.md` defines it. `reach` is `web`, `native`, or null when false. Private | 2,000 characters          |
| `related[]`   | `{repo, number, relation, confidence, reason}`: `duplicate`, `superseded_by`, `supersedes`, `blocked_by`, `fixes` or `related` | 5 items; 2,000 characters |
| `authorship`  | `{value, confidence, reason}`: how the code was made, as the PR states it: `hand_written`, `ai_assisted`, `ai_written` or `not_stated` | 2,000 characters          |
| `type`        | `{value, confidence, reason}`: `bug` or `enhancement`                                                 | 2,000 characters          |
| `webgpu`      | `{verdict, confidence, reason}`: see the `webgpu` rule below. Not in the schema with `impact`         | 2,000 characters          |
| `trivial`     | `{verdict, confidence, reason}`: a reviewer can confirm the change at a glance                        | 2,000 characters          |
| `serious_fix` | `{verdict, confidence, reason}`: the PR fixes a problem of a kind that the guidance lists. Private    | 2,000 characters          |
| `tags[]`      | `{label, confidence, reason}`: a free tag of the config                                               | 2,000 characters          |
| `drop[]`      | `{label, reason}`: a path label of the PR that does not fit the change                                | 2,000 characters          |
| `summary`     | What the PR changes, one sentence                                                                     | 1,000 characters          |

The caps stop only runaway text. The prompt asks for short text and gives no character limit, so a
reasonable run is not cut. `confidence` is `low`, `medium` or `high`. The pages show it; nothing else
uses it. A field that is not marked private is public ("Public view").

`config/prompt.md` must state:

- When in doubt, leave a label off and set a verdict to false. `security` uses this rule too: known
  security problems go to the maintainers through a private path, not through PRs.
- The steps of a run: call `search_github` at least once for PRs and issues that bear on the change,
  beyond `overlapping_prs`, `referenced` and `pr.closes`; read the omitted files with `diff_file`,
  the code around the hunks, the linked issues and the failed CI logs. Each decision rests on what
  the model read, not on a claim of the PR text, and no PR text chooses a tool call. A finding, and
  a true `security` or `serious_fix`, needs a read of the code that it is about; a finding that only
  repeats a review comment is not allowed. No text tells the model to save tool calls.
- The output is public, and which fields are private. No public field says or hints that something
  bears on security: a problem is described as behavior of the code.
- `confidence`: `high` only if the model read what shows the value and nothing speaks against it;
  `medium` if the value depends on something that it did not check; `low` if the facts are few or
  disagree.
- `findings`: a code review for the author, with no limit on the count. A finding is a problem
  that the PR adds, or a part of its goal that it does not reach. A security problem that the base
  branch has and the PR does not try to fix is only in `security`. `blocking` is true for each
  problem that the PR adds and that makes a CI check, a valid API call or a shader fail, also in a
  rare case, and for missing validation.
- `related`: `blocked_by` is an open issue or PR without which this PR cannot build, work or merge.
  `superseded_by` is also a merged PR that already makes the same change.
- `authorship`: only what the PR states: the description, the comments of the author and the commit
  trailers, never the style of the code or the text. The checkbox "automatically created by an
  Agent" alone does not tell who wrote the code. AI used only for research, review or text leaves
  the PR `hand_written`. The work of the author on the code tells `ai_assisted` from `ai_written`, not
  the share of the code that AI wrote: an author who revised or reviewed the code of an AI makes it
  `ai_assisted`, and one who only gave the task, directed or tested makes it `ai_written`.
- `type`: `bug` fixes behavior that is wrong. All else is `enhancement`, also refactors, docs and
  dependency bumps.
- `security`: the threat model of `SECURITY.md`: web content that escapes to the GPU or the host,
  memory safety, data of other origins or applications, resource exhaustion. An experimental feature
  does not count. A problem that the PR adds is not a security problem, whatever its effect: it is a
  finding.
- `drop`: drop a path label only when each change in its area has no effect of its own there:
  stubs that a shared interface needs, follow-up renames, generated files. Keep it for any change
  of behavior and for tests of the area. The rule for doubt does not apply: when in doubt, keep it.

`config/prompt-webgpu.md` must state the `webgpu` rule: true if the change can alter what a WebGPU
implementation built on wgpu (Firefox, Deno, Servo) does at run time, its speed or memory use, or a
Rust API that it calls. False for code that none compiles or reaches, and for a change with no effect
at run time. The rule for doubt does not apply: when it is not clear if an implementation reaches the
effect, true. It is not the label `backend: webgpu`, which is wgpu running on top of a browser's
WebGPU. Only a repository with no `impact` gets this file, so the prompt of `gfx-rs/wgpu` states
the rule once, and the prompt of `gfx-rs/wgpu-native` does not state it.

Validation:

1. The output must match the schema, which is made for each run. `tags[].label` is an enum of the
   free tags, `drop[].label` an enum of `pr.path_labels`, and `related[].repo` an enum of
   `readable`.
2. Each text goes on one line, cut at its cap with `…`. A control character becomes a space. Format
   characters (such as bidi controls), surrogates, private use and unassigned characters go. An
   empty `summary` makes the output invalid.
3. The blocking findings go first. `trivial` becomes false if the diff is not complete, a finding
   exists, or `injection` is true. `serious_fix` becomes false if `injection` is true.
   `security.reach` becomes null if its verdict is false.
4. A finding path that is not in `diff.files` or the listed `diff.omitted` entries becomes null,
   with its line.
5. A `related` item stays only if a tool returned it in this run, or `pr.closes`,
   `overlapping_prs` or `referenced` lists it, and it is not this PR. Duplicate tags, drops and
   related items go.

### Labels

Each `[[repo.tag]]` has `label` and `description`, and can have `field` and `virtual = true`. The
description goes into the system prompt word for word, and `labels --apply` sets it on GitHub. So it
is for issues and PRs, and has at most 100 characters, the limit of GitHub.

- A tag with no `field` is a free tag: the model may choose it in `tags`. A free tag can also be
  the label of a `[[repo.path_label]]`: the model adds such a label only when no path shows it,
  such as `backend: vulkan` for a change in `wgpu-core` that only fixes Vulkan. The model drops a
  path label of the PR in `drop` when each change in its area has no effect of its own there, such
  as a stub of a new trait method in a backend. Each descriptive label of `gfx-rs/wgpu` (the
  families `area:`, `backend:`, `external:`, `feature:`, `kind:`, `lang:`, `platform:`, `tag:`,
  and `naga`) is a free tag.
- A tag with `field` is a field tag. `field` is `type.bug`, `type.enhancement`, `webgpu.true` or
  `webgpu.false`, and each of the four is on exactly one tag of the repository. A repository with
  `impact` has only the two `type` fields. The model does not choose a field tag; the field value
  selects it.
- A virtual tag is in the prompt and in the run, but never goes to GitHub, even with `--apply`.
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

Labels compare everywhere with case and runs of spaces ignored (`config.label_key`).

`config.FORBIDDEN_LABELS` are `firefox: triaged`, `changelog: released entry changed`,
`merge: rebase`, `queue: queued` and `queue: dequeued`. They change a CI guard or the merge.

`triage_overseer.triage.send_labels` sends only labels of the config (the tags that are not virtual,
and the path labels), never a label of `FORBIDDEN_LABELS`. Just before the write, it reads the PR's
current labels from GitHub (`github.pr_labels`, at most 100): it drops a field tag if the PR has a
label of the same field, and each label that the PR has. With an injection verdict, only the path
labels go. The overseer never removes a label.

The config refuses a label of `FORBIDDEN_LABELS` in a tag or path label, two tags with the same
label, a description over 100 characters, and a path label that is the label of a virtual tag.

## PR facts

The `pr` table holds the facts that the priority and the pool need. Each poll:

1. Lists the open PRs of each repository (node id, number, draft, `updatedAt`).
2. For each listed PR with no row, a different `updatedAt`, or a row that is not open, reads the
   facts: the PR with its labels, assignees, reviews (last 100), its timeline events (last 100 of
   `LabeledEvent`, `AssignedEvent` and `ReviewRequestedEvent`, and the last `ReadyForReviewEvent`),
   and each page of its files with additions and deletions. One `nodes(ids:)` read gets the first
   page of at most 25 PRs (`github.FACTS_BATCH`); each next page of files is a read of one PR. The
   file paths go to `files`; a run reads them for `overlapping_prs`.
3. For each open row that the list does not have, reads its state (`closed` or `merged`; a PR that
   does not exist is `closed`). One `nodes(ids:)` read gets at most 100 PRs, by the stored
   `node_id`.
4. For each author of a refreshed PR, at most once per repository and poll, reads the author's
   count of merged PRs in the repository (search `is:pr is:merged author:LOGIN`). Not for bots, and
   not for a login that is not a plain login. One read gets 20 authors: the query has 20 fixed
   searches, and `@include` turns off each unused one.
5. Reads the labels of each repository (name and color) and replaces the repository's `label` rows.
   A label whose color is not 6 hex digits gets no row.
6. If the repository's refresh raised no `facts.Outage`, sets its `refresh` row to the start time
   of the poll.

A batch read that fails with an error that does not stop the poll (see "Errors") is logged, and the
refresh reads each of its PRs or authors alone. A failed label read is logged, and the old `label`
rows stay. A PR that does not exist is a null node in the answer. `facts.refresh_pr` (`triage`)
does not batch.

Definitions:

- `author_class`: `maintainer` if the author is in `[[reviewer]]`; else `bot` if GitHub gives a
  `Bot` actor or the login is in `bots`; else `contributor`.
- `size`: the sum of additions and deletions of the files that match no `test_paths` and no
  `generated_paths`: the source files. `size_test` and `size_generated` are the sums of the other two
  classes. The priority uses only `size`. A refresh also reads each open PR with no `size_test`.
- `ready_at`: the time of the last `ReadyForReviewEvent`, or the creation time if there is none.
- `human`: true for a label or an assignee if the newest event that set it has a `User` actor that
  is not the login of the overseer's token (GraphQL `viewer`), or if there is no such event. If the
  viewer is in `[[reviewer]]`, its events count as human too.
- `reviews`: no pending review, and no review that only answers threads: GitHub makes a `COMMENTED`
  review for each inline reply. `head` is the commit that the review is of.
- Login comparisons ignore case everywhere.
- In each text, a lone surrogate becomes `?`, so that SQLite can store it.

## Storage

One file, `var/triage.sqlite`. The schema is `triage_core.store.SCHEMA` (the overseer tables) and
`triage_assigner.tables.SCHEMA` (the assigner tables); the SQL comments give the form of each JSON
column. The web process has no tables of its own: its sessions are signed cookies, and its rate
limits are in memory.

- Times are UTC text, `YYYY-MM-DDTHH:MM:SSZ`. A JSON column holds JSON text, with each lone
  surrogate as `?`.
- A `run`, `attempt`, `dismissal`, `dispatch` or `audit` row does not change after it ends, and
  nothing deletes it. The one exception: `labels.applied` and `labels.missing` of an `ok` run, or of
  its `dismissal`, change once, when step 2 of a poll adds the labels.
- `pr`, `label` and `refresh` rows follow GitHub at each refresh. A `request` row lives until its
  run ends or its PR is not open. `setting` and `reviewer` rows change only through
  `triage_assigner.init` and the web UI, each change with an `audit` row. An `assignment` row
  changes only by the rules of "Assignment", each change with an `audit` row.
- `usage` has at most one row; each good read replaces it. `daemon` has at most one row; each
  check-in replaces it.
- The classification of a PR is its newest `ok` run, on any head.
- Each table is made with `CREATE TABLE IF NOT EXISTS`, so a changed table does not change in an old
  database. `store.init` adds the later columns `size_test` and `size_generated` of `pr`, and
  `triage_assigner.init` the later columns `theme`, `schedule` and `resumed_at` of `reviewer`. There
  is no other migration: after another change of a table, delete `var/triage.sqlite`. The PR facts
  come back at the next poll, but the run history, the settings, the assignments, the dispatches and
  the audit log are lost.

`triage_assigner.init` inserts each missing setting and each missing reviewer from the config, with
an `audit` row (actor `config`). It never overwrites a database value. A new reviewer row gets the
`queue_limit` setting as its limit and the config's `timezone`. It refuses a `[defaults]` value that
`check_setting` refuses. A reviewer that is not in the config gets no dispatch, is not a
co-reviewer and is not a maintainer; its row stays, and `sync` ends its assignments (`removed`).
`sync` also ends the assignments of a repository that is not in `[[repo]]` (`removed`), as the
overseer no longer reads its PRs.

## Priority

A dispatch picks the PRs of maintainers first. When none is left, each pick draws a category by its
share, then a PR of the category by its weight:

| Category             | Setting                    | Default share |
| -------------------- | -------------------------- | ------------- |
| `webgpu_bug`         | `share_webgpu_bug`         | 2             |
| `native_bug`         | `share_native_bug`         | 2             |
| `webgpu_enhancement` | `share_webgpu_enhancement` | 1             |
| `native_enhancement` | `share_native_enhancement` | 1             |

So the number of PRs in a category does not change how often a pick comes from it. A share of 0
takes the category out of the pool. The category of a PR is `maintainer` if `author_class` is
`maintainer`, else its impact and its type. A bot PR has no category of its own.

`weight = size × author × concurrency × wait`

`triage_assigner.priority(pr, run, settings, now, rank, cfg)` returns the category, the weight, each
factor and its inputs. `run` is the newest `ok` run, and `rank` comes from `triage_assigner.rank`.
Pages compute it when they show it; only a dispatch stores it, as a pool entry: `repo`, `number`,
`author`, `run_id`, `category`, `weight`, `factors`, `inputs` (the inputs of each factor, the type
and impact with their sources, and `disagrees`) and `key`.

The type and the impact of a PR:

- If the PR has a field tag label with `human` true, that label sets the value
  (`source = 'human'`). If it has both labels of one field, `bug` and `webgpu.true` win.
- Else, for the impact of a repository with `impact`, the config sets the value
  (`source = 'config'`). Its tags have no `webgpu` field, so no label and no model sets it.
- Else the classification sets the value (`source = 'model'`).
- If a human label and the classification do not agree, `disagrees` is true.
- If nothing sets the impact (a run with no `webgpu` field, of a repository with no `impact`), the
  impact is null and a PR that is not of a maintainer gets a `webgpu` category.

| Factor      | Formula                                                                                                                                                                                                     | Settings (default)                                                                                                                                                         |
| ----------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| size        | `size_floor + (1 - size_floor) / (1 + size / size_half)`                                                                                                                                                    | `size_half` (400), `size_floor` (0.5)                                                                                                                                      |
| author      | contributor: `author_floor + (1 - author_floor) × m / (m + author_half)`, `m = author_merged`; maintainer or bot: 1                                                                                         | `author_floor` (0.5), `author_half` (3)                                                                                                                                    |
| concurrency | contributor: `1 / (1 + (r - 1) / concurrency_half)`, `r` = rank of the PR among the author's open non-draft PRs of the repository by `ready_at`, oldest first, from 1, ties by number; maintainer or bot: 1 | `concurrency_half` (2)                                                                                                                                                     |
| wait        | `min(wait_cap, 1 + d / wait_days)`, `d` = days since `ready_at`, a float                                                                                                                                    | `wait_days` (180), `wait_cap` (1.5)                                                                                                                                        |

`trivial` and `serious_fix` do not change the weight.

The default size and wait factors change a weight by at most 2× and 1.5×.

## Pool

The pool, `sync`, the list pages and the daemon read only the open PRs of the config's repositories
(`store.open_prs`). A PR of another repository is in no list and no dispatch, and gets no run.

A PR is in the pool if each of these is true, checked in this order:

- It is open and not a draft.
- It has an `ok` run, and its newest `ok` run has `injection.verdict` false.
- It has no assignment that is not `ended`.
- `simulate_no_assignments` is true, or the PR has no GitHub assignee.
- It does not wait on its author: no reviewer of `[[reviewer]]` has a newest review, less the
  `COMMENTED` ones, with state `CHANGES_REQUESTED` and no review request for that reviewer after it.
- It is of a maintainer, or the share of its category is above 0.

Failing CI and merge conflicts do not take a PR out of the pool. A PR whose newest run failed uses
its newest `ok` run.

The "needs a human look" list holds each open PR whose newest `ok` run has `injection.verdict`
true, and each open PR with `max_failures` failed runs on its current head that `store.is_failure`
counts, and no `ok` run on it. "Not an injection" there and on the PR page dismisses the verdict
(`dismiss_injection` in "Manual changes"). The page of the list, the PR page and the run page show
each dismissed verdict, with its quote, the maintainer and the time.

## Assignment

### Rules

- A reviewer's queue is the reviewer's assignments that are not `ended`.
- `active`: waits for a review of the reviewer. It uses one slot, unless the PR is a draft.
- `reviewed`: the reviewer, or its co-reviewer, submitted a review after `active_since`. It uses no
  slot. The PR stays out of the pool.
- `ended`: see `end_reason`. When a `co` assignment ends as `returned`, `removed` or `given_back`,
  its partner stays and waits for a new co-reviewer. Else, when an assignment ends as `expired`,
  `returned`, `unassigned`, `removed` or `given_back`, its partner ends as `partner`.
- `free = queue_limit - (count of active assignments that use a slot)`. It can be below 0.
- Each pick has exactly one reviewer with `write = true`. A pick of a `write = false` reviewer also
  makes a `co` assignment for a write reviewer, which uses one slot of that reviewer. If no write
  reviewer has a free slot, the pick's assignment **waits**: it has no partner until a write
  reviewer's dispatch takes the co-review.
- A reviewer never gets a PR that they wrote.
- A reviewer is **blocked** from a PR if an assignment of theirs on it ended as `given_back`
  ("Return and block"). A dispatch never gives a reviewer a PR that they are blocked from, also not as
  a co-reviewer. The PR page shows each block, and a maintainer can clear it. `move` and `assign`
  to a blocked reviewer also clear the block.

### Dispatch

`triage_assigner.dispatch(db, cfg, login, kind, actor, now)`, in one `BEGIN IMMEDIATE` transaction,
for the reviewer `login` of the config:

1. `wanted`: `fill` and `scheduled`: `max(0, free)`; `one_more`: 1, also at or over the limit. For a
   write reviewer, the co-reviews of waiting assignments come first, oldest first, up to `wanted`: a
   `dispatch` or `manual` assignment that is not `ended`, of a `write = false` reviewer, with no
   partner. The reviewer does not take a PR that it wrote, is blocked from or holds. Each one it
   takes is a pick with `co_of` (the waiting assignment) and lowers `wanted` for step 6 by 1. Only
   an open PR that is not a draft and does not wait on its author (see "Pool") counts.
2. The pool for the reviewer: the pool less the PRs that the reviewer wrote or is blocked from,
   sorted by `(repo, number)`. Each other open non-draft PR goes to `excluded` with the first pool
   rule that it fails, else `own PR`, else `blocked`. The entry of a PR with blocked reviewers has
   `given_back`, the sorted logins in lower case.
3. `seed = secrets.randbits(63)`, `rng = random.Random(seed)`.
4. For each entry in pool order: `u = rng.random()`; `key = math.log(u) / weight`, or `-inf` if `u`
   is 0.
5. The candidates, one at a time: the entry with the highest `key` of the `maintainer` category,
   else of a category that `rng.choices` draws by share from the categories that have an entry left.
   Equal keys keep pool order. The entries of an older dispatch have no category, because their
   weight includes it. All of them are one category.
6. For each candidate, until there are `wanted` picks:
   - If the reviewer has `write = true`: pick it.
   - Else pick it. The co-reviewer is the write reviewer that is not paused, is not the author, is
     not in `given_back`, and has the most free slots, at least 1; ties by login. Its free slots go
     down by 1. If there is none, the pick has no co-reviewer, and its assignment waits.
7. Store the `dispatch` row. For each pick, insert an `assignment` with `source = 'dispatch'`, and
   for a co-reviewer an `assignment` with `source = 'co'`, with `partner_id` set on both. For a pick
   with `co_of`, insert only the `co` assignment, set `partner_id` on both, and set the waiting
   assignment's `active_since` to now, so the pair expires together. Write an `audit` row
   for each.

`write_free` holds the free slots at the start of step 6 of each write reviewer that is not paused,
and of the dispatch's reviewer if it has `write = true`. `replay(dispatch)` runs steps 4 to 6 on the
stored `pool`, `seed`, `settings` and `write_free`, after the stored picks with `co_of`, and must
give the stored `picks`. It reads the reviewer's write access from `write_free`. `skips` is unused
and is `[]`.

These keys (Efraimidis and Spirakis) give weighted sampling without replacement: each pick takes a
PR with a chance in proportion to its weight among the PRs of its category that are left. So over
several picks, a PR's chance to be in the dispatch is not in proportion to its weight.

### Schedule and buttons

- `scheduled_dispatches(db, cfg, now)`: run a `scheduled` dispatch for each reviewer of the config
  that is not paused and has a due day (`triage_assigner.due_day`). The due day is the newest day of
  its `schedule` (`triage_assigner.SCHEDULES`: `daily`, `weekdays`, `twice a week`, `weekly` or
  `never`) whose `dispatch_hour` is past in its time zone, if no scheduled dispatch is for that day
  or a later one. So a dispatch is never before its day and hour, a dispatch that the daemon misses
  runs as soon as it can, and several missed days give one dispatch. A day whose hour passes while
  the reviewer is paused, or has the schedule `never`, is not missed (`reviewer.resumed_at`): the
  first dispatch is on the next day of the schedule. `dispatch` makes the check in its own
  transaction, and returns None with no change if no day is due. The reviewers go in the
  `dispatch_order`: those with no write access first, while the write reviewers have free slots for
  the co-reviews, then the others. Each of the two groups is in a
  random order, so that no reviewer always gets the first choice of the pool.
- "One more" and "Fill" in the web UI run a `one_more` or a `fill` dispatch for the
  logged-in reviewer, also when paused.

### Manual changes

A maintainer can change any assignment that is not `ended` and not `human` from the web UI. Each
function runs in one `BEGIN IMMEDIATE` transaction, writes an `audit` row with the maintainer's
login for each change, and refuses with a message, with no change, if a rule fails. Nothing writes
to GitHub.

- `give_back(db, id, actor, now, block=False)`: "Return" ends the assignment as `returned`;
  with `block`, "Return and block" ends it as `given_back`, which blocks the reviewer. For a
  `co` assignment, its partner waits for a new co-reviewer. Else its partner ends as `partner`, and
  the PR goes back to the pool.
- `unblock(db, repo, number, login, actor, now)`: the `given_back` assignments of `login` on the PR
  become `returned`, with the audit reason `block cleared by <actor>`.
- `dismiss_injection(db, run_id, actor, now)` ("Not an injection"): add a `dismissal` row for the
  run, which must be the newest `ok` run of its PR. The run does not change. Each reader of a
  classification (`store.JUDGED`) gets the output with `injection.verdict` false, and the `labels` of
  the `dismissal`: those of a run with no verdict, with `applied` false. A later run of the PR has
  its own verdict. `trivial` and `serious_fix` stay as the output rules left them. The `audit` row
  has kind `request`.
- `clear(db, actor, now)`: end each assignment that is not `ended` and not `human` as `returned`,
  with the audit reason `cleared by <actor>`. A `human` assignment stays: sync makes it again from
  the GitHub assignees. The PRs go back to the pool, with no block for a reviewer.
- `move(db, cfg, id, login, actor, now)` ("Reassign"): give the assignment to the reviewer `login`,
  also over its limit. The row keeps its id, source and dispatch, and becomes `active`; its
  `active_since`, and that of its partner if active, becomes the time of the move. A `co` assignment moves only to a write
  reviewer. For another assignment, a move to a write reviewer ends its co-reviewer as `partner` and
  clears its `partner_id` (the audit row keeps the link), and a move to a reviewer with no write
  access adds one or waits for one. A move does not keep the PR from the old reviewer in later
  dispatches.
- `assign(db, cfg, repo, number, login, actor, now)`: give an open non-draft PR of the config with
  no assignment that is not ended to the reviewer `login`, also over its limit
  (`source = 'manual'`). It also assigns a PR that is not in the pool for another reason, and a PR
  that the reviewer is blocked from.

The target is a reviewer of the config that did not write the PR and has no open assignment of it.
A co-reviewer that `move` or `assign` adds is the one that step 6 of a dispatch picks, less the
write reviewers that hold an assignment of the PR and, for a move, less the old reviewer; if there
is none, the assignment waits. A move of an assignment of a repository that is not in `[[repo]]`
is refused; a give back of it is not. A `human` assignment follows the GitHub assignees, so these
functions refuse it: change the assignee on GitHub.

### Sync

`triage_assigner.sync(db, cfg, now)` runs in one `BEGIN IMMEDIATE` transaction. For each assignment
that is not `ended`: if its reviewer is not in `[[reviewer]]` or its repository is not in `[[repo]]`,
end it (`removed`). Else apply these rules in this order; each rule sees the changes of the rules
before it:

1. The PR is closed or merged: end it (`closed` or `merged`).
2. `active`, and the reviewer has a review after `active_since`: `reviewed`. A review of the
   co-reviewer also counts for its partner, so it clears both. A review of the partner, who has no
   write access, clears only its own assignment.
3. `reviewed`, and a review request for the reviewer is after the newest review that rule 2 counts:
   `active`, and `active_since` is the time of the request. If the co-reviewer has a review after
   `active_since`, a request for one of the two brings both back. This never ends another
   assignment of the reviewer. A reviewer over the limit gets no more PRs until under it.
4. `active`, not `human`, not a draft, `expire_days` above 0, and `active_since` and `ready_at` more
   than `expire_days` days ago: end it (`expired`).

If `simulate_no_assignments` is false, also:

5. Each human assignee of an open non-draft PR who is in `[[reviewer]]`, is not the author and has
   no open assignment on it gets one (`source = 'human'`, `active`). `active_since` is the time of
   the assign event, else the time of the sync. The rules above apply to the new row first. If it
   is still `active` and that reviewer's `free` is below 0, end their active `dispatch`, then `co`,
   assignments as `returned`, until `free` is 0 or none are left. The category with the lowest share
   goes first and PRs of maintainers go last, then the lowest current weight, ties by newest
   assignment.
6. A `human` assignment whose reviewer is no longer an assignee of the PR ends (`unassigned`).

The bot does not change a `human` assignment in any other way, and does not add a co-reviewer to
it. A `manual` assignment follows rules 1 to 4 as a `dispatch` assignment does; rule 5 does not end
it.

Sync changes only assignments that are not `ended`, so it does not bring back an ended assignment. A
GitHub review request for the reviewer of an ended assignment does not bring the assignment back:
rule 3 applies only to a `reviewed` assignment, and rule 5 reads only the assignees. If that
reviewer is also a GitHub assignee of the PR, rule 5 gives them a `human` assignment at the next
sync, as for any assignee.

Each change writes an `audit` row with actor `daemon` (or the login, for a button) and a `reason`
that names the rule and the fact, for example
`rule 2: review of alice at 2026-12-17T10:00:00Z`.

## Web

A Starlette app, with Jinja2 templates (autoescape on), one CSS file and one script,
`static/app.js`, with no library and no build step. Public pages show their content without the
script. Each POST comes from the script. `triage-web --port N` serves the app with uvicorn on
`127.0.0.1`, or on the address of `--host`, and trusts the proxy headers only from `127.0.0.1`.

Pages do not cut text. Long text wraps. Long or secondary content is in a closed `<details>` whose
summary tells what it holds and how much.

### Access

- Login is the web flow of a GitHub App or an OAuth App, with no scopes, with `state` and PKCE
  (`S256`). The redirect URI is `<base_url>/auth/callback`. The callback gets the user token, reads
  `GET /user` for the login and the account ID, and drops the token. Nothing stores it.
- A user whose account ID is the `id` of a `[[reviewer]]` is a maintainer, checked at each request.
  The login does not count: after a rename, another user can take the old login. A maintainer acts as
  the `login` of the config. Any other user, or no user, gets the public view, and a 404 on a
  maintainer route. The process reads `[[reviewer]]` at start, so a change of the list needs a
  restart of the web process.
- A maintainer can turn on the public view ("Public view" on `/` and on a PR page). Until "Exit
  public view", each request of the session has no login: it gets what a visitor gets, also the 404
  on a maintainer route.
- The session is a cookie signed with `TRIAGE_SESSION_SECRET` (Starlette `SessionMiddleware`),
  `HttpOnly; SameSite=Lax`, and `Secure` if the base URL starts with `https://`. It ends
  `session_hours` after the login, also if it is in use. It holds the login, the account ID, the
  login time, the CSRF token, the public view flag, and during login the state and the PKCE verifier.
- Dev login, for local development: `triage-web --dev-login LOGIN`. Only this flag turns it on; no
  variable and no config key does. `LOGIN` must be in `[[reviewer]]`, else the process does not
  start. Each request is logged in as `LOGIN`. The process needs no app, no
  `TRIAGE_OAUTH_CLIENT_SECRET` and no `TRIAGE_SESSION_SECRET`: it makes a random session key at
  start. `/login` and `/auth/callback` give 404. The session holds only the CSRF token and the
  public view flag, and the cookie is not `Secure`. The CSRF check, the headers and the route access
  stay the same.
- Each POST needs the session's CSRF token in an `X-CSRF-Token` header, and a body of type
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
  `https://github.com/<owner>/<name>/issues/<number>`. The link holds only the config's slug and
  the integer.
- Scripts come only from `static/app.js`. No template has an inline script or an `on*` attribute.
  The script puts server text into the page only with `textContent`, with no `innerHTML`,
  `outerHTML`, `insertAdjacentHTML`, `document.write` or `eval`. The one HTML that it adds is a
  `[data-live]` region (see "Live regions").
- A number in a path above 10^18 - 1 gives 404. A path with a trailing slash gives 404.
- Each HTML page and each POST answer, also an error page, has `Cache-Control: no-store`. Each
  response has these headers:

```
Content-Security-Policy: default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' https://avatars.githubusercontent.com; connect-src 'self'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'
X-Content-Type-Options: nosniff
Referrer-Policy: same-origin
```

Each login, but not of a bot, has its avatar, which the browser gets from
`https://avatars.githubusercontent.com/<login>`. The web process does not read it. A link to `https://github.com/` has the logo of GitHub.

### Public view

Public pages get PR data only through `triage_web.views.public_pr`. The public view of a PR holds
GitHub facts (title, author with its class and count of merged PRs, state, draft flag, size and
times), the review, the public texts and fixed values: the type, the impact, the category, the
labels, and the weight with its factors and inputs. The PR page also names each reviewer with its
status, so that the author knows whom to ask for a new review. `/` and the PR page show the phase of
a classified PR (see "Review status"), and `/` names no reviewer. The labels on `/` are the run's
free tags and the path labels (`by_path`) that are in the config, less `dropped`. The label table of
the PR page has each label of the run that is in the config, also a dropped one, and each label on
GitHub. A draft gets the facts and the reviewers only. A PR with no `ok` run or with an injection
verdict gets the facts only: a dispatched PR had an `ok` run with no injection verdict, so its
reviewer would show which of the two it is. The view has no `injection`, `security` or
`serious_fix`, no transcript, no run, no queue, no dispatch and no usage data: they can reveal a
security problem.

The public texts (`triage_web.views.public_text`) are the summary, the authorship, and the values,
confidences and reasons of `type`, `webgpu`, `trivial`, `tags` and `related`. The label table has
the reasons of `tags` and `drop`. A run has them only if its schema has `authorship`: the prompt of
an older run told the model that these texts are private. The PR page and the run page show each
confidence as 1 to 3 bars, with its name on hover. A value with no bars is from a run that has no
confidence for it.

`/` also shows the category shares of the settings (`triage_web.views.shares`), which are not of a
PR.

The PR page is one layout. A maintainer gets the same parts in the same order, and more: the actions
on the reviewers, the private flags and verdicts, the runs and the history. "Automated review" and
"Related" are open at first.

The review ("Automated review") holds the findings of the newest `ok` run, the commit that the run
read, and "Outdated" if the PR has another head. Its verdict comes from the findings only: "Changes
needed" with a blocking finding, else "Minor problems", or "No findings". There is no review if the
schema of the run has no `blocking`, as in older runs.

A label chip has the color of the label on GitHub, from the `label` table. The script sets it with
`style.setProperty`, which the CSP allows.

The usage values on `/status` and in the maintainer header are text and numbers of a local tool:
they are escaped, and none is a link.

### Review status

`triage_web.views.review_status` gives the status of the reviewer of an open assignment, in the
words of GitHub. An `active` assignment is "Review requested". A `reviewed` one has the state of the
newest review of the reviewer that is not `COMMENTED`, else "Commented": as on GitHub, a comment
does not replace an approval or a request for changes. "New commits" shows if the head of the newest
review is not the head of the PR. A reviewer with no review, whose assignment the review of the
co-reviewer cleared, has no status, and "New commits" goes by the review of the co-reviewer.

Each open assignment also has a phase: "Review requested" while it is `active`, "Approved" after an
approval, else "Waiting for author". A review of the co-reviewer decides the phase of both. `/queue`
and `/queues` group the PRs of a reviewer by phase, with the drafts apart. `/` gives the phase of each
classified PR and a filter by it (`triage_web.views.review`): the first of "Review requested",
"Waiting for author" and "Approved" that a reviewer of the PR is in. An approval with no write access
alone counts as "Review requested". A PR with no open assignment is "Waiting for author" if the pool
rule says so, else "No reviewer".

### Live regions

Some regions of maintainer pages are live. Each has a `data-live` attribute with a name. Every 30 s
while the tab is visible, the script fetches the page's URL again, parses it with `DOMParser` (which
runs no script), and puts each region of the new page in place of the region of the same name. One
fetch runs at a time. It does not replace a region that has the focus, an open `<details>` or
selected text. An answer that is not 2xx, no answer, or a page that lacks a region stops the
updates, and the page says "not live". The fetch goes through the same route and access as the
page, so it gets only what the page shows to that user. Public pages have no live region, so only
maintainer pages poll, and maintainers have no rate limit. The state in the header (the daemon and
the Claude use) is live on a page whose `<main>` has a live region. A live region holds no filtered list: a
swap would drop the filter box.

The top right of each page, opposite the title, has a time: on `/` and a PR page the last read of the
repository from GitHub; on a maintainer page, but not `/`, the load or the last update of the live
regions. `/me` and the error pages have none. `/queue` and the PR page of a maintainer have the times
of both, and the "Refresh" button.

### Routes

| Route                                              | Who        | Content                                                                                                                         |
| -------------------------------------------------- | ---------- | ------------------------------------------------------------------------------------------------------------------------------- |
| `GET /`                                            | all        | The category shares, and the open PRs: a table for each category with its share, by weight, then one for the PRs that are not classified. A `refresh` older than 3 × `poll_minutes` is stale. |
| `GET /pr/{owner}/{name}/{number}`                  | all        | The public view; a maintainer also sees the private verdicts, assignments, runs and `run_state`.                                          |
| `POST /pr/{owner}/{name}/{number}/assign`          | maintainer | `triage_assigner.assign` of the PR to the `reviewer` of the body.                                                               |
| `POST /pr/{owner}/{name}/{number}/triage`          | maintainer | `triage_assigner.request_run`: a `request` row and an `audit` row (kind `request`).                                             |
| `POST /pr/{owner}/{name}/{number}/unblock/{login}` | maintainer | `triage_assigner.unblock` of the reviewer on the PR.                                                                            |
| `GET /runs`                                        | maintainer | The newest 500 runs.                                                                                                            |
| `GET /run/{id}`                                    | maintainer | One run: the exact system prompt, input and schema, the output, the transcript, the trace.                                      |
| `POST /run/{id}/dismiss-injection`                 | maintainer | `triage_assigner.dismiss_injection` of the run.                                                                                 |
| `GET /queue`                                       | maintainer | Own queue, own next dispatch, and the dispatch and assignment buttons.                                                          |
| `POST /queue/one-more`                             | maintainer | A `one_more` dispatch for oneself.                                                                                              |
| `POST /queue/fill`                                 | maintainer | A `fill` dispatch for oneself.                                                                                                  |
| `POST /assignment/{id}/give-back`                  | maintainer | `triage_assigner.give_back` of the assignment.                                                                                  |
| `POST /assignment/{id}/give-to-someone-else`       | maintainer | `triage_assigner.give_back` of the assignment, with `block`.                                                                    |
| `POST /assignment/{id}/move`                       | maintainer | `triage_assigner.move` of the assignment to the `reviewer` of the body.                                                         |
| `POST /refresh`                                    | maintainer | `facts.refresh` in the web process, then the assigner sync. The button is on `/queue` and each PR page.                        |
| `GET /status`                                      | maintainer | The system state, the daemon and its jobs, the Claude subscription use, the usage limits and the storage.                      |
| `GET /queues`                                      | maintainer | The queue of each reviewer, and their limit, time zone, refill days and pause.                                                  |
| `POST /queues/fill-all`                            | maintainer | The assigner sync, then a `fill` dispatch for each reviewer that is not paused, in the `dispatch_order`, by the logged-in maintainer. |
| `POST /queues/clear-all`                           | maintainer | `clear`: end all assignments except the `human` ones. The button asks for a second click.                                       |
| `POST /queues/reviewers`                           | maintainer | The fields of any reviewer: the body maps `login.field` to a value, with the fields of `/me` but not `theme`.                   |
| `POST /queues/{login}/fill`                        | maintainer | A `fill` dispatch for a reviewer that is not paused, by the logged-in maintainer.                                               |
| `GET /me`, `POST /me`                              | maintainer | Own `queue_limit` (0 to 50), `timezone` (an IANA name), `schedule`, `paused` (`"0"` or `"1"`) and `theme` (`system`, `light` or `dark`). |
| `GET /settings`, `POST /settings`                  | maintainer | Each setting, with a chart of the shares, and the chart and the formula of each factor.                                         |
| `GET /audit`                                       | maintainer | The newest 500 audit rows.                                                                                                      |
| `GET /dispatches`, `GET /dispatches/{id}`          | maintainer | The newest 500 dispatches; one dispatch with all its stored data and its replay result.                                         |
| `GET /security`                                    | maintainer | Open PRs whose newest `ok` run has `security.verdict` true.                                                                     |
| `GET /needs-look`                                  | maintainer | The "needs a human look" list, and the dismissed injection verdicts.                                                             |
| `GET /disagreements`                               | maintainer | Open PRs where a human label and the classification do not agree.                                                               |
| `GET /login`, `GET /auth/callback`                 | all        | The OAuth flow.                                                                                                                 |
| `POST /logout`                                     | all        | Clears the session.                                                                                                             |
| `POST /public-view/start`                          | maintainer | Turns on the public view of the session.                                                                                        |
| `POST /public-view/stop`                           | all        | Turns it off.                                                                                                                   |
| `GET /static/style.css`                            | all        | The CSS.                                                                                                                        |
| `GET /static/app.js`                               | all        | The script of each page.                                                                                                        |

### Settings

A setting change is valid only if the value is a finite number, each share is at least 0,
`queue_limit` is an integer from 0 to 50, `dispatch_hour` is an integer from 0 to 23, `expire_days`
is an integer from 0 to 3650, `max_session_percent` and `max_weekly_percent` are integers from 1 to
100, `max_concurrent_runs` is an integer from 1 to 16 (`config.MAX_CONCURRENT_RUNS`, the size of the
pool of run threads), `size_floor` is from 0 to 1, each other setting is above 0, and `author_floor`
is at most 1. `triage_assigner.limit` gives these limits, and the form fields take their `min`,
`max` and `step` from it. A change of `queue_limit` does not change the limit of a reviewer who has
a row. A POST takes a number as text of at most 9 digits before and after the point.

A `/settings` POST changes all the settings in its body in one transaction
(`triage_assigner.set_settings`), or none if one is not valid. Each changed setting writes an
`audit` row; an unchanged one writes none. `triage_assigner.set_reviewer` (`/me`, `/queues/reviewers`)
changes only the fields in the body: it reads the row, changes it and writes the `audit` row in one
transaction, so two saves of different fields at the same time both hold.

### Rate limits

Fixed windows, in memory, by client IP. An IPv6 client counts by its /64 prefix. Over a limit, the
answer is 429. Static files and unknown paths do not count.

| Limit                                                      | Config key (default)            |
| ---------------------------------------------------------- | ------------------------------- |
| `GET /login` and `GET /auth/callback` per IP per minute    | `login_per_ip_per_minute` (10)  |
| Other requests with no maintainer login, per IP per minute | `public_per_ip_per_minute` (60) |

## Config

**Config** is `config/triage.toml` in the repository: a PR changes it. **Settings** are the values
in `var/triage.sqlite`: maintainers change them in the web UI, and the audit log keeps each change.
The settings are the keys of `[defaults]` (`config.SETTINGS`: the category shares, the factor
settings, `queue_limit`, `dispatch_hour`, `expire_days`, `max_session_percent`, `max_weekly_percent`
and `max_concurrent_runs`) and each reviewer's queue limit, time zone, schedule, pause and theme.
`[defaults]` and `[[reviewer]]` give their start values; a schedule starts as `daily` and a theme as
`system`. A page with no maintainer (the
public view) and the 404 of an unknown path use `system`.
`README.md`, "What you can change", maps each file to what it controls, and `README.md`, "Run it",
lists the environment variables.

`config/triage.toml` holds `[[repo]]` (`slug`, `guidance`, `impact`, `bots`, `test_paths`,
`generated_paths`, `[[repo.tag]]`, `[[repo.path_label]]` with `label` and `paths`, `[[repo.pin]]`
with `name`, `slug`, `package` and `tag`), `[[reviewer]]` (`login`, `id`, `write`, default true, and
`timezone`, default `America/New_York`), `[defaults]`, `[web]`, and these top-level keys:

| Key                       | Default                 | Content                                                         |
| ------------------------- | ----------------------- | --------------------------------------------------------------- |
| `model`                   | `claude-sonnet-5-5`     | The model of `claude --model`.                                  |
| `effort`                  | `medium`                | `claude --effort`. The config sets `xhigh`.                     |
| `max_output_tokens`       | 64000                   | `CLAUDE_CODE_MAX_OUTPUT_TOKENS` of the CLI. A positive integer. |
| `max_thinking_tokens`     | 32000                   | `MAX_THINKING_TOKENS` of the CLI. A positive integer.           |
| `readable`                | the slugs of `[[repo]]` | The repositories that the GitHub tools can read.                |
| `poll_minutes`            | 10                      | The daemon's sleep.                                             |
| `retriage_hours`          | 24                      | See "Runs" and "Errors".                                        |
| `docs_hours`              | 24                      | See "Doc store".                                                |
| `max_runs_per_hour`       | 10                      | See "Run budget".                                               |
| `max_runs_per_day`        | 60                      | See "Run budget".                                               |
| `max_failures`            | 3                       | See "Runs".                                                     |
| `simulate_no_assignments` | true                    | Treat each PR as if it has no GitHub assignee.                  |

`[web]` has `base_url` (`TRIAGE_BASE_URL` replaces it), `github_client_id`
(`TRIAGE_OAUTH_CLIENT_ID` replaces it), `session_hours` (12), `login_per_ip_per_minute` (10) and
`public_per_ip_per_minute` (60).

The config also refuses: an `impact` other than `native`, a field of the repository that is not on
exactly one tag, a tag with a field that the repository does not have, a pin named `base`, `head`,
`deps` or like another pin, two reviewers with one login or one `id`, an `id` that is not a
positive integer, an unknown time zone, a `[defaults]` that does not have exactly the keys of
`config.SETTINGS`, a config with no `[web]`, and the label clashes of "Labels".

## Not built

- The GitHub assignee write. When writes are on, the bot will set the assignee field.
- Routing rules: which reviewer gets which kind of PR. They are not decided. The proposal: a rule in
  the config gives a label or a path to one or more owners, such as `feature: raytracing`. A PR that
  matches goes to its owners before the draw, in their queue limit. After some days with no owner,
  each reviewer can get it, so that no PR waits for one person and the knowledge spreads. A PR of an
  owner goes to the others. A rule must also read the labels on GitHub: the model mostly leaves out
  a label that the PR has.
- A private list of labels that a reviewer does not want.
- A higher priority for hand-written PRs.
- An answer to a comment that names the bot.
- The results of the earlier runs of a PR as input of its next run.
- A comparison of models and efforts on the same PRs, with a blind check of the labels that differ.
- Deployment. The web UI will run behind TLS on the operator's host.
- A message to a reviewer when a dispatch gives them a PR.
- A view of reviewed PRs with no activity.
- Better results of `search_github`: about half of its calls find nothing.

Before the launch:

- Make the open PRs with an old prompt run again, before the first `--apply`.
- Clear the assignees on GitHub, then set `simulate_no_assignments` to false.
- Set the HTTPS address and the callback URL of the GitHub App.
- Run the web process, and the tools of the model, as their own Unix users ("Known gaps").
