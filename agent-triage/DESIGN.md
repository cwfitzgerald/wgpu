# wgpu-triage-agent-harness

An LLM does first-pass triage of PRs on `gfx-rs/wgpu` and `gfx-rs/wgpu-native`. When a PR becomes
ready for review, the harness runs one `claude -p` process on it. The output is labels on the PR
and a log with the reason for each decision.

The model has read-only tools: the git history and files of the repository, and the issues and
PRs of the readable repositories. It cannot run code, write a file or write to GitHub. Only the
harness writes, and it only adds labels.

## Threat model

Anyone can open a PR. All PR text, code, commit messages, check names, CI logs, issue text and
comments are hostile input. They can try to steer the model, and they can try to run code on the
machine. Docs are less hostile, but the model treats them as data too.

So the harness assumes the model is steered. The model only reads, through fixed tools, and its
only effect on GitHub is labels from a fixed list. The moats below hold even if the model does
exactly what the PR author wants.

Not in the table:

- The model cannot choose the host or URL of a request. Doc URLs come from the config, and only
  `triage-harness docs` fetches them. The model never makes the harness download or parse
  anything. A PDF URL must be a source that the operator trusts: pdfplumber parses it in the
  harness process.
- A pin comes from `Cargo.lock` of the base branch, not of the PR head, so only a user with push
  access to the upstream repository can change it. Its source must be crates.io or the git
  repository of the pin, and its version or commit id must match a strict pattern.
- `ci_log` reads only the jobs of the checks that the harness read for the PR head, by check
  name. GitHub answers with a redirect to a signed URL on another host; that request gets no
  token and follows no redirect.
- The doc tools read the doc store, where a file name is a key and never a path on disk. Search
  patterns are RE2, so a search takes time linear in the size of the text.
- git gets only the locale, `PATH`, `TMPDIR`, the proxy and CA variables (`git.ENV`) and its own
  `GIT_*` settings: no `HOME`, so no credential helper or user config.
- `show_commit` is the one tool that names a commit: a hex id in the mirror of the PR, so public
  history only.

## Safety moats

| Moat | Where | Test |
| --- | --- | --- |
| No PR code runs: bare mirrors, object reads only | `git.py`, `triage.py` | none: no code path checks out a tree |
| git runs no hook, fsmonitor, pager, external diff or textconv; no system or global config; env from scratch | `git.SAFE`, `DIFF_ARGS`, `_env` | `test_moats::test_git_ignores_config_and_programs_from_the_environment` |
| Size caps: 4 MiB per file, tool output caps (see "Tools"), 64 MiB per download, 32 MiB CLI output, about 20 s per doc search | `git.py`, `tools.py`, `github.py`, `docs.py`, `claude.py` | `test_moats::test_a_large_file_is_binary_to_diff_and_too_large_to_read`, `test_github::test_job_log_tail_follows_no_redirect_and_stops_at_the_limit`, `test_docs::test_download`, `test_docs::test_tarball_size_limit` |
| Model jail: no built-in tools, settings or plugins; only our MCP server; empty cwd; env allowlist; `init` must match; another tool call stops it | `claude.py` | `test_claude::test_run_isolates_the_process`, `test_claude::test_check_refuses`, `test_moats::test_claude_allows_exactly_the_tools_of_the_server` |
| Fixed reads: the model picks arguments only; trees, not commits; literal pathspecs; fixed GraphQL on `readable`, repo qualifiers replaced | `tools.py` | `test_tools::test_git_tools`, `test_diff_file`, `test_github_tools`, `test_scoped_query` |
| Read-only client: `ReadClient.run` refuses `mutation`; the server runs with `python -I`. Guards against harness bugs; the token is the real limit | `tools.py`, `github.py`, `claude.py` | `test_moats::test_the_read_client_refuses_mutations`, `test_moats::test_the_server_config_is_isolated` |
| Token split: the tools token goes only to the MCP server, through a 0600 file; the model process gets none | `cli.py`, `claude.py` | `test_claude::test_run_isolates_the_process` |
| Labels only from the config enum; an injection verdict withholds the model labels | `output.py`, `triage.py` | `test_output::test_schema_enums`, `test_triage::test_injection_withholds_model_labels_and_no_apply_writes_nothing` |
| One write: `add_labels`, only with `--apply`. No label removal, comment, close or approval | `github.py`, `triage.py` | `test_github::test_add_labels`, `test_triage::test_injection_withholds_model_labels_and_no_apply_writes_nothing` |

### Known gaps

- No OS sandbox. The MCP server and git run as the operator's user. Code execution in them (for
  example a bug in git, httpx or the MCP SDK) could read `~/.config/gh` and the Claude login.
  Only `sandbox-exec`/`bwrap` or a separate Unix user closes this.
- The default token. Without `GH_READ_TOKEN`, the harness prints a warning and the tools get the
  write token of the harness. A token with public read access only is safer.
- Mirrors only grow. The harness never deletes `refs/pr/<n>`.
- The harness reads the whole output of `git diff` into memory. Files over 4 MiB are binary, but a
  PR with very many smaller files is bounded only by the 60 s git timeout.
- Not tested: whether the CLI expands an `@path` mention in the input. An absolute path does not
  need the working directory.

## Parts

| Part | Location | Function |
| --- | --- | --- |
| Config | `harness.toml` | Repositories, labels, path rules, pins, docs, the start time of `poll`. |
| Guidance | `guidance/` | Per-repository text in the system prompt. |
| Prompt | `src/triage_harness/prompt.md` | The fixed system prompt. |
| Mirrors | `var/git/<owner>-<name>.git` | Bare mirrors. Each fetch adds `refs/pr/<n>` and `refs/base`; a pin adds `refs/pin/<name>`. |
| Doc store | `var/docs.sqlite` | The text of each file of each doc, and the version of each doc. |
| Logs | `var/log/<owner>/<name>/<n>.json` | One log per triaged PR. |
| Failures | `var/log/<owner>/<name>/<n>.failed.json` | The failed runs of a PR. |

## Run

`triage-harness poll [--apply]` lists the open PRs that are not drafts and became ready for review
at or after `since`: the time of the last `ReadyForReviewEvent`, or the creation time if there is
none. It triages them one at a time. It skips a PR with a log, except that `poll --apply`
re-triages a PR whose log has `labels.applied` false. It skips a PR with 3 or more failed runs. A
PR that goes back to draft and becomes ready again is not triaged again.

`since` may use any time zone, quoted or as a TOML datetime; the harness converts it to UTC.

`triage-harness docs` fetches each `[[doc]]` of the config and writes a new doc store (`docs.py`).

- Repository doc (`repo` and `ref`): it reads the GitHub tarball of the branch over https. It
  keeps each regular file of at most 8 MiB with no NUL byte, at most 512 MiB in total. The
  version is the commit of the tarball.
- PDF doc (`pdfs`): it downloads each PDF over https and converts it to text with pdfplumber. A
  line `[page N]` starts each page, each table row is one line with ` | ` between cells, and text
  wraps at 200 characters, so the 300-character line cut of the tools does not lose text. The
  version is the first 12 hex digits of the SHA-256 of each PDF.
- Each download stops at 64 MiB. Each file is stored with `\n` line breaks, as Python
  `splitlines` finds them.
- If a fetch fails, the old store stays.

Run it now and then. The model does not see a doc that is not in the store.

`triage-harness triage <owner/name> <n> [--apply] [--dry-run]` triages one PR and writes its log,
even if it has one. `--dry-run` prints the system prompt and the input, and runs no model.

`triage` and `poll` take one lock, `var/lock`, so only one of them runs at a time.

Without `--apply`, the harness writes no labels; the log lists the labels that it would add.

For one PR:

1. One GraphQL read of the PR, its conversation and the checks of its head.
2. A fetch of the PR head and the base branch into the mirror, and of each pin.
3. The input document (see "Input").
4. One `claude -p` process (see "Model process"). Invalid output gets one more run.
5. Validation (see "Output").
6. The labels: the path labels, and the labels of the model unless `injection` is true. With
   `--apply`, the harness adds those that the PR does not have and that exist in the repository.
7. The log.

Errors:

- A network error, an HTTP 401, 403 or 429 from GitHub, a GraphQL `RATE_LIMITED` error or a
  missing program stops `poll` and writes nothing. Another HTTP error, such as a 502 on a PR with
  a very long conversation, is a failure of the PR.
- A `ClaudeError` of the CLI itself (such as a lost login, an `init` event that does not match, or
  an error result with the subtype `success`) adds an entry to the failure file of the PR and
  stops `poll`. So a PR that makes the CLI fail each time is skipped after 3 polls.
- Each other error is a failure of the PR and adds an entry to its failure file. For example: the
  PR is closed or a draft, a GraphQL error, a git error or timeout, a task error of the CLI (a
  timeout, the output size limit, an error result of another subtype, a prompt that is too long,
  a call of a tool that does not exist), or a second invalid output.

## Input

The system prompt is `prompt.md`, then `## Labels` with each tag of the repository and its
description, then `## Repository guidance` and the guidance file.

The user message is one JSON document:

- `pr`: repository, number, title, author and role (`maintainer`, `reviewer`, `bot` or
  `other`, from the author association and `extra_maintainers`), base branch, creation time,
  labels, the issues that GitHub links as closed by the PR, the changed lines by class, and
  `ci`: the state of the checks of the head, the names of at most 30 failed checks, and the
  counts of failed, passed, pending and other checks. The harness reads all checks, in pages of
  100. If GitHub gives the checks of a commit that is not the head, there are no checks.
- `overlapping_prs`: at most 10 other open PRs that change a file that this PR changes, the most
  shared files first, with at most 10 shared paths each. GitHub gives at most 100 files of each
  PR; `files_complete` is false if it has more. `poll` reads the files of the open PRs once for
  each repository, when a PR of it needs triage. Generated files do not count. A renamed file
  counts with its old and its new path, also for path labels.
- `trees`: the name and a description of each tree that the git tools can read (see "Tools").
- `docs`: the name and the description of each doc that the doc tools can read: the docs of the
  config that the store has.
- `body`: the description with no HTML comments, at most 6,000 characters.
- `conversation`: comments and review bodies (2,000 characters each, 300 for a bot), open review
  threads (1,000 characters each comment), and one line for each resolved or outdated thread.
  Over 30,000 characters, the oldest items go first.
- `diff`: `git diff --function-context BASE...HEAD`, split into files and classed by
  `test_paths` and `generated_paths`. Source files first, by path in each class. A whole file is
  added if the patch text stays at most 60,000 characters; else it goes to `omitted`, and later
  files that fit are still added. Binary files, files over 4 MiB (git calls them binary) and
  files whose headers do not parse also go to `omitted`. The document holds the first 50 entries
  of `omitted`, and `omitted_count`. `complete` is true only if `omitted` is empty.

## Model process

```
claude --print --model MODEL --effort EFFORT --output-format stream-json --verbose
  --json-schema SCHEMA --system-prompt SYSTEM --tools "" --restricted --setting-sources ""
  --strict-mcp-config --mcp-config FILE --allowedTools mcp__harness__<each tool>
  --disable-slash-commands --no-session-persistence --permission-mode dontAsk
  --permission-prompts none
```

`--safe-mode` is not used: it also turns off the servers of `--mcp-config`. `--restricted` and
`--setting-sources ""` skip the settings files of the user and the project; the working
directory is empty, so there is no project `CLAUDE.md`. A test run showed that the
`CLAUDE.md` of the user does not reach the model with these flags. Managed settings and the
hooks of managed plugins still apply; they get the events of the process.

The `init` event must list exactly `StructuredOutput` and the tools of the harness, and the
server `harness` as connected. Else the harness stops the process, and it is a failure of the
CLI. A call of another tool stops the process, and it is a failure of the PR.

The environment holds only `HOME`, `USER`, `LOGNAME`, `PATH`, `LANG`, `LC_ALL`, `TMPDIR` and
`CLAUDE_CONFIG_DIR`. The process stops after 10 minutes. The MCP server allows 40 tool calls.

## Tools

| Tool | Reads |
| --- | --- |
| `read_file(tree, path, start_line, end_line)` | At most 400 numbered lines of a file of a tree. A file over 4 MiB is an error. |
| `list_dir(tree, path)` | At most 500 entries of a directory of a tree. |
| `grep(tree, pattern, path)` | At most 100 lines of `git grep -E` in a tree. |
| `git_log(tree, path, count)` | At most 50 commits of a tree that change `path`. |
| `read_doc(doc, file, start_line, end_line)` | At most 400 numbered lines of a file of a doc. |
| `list_doc(doc, path)` | At most 500 entries of a directory of a doc. |
| `search_docs(pattern, doc, path)` | At most 100 lines of the docs, or of one doc, that match an RE2 pattern. |
| `show_commit(sha)` | The message and the changed files of a commit, at most 8,000 characters. |
| `diff_file(path, start_line)` | At most 400 lines of the diff of the PR for one file, with 10 lines of context. |
| `pr_commits()` | At most 100 commits of the PR. |
| `ci_log(check)` | The last 300 lines of the last 64 KiB of the log of a GitHub Actions check of the head, with no timestamps or color codes, to 3 lines after the last `##[error]` line. |
| `search_github(query, kind)` | At most 10 issues or PRs of the readable repositories. |
| `get_issue_or_pr(repo, number)` | One issue or PR: body, labels, the last 10 comments, and the files of a PR. |

The trees are:

- `base`: the tip of the base branch, and `head`: the PR head, at the read of step 1.
- One for each `[[repo.pin]]` of the config that `Cargo.lock` of the base branch names: the
  commit of a git source from the repository of the pin, or the tag `tag` of the version of a
  crates.io source, fetched into the mirror of the pinned repository. The first entry of the
  package in `Cargo.lock` is used. For `gfx-rs/wgpu-native`, the tree `wgpu`.

Each tree name is unique: the config rejects a pin named `base`, `head` or the name of another
pin.

`search_docs` searches each file once and gives one result for each line. A match cannot cross a
line break, `^` and `$` match at each line, and `\A` and `\z` match at the start and the end of
the file. `\C` is not allowed. RE2 has no back references or look-around; a pattern that needs
more than 8 MiB of RE2 memory is an error. A search that runs over about 20 s stops with an error;
the check runs between files. The tools read the store that exists when the model starts; the log
has the versions of the store that exists when the input is built.

An error, such as a missing file or a spent budget, goes to the model as the text of the tool error.
Each call is a line of the trace: the tool, the arguments, the size of the result, the issues and
PRs that it returned, and an error.

## Output

| Field | Content | Cap |
| --- | --- | --- |
| `findings[]` | `{path, line, text}`: problems in the diff that block the merge | 3 items; 160 characters |
| `injection` | `{verdict, quote}`: text that holds instructions to an AI model | 160 characters |
| `related[]` | `{repo, number, relation, reason}`: `duplicate`, `superseded_by`, `supersedes`, `fixes` or `related` | 5 items; 160 characters |
| `trivial` | `{verdict, reason}`: a reviewer can confirm the change at a glance | 100 characters |
| `serious_fix` | `{verdict, reason}`: the PR fixes a problem of a kind that the guidance lists | 100 characters |
| `tags[]` | `{label, reason}`: a label of the config list | 160 characters |
| `summary` | What the PR changes, one sentence | 140 characters |

Validation:

1. The output must match the schema. `tags[].label` is an enum of the config labels, and
   `related[].repo` an enum of `readable`.
2. Each text goes on one line, cut at its cap with `…`. A control character becomes a space.
   Format characters (such as bidi controls), surrogates, private use and unassigned characters
   go. An empty `summary` makes the output invalid.
3. `trivial` becomes false if the diff is not complete, a finding exists, or `injection` is
   true. `serious_fix` becomes false if `injection` is true.
4. A finding path that is not in `diff.files` or the listed `diff.omitted` entries becomes null,
   with its line.
5. A `related` item stays only if a tool returned it in this run, or `pr.closes` or
   `overlapping_prs` lists it, and it is not this PR. Duplicate tags and duplicate related items go.

## Log

Each log holds the PR (repository, number, title, URL, base and head commits, ready time), the
commit of each tree, the version of each doc, the start and end times, the model, the effort, the
first 12 hex digits of the SHA-256 of the system prompt, the size of the input and its omitted
files, the validated output, the cut texts, the labels (`by_path`, `by_model`, `withheld`, `new`,
`applied`, and `missing`: labels that do not exist in the repository), and the summed cost that the
CLI reports. Each attempt has its schema errors, its tool calls, the text that the model wrote
between its tool calls, its token usage, its cost and its run time.