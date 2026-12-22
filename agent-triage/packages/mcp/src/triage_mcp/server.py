"""The MCP server of the model's read-only tools: git reads, doc reads and GitHub reads.

`claude -p` starts it over stdio as its own process for one PR. All input here is hostile: the
model chooses only the arguments of fixed reads, and it cannot run a command, write a file or send
its own query. GitHub GraphQL reads go through `github.ReadClient`.

The git tools read trees: commits of bare mirrors that the overseer fetched, such as the base and
the head of the PR, and a pinned repository. The doc tools read the doc store (`docs.py`). The
GitHub tools read only the repositories in `readable`, and the logs of the checks of the PR head.
Each call is a line of `--trace`, which the overseer reads after the run. After `--limit` calls,
each tool returns an error.

Run: `python -I -m triage_mcp.server --context FILE --trace FILE --limit N`, with the GitHub
token in `GH_TOKEN`. The context file is the JSON of `Context`.
"""

import argparse
import json
import os
import re
import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from . import docs as doc_store
from . import git, github

READ_LINES = 400
LINE_CHARS = 300
LIST_LIMIT = 500
GREP_LIMIT = 200
# The most lines of context on each side of a match: one match, its path and its heading then fit in
# `GREP_LIMIT`.
GREP_CONTEXT = 98
# At this count of calls left or less, each result ends with the count.
CALLS_WARNING = 10
LOG_LIMIT = 50
COMMIT_CHARS = 8000
BODY_CHARS = 4000
COMMENT_CHARS = 1000
SEARCH_RESULTS = 10
# The most characters of all snippets of one search. One snippet has at most `LINE_CHARS`.
SNIPPETS_CHARS = 2000
COMMITS_LIMIT = 100
# The lines that `read_ci_log` shows before the failure, and the CI logs that the server keeps.
FAILURE_LINES = 200
LOGS_KEPT = 4
# A timestamp at the start of each line of a GitHub Actions log, and a terminal color code.
LOG_NOISE = re.compile(r"^\d{4}-\d\d-\d\dT[\d:.]+Z |\x1b\[[0-9;]*m", re.MULTILINE)
# The lines where GitHub Actions reports an error, and the end of a failed step.
LOG_ERROR = "##[error]"
LOG_FAILED = "##[error]Process completed with exit code"

KIND_QUALIFIER = {"issue": " is:issue", "pr": " is:pr", "any": ""}
# Search qualifiers that pick repositories. The server sets the repositories itself.
SCOPE = re.compile(r"(?i)(?<![\w-])-?(repo|org|user|owner):[^\s()]+")

SEARCH = """
query($q: String!, $n: Int!, $snippets: Boolean!) { search(query: $q, type: ISSUE, first: $n) {
  issueCount
  edges {
    textMatches @include(if: $snippets) { property fragment }
    node {
      __typename
      ... on Issue {
        number title issueState: state createdAt author { login } repository { nameWithOwner }
      }
      ... on PullRequest {
        number title prState: state createdAt author { login } repository { nameWithOwner }
      }
    }
  }
} }
"""

ITEM = """
query($owner: String!, $name: String!, $number: Int!) {
  repository(owner: $owner, name: $name) { issueOrPullRequest(number: $number) {
    __typename
    ... on Issue {
      number title issueState: state stateReason createdAt closedAt author { login } body
      labels(first: 20) { nodes { name } }
      comments(last: 10) { totalCount nodes { author { login } createdAt body } }
    }
    ... on PullRequest {
      number title prState: state createdAt closedAt mergedAt baseRefName author { login } body
      labels(first: 20) { nodes { name } }
      comments(last: 10) { totalCount nodes { author { login } createdAt body } }
      files(first: 100) { totalCount nodes { path } }
      closingIssuesReferences(first: 10) { nodes { number repository { nameWithOwner } } }
    }
  } }
}
"""


def scoped_query(query: str, repos: list[str]) -> str:
    """Return `query` with its repository qualifiers replaced by one `repo:` for each of `repos`."""
    query = " ".join(SCOPE.sub(" ", query).split())
    return " ".join([query, *(f"repo:{r}" for r in repos)])


def _lines(text: str, start: int, end: int | None) -> str:
    lines = text.splitlines()
    start = max(start, 1)
    if start > len(lines):
        return f"[the text has {len(lines)} lines]"
    end = len(lines) if end is None else max(end, start)
    end = min(end, start + READ_LINES - 1, len(lines))
    out = [f"{n}\t{lines[n - 1][:LINE_CHARS]}" for n in range(start, end + 1)]
    if end < len(lines):
        out.append(f"[lines {end + 1} to {len(lines)} not shown]")
    return "\n".join(out)


def _capped(lines: list[str], limit: int, more: str | None = None) -> str:
    """Return the first `limit` lines, and the line `more` if there are more. Else `[N more]`."""
    extra = [more or f"[{len(lines) - limit} more]"] if len(lines) > limit else []
    return "\n".join(lines[:limit] + extra)


def clean_log(raw: bytes) -> str:
    """Return a job log with no timestamps or color codes."""
    return LOG_NOISE.sub("", raw.decode(errors="replace").removeprefix("\ufeff"))


def failure_line(text: str) -> int:
    """Return the line of a job log where the first failed step ends, else the last error line,
    else the last line. The steps after a failed step are cleanup, and can be long."""
    lines = text.splitlines()
    failed = [n for n, line in enumerate(lines, 1) if line.startswith(LOG_FAILED)]
    errors = [n for n, line in enumerate(lines, 1) if line.startswith(LOG_ERROR)]
    return (failed or errors[-1:] or [len(lines)])[0]


def snippet(matches: list[dict]) -> str:
    """Return the text around the hits of a search result in its body and comments, on one line.

    `matches` is `textMatches` of GitHub. A search result holds the title, so a title hit is left
    out.
    """
    parts = [f"{m['property']}: {m['fragment']}" for m in matches if m["property"] != "title"]
    return " ".join(" | ".join(parts).split())


def _kind_state(node: dict) -> tuple[str, str]:
    """Return the kind, `issue` or `pr`, and the state of an issue or PR of `SEARCH` or `ITEM`."""
    kind = "pr" if node["__typename"] == "PullRequest" else "issue"
    return kind, node.get("issueState") or node.get("prState")


def item_view(node: dict) -> dict:
    """Return the fields of an issue or PR that the model sees, cut to the limits."""
    kind, state = _kind_state(node)
    out = {
        "kind": kind,
        "number": node["number"],
        "title": node["title"],
        "state": state,
        "author": github.login(node["author"]),
        "created_at": node["createdAt"],
        "closed_at": node["closedAt"],
        "labels": [label["name"] for label in node["labels"]["nodes"]],
        "body": (node["body"] or "")[:BODY_CHARS],
        "comment_count": node["comments"]["totalCount"],
        "last_comments": [
            {
                "author": github.login(c["author"]),
                "at": c["createdAt"],
                "body": c["body"][:COMMENT_CHARS],
            }
            for c in node["comments"]["nodes"]
        ],
    }
    if kind == "issue":
        out["state_reason"] = node["stateReason"]
    else:
        out |= {
            "merged_at": node["mergedAt"],
            "base_ref": node["baseRefName"],
            "file_count": node["files"]["totalCount"],
            "files": [f["path"] for f in node["files"]["nodes"]],
            "closes": [
                {"repo": i["repository"]["nameWithOwner"], "number": i["number"]}
                for i in node["closingIssuesReferences"]["nodes"]
            ],
        }
    return out


@dataclass
class Tree:
    """A commit that the git tools can read, in the git directory that has it."""

    git_dir: Path
    commit: str


@dataclass
class Context:
    """What the tools of one run can read."""

    slug: str
    number: int
    """The PR under triage, of the repository `slug`."""
    readable: list[str]
    trees: dict[str, Tree]
    """The trees by name. `base` and `head` are the base and the head of the PR."""
    checks: dict[str, int]
    """The GitHub Actions job of each check of the PR head, by check name."""
    store: str
    """The directory of the doc store."""
    docs: list[str]
    """The docs of the store that the tools can read, in the order of a search of all docs."""

    def dump(self) -> str:
        trees = {k: {"git_dir": str(t.git_dir), "commit": t.commit} for k, t in self.trees.items()}
        return json.dumps(self.__dict__ | {"trees": trees})

    @classmethod
    def load(cls, text: str) -> "Context":
        raw = json.loads(text)
        trees = {k: Tree(Path(t["git_dir"]), t["commit"]) for k, t in raw["trees"].items()}
        return cls(**raw | {"trees": trees})


def server(context: Context, client: github.ReadClient, trace: Path, limit: int) -> MCPServer:
    """Return the server."""
    app = MCPServer("harness")
    # Without a structured copy of the result, the model gets the plain text.
    tool = app.tool(structured_output=False)
    calls = 0
    # The server runs tools in worker threads.
    lock = threading.Lock()
    git_dir = context.trees["head"].git_dir
    base, head = context.trees["base"].commit, context.trees["head"].commit

    store = Path(context.store)
    all_docs = context.docs

    def doc_of(name: str) -> str:
        if name not in context.docs:
            raise ValueError(f"no doc {name!r}; docs: {context.docs}")
        return name

    def tree_of(name: str) -> Tree:
        if name not in context.trees:
            raise ValueError(f"no tree {name!r}; trees: {sorted(context.trees)}")
        return context.trees[name]

    @lru_cache(LOGS_KEPT)
    def log_of(check: str) -> str:
        if check not in context.checks:
            raise ValueError(f"no GitHub Actions log for {check!r}")
        return clean_log(github.job_log(client, context.slug, context.checks[check]))

    def record(tool: str, args: dict, result: str, items=(), error: str | None = None) -> str:
        entry = {"tool": tool, "args": args, "chars": len(result), "items": list(items)}
        if error:
            entry["error"] = error
        with lock, trace.open("a") as f:
            f.write(json.dumps(entry) + "\n")
        return result

    def call(tool: str, args: dict, body) -> str:
        """Run `body`, which returns `(text, items)`, and record the call.

        An error goes to the model as the text of a `ToolError`.
        """
        nonlocal calls
        with lock:
            calls += 1
            left = limit - calls
        note = f"\n[tool calls left: {left}]" if 0 <= left <= CALLS_WARNING else ""
        try:
            if left < 0:
                raise ToolError(f"The {limit} tool calls are spent. Give your answer now.")
            text, items = body()
        except Exception as e:
            message = str(e)[:300] or type(e).__name__
            record(tool, args, "", error=message)
            raise ToolError(message + note) from e
        record(tool, args, text, items)
        return text + note

    @tool
    def read_file(tree: str, path: str, start_line: int = 1, end_line: int | None = None) -> str:
        """Read lines of a file of a tree, such as the code around a hunk of the diff.

        `tree` is a name of `trees` in the facts, such as `head` or `base`. `path` is relative to
        the root of the tree. At most 400 lines per call, from `start_line`. Lines are numbered. A
        file over 4 MiB is an error.
        """

        def body():
            t = tree_of(tree)
            data = git.show(t.git_dir, t.commit, path.strip("/"))
            if data is None:
                raise ValueError(f"no file {path!r} in {tree}")
            if b"\0" in data:
                return "[binary file]", ()
            return _lines(data.decode(errors="replace"), start_line, end_line), ()

        args = {"tree": tree, "path": path, "start_line": start_line, "end_line": end_line}
        return call("read_file", args, body)

    @tool
    def list_dir(tree: str, path: str = "") -> str:
        """List a directory of a tree. An empty `path` is the root.

        A directory entry ends with `/`.
        """

        def body():
            t = tree_of(tree)
            entries = git.ls_tree(t.git_dir, t.commit, path.strip("/"))
            if entries is None:
                raise ValueError(f"no directory {path!r} in {tree}")
            return _capped(entries, LIST_LIMIT), ()

        return call("list_dir", {"tree": tree, "path": path}, body)

    @tool
    def grep(tree: str, pattern: str, path: str = "", context: int = 0) -> str:
        """Search the text files of a tree for a Perl regular expression, as `git grep -P`.

        Use it to find the definition and the callers of a function or type. `path` limits the
        search to a file or directory. `(?i)` at the start ignores case. The path of a file is on a
        line above its matches, and a match is `line:text`. `context` adds lines `line-text` before
        and after each match, and `--` between groups. At most 200 lines in all.
        """

        def body():
            t = tree_of(tree)
            n = max(0, min(context, GREP_CONTEXT))
            lines = git.grep(t.git_dir, t.commit, pattern, path.strip("/"), GREP_LIMIT + 1, n)
            if not lines and not git.exists(t.git_dir, t.commit, path.strip("/")):
                raise ValueError(f"no file or directory {path!r} in {tree}")
            lines = [line[:LINE_CHARS] for line in lines]
            return _capped(lines, GREP_LIMIT, "[more matches not shown]") or "[no matches]", ()

        args = {"tree": tree, "pattern": pattern, "path": path, "context": context}
        return call("grep", args, body)

    @tool
    def git_log(tree: str, path: str = "", count: int = 20) -> str:
        """List the commits of a tree that change `path`, newest first. At most 50.

        An empty `path` is the whole tree. Each line is `sha date author: subject`.
        """

        def body():
            t = tree_of(tree)
            n = max(1, min(count, LOG_LIMIT))
            found = git.log(t.git_dir, t.commit, path.strip("/"), n)
            if not found and not git.exists(t.git_dir, t.commit, path.strip("/")):
                raise ValueError(f"no file or directory {path!r} in {tree}")
            return "\n".join(line[:LINE_CHARS] for line in found) or "[no commits]", ()

        return call("git_log", {"tree": tree, "path": path, "count": count}, body)

    @tool
    def read_doc(doc: str, file: str, start_line: int = 1, end_line: int | None = None) -> str:
        """Read lines of a file of a doc. The facts of the user message list the docs.

        At most 400 lines per call. Lines are numbered.
        """

        def body():
            text = doc_store.read(store, doc_of(doc), file.strip("/"))
            if text is None:
                raise ValueError(f"no file {file!r} in {doc}")
            return _lines(text, start_line, end_line), ()

        args = {"doc": doc, "file": file, "start_line": start_line, "end_line": end_line}
        return call("read_doc", args, body)

    @tool
    def list_doc(doc: str, path: str = "") -> str:
        """List a directory of a doc. A directory entry ends with `/`."""

        def body():
            entries = doc_store.list_dir(store, doc_of(doc), path.strip("/"))
            if entries is None:
                raise ValueError(f"no directory {path!r} in {doc}")
            return _capped(entries, LIST_LIMIT), ()

        return call("list_doc", {"doc": doc, "path": path}, body)

    @tool
    def outline_doc(doc: str, file: str, start_line: int = 1) -> str:
        """List the headings of a file of a doc, each with its line number for `read_doc`.

        At most 500 headings per call; for more, call again with `start_line`. A header file gives
        its interfaces, protocols, enums and structs.
        """

        def body():
            found = doc_store.outline(store, doc_of(doc), file.strip("/"), start_line)
            if found is None:
                raise ValueError(f"no file {file!r} in {doc}")
            lines = [line[:LINE_CHARS] for line in found]
            return _capped(lines, LIST_LIMIT) or "[no headings]", ()

        return call("outline_doc", {"doc": doc, "file": file, "start_line": start_line}, body)

    @tool
    def search_docs(pattern: str, doc: str | None = None, path: str = "", context: int = 0) -> str:
        """Search the docs for an RE2 regular expression, one line at a time. `(?i)` ignores case.

        `doc` limits the search to one doc, and `path` to a file or directory. `doc:file` is on a
        line above the matches of a file, and a match is `line:text`. A line `[line: heading]` names
        the section of the matches below it. `context` adds lines `line-text` before and after each
        match, and `--` between groups. At most 200 lines in all.
        """

        def body():
            if not all_docs:
                raise ValueError("there are no docs")
            names = all_docs if doc is None else [doc_of(doc)]
            n = max(0, min(context, GREP_CONTEXT))
            limits = GREP_LIMIT + 1, LINE_CHARS, n
            lines = doc_store.grep(store, names, path.strip("/"), pattern, *limits)
            if not lines and not any(doc_store.exists(store, d, path.strip("/")) for d in names):
                raise ValueError(f"no file or directory {path!r} in {doc or 'any doc'}")
            return _capped(lines, GREP_LIMIT, "[more matches not shown]") or "[no matches]", ()

        args = {"pattern": pattern, "doc": doc, "path": path, "context": context}
        return call("search_docs", args, body)

    @tool
    def show_commit(sha: str) -> str:
        """Show the message and the changed files of a commit of the repository of the PR.

        `sha` is 7 to 64 hex digits, such as a sha of `pr_commits` or of `git_log` on `base` or
        `head`. A commit of a tree of another repository, such as a pinned dependency, is not found.
        """

        def body():
            text = git.commit(git_dir, sha.lower())
            if text is None:
                raise ValueError(f"no commit {sha!r}")
            return text[:COMMIT_CHARS], ()

        return call("show_commit", {"sha": sha}, body)

    @tool
    def diff_file(path: str, start_line: int = 1) -> str:
        """Show the diff of the PR for one file, with 10 lines of context.

        Use it for a file of `diff.omitted`. At most 400 lines per call; for more, call again with
        `start_line`, a line of the diff.
        """

        def body():
            if path.strip("/.") == "":
                raise ValueError("give the path of one file")
            text = git.diff(git_dir, base, head, path.strip("/"))
            if not text:
                raise ValueError(f"the PR does not change {path!r}")
            return _lines(text, start_line, None), ()

        return call("diff_file", {"path": path, "start_line": start_line}, body)

    @tool
    def pr_commits() -> str:
        """List the commits of the PR, newest first, as `sha date author: subject`. At most 100.

        The trailers of the message that name a co-author or an assistant come after the subject.
        """

        def body():
            found = git.commits(git_dir, base, head, COMMITS_LIMIT)
            return "\n".join(line[:LINE_CHARS] for line in found) or "[no commits]", ()

        return call("pr_commits", {}, body)

    @tool
    def read_ci_log(check: str, start_line: int | None = None, end_line: int | None = None) -> str:
        """Read lines of the log of a GitHub Actions check of the PR head.

        `check` is the name of a check, such as one of `pr.ci.failed`. With no lines given, it shows
        the 200 lines up to the end of the first failed step. At most 400 lines per call. Lines are
        numbered.
        """

        def body():
            text, start, end = log_of(check), start_line, end_line
            if start is None and end is None:
                end = failure_line(text)
                start = end - FAILURE_LINES + 1
            return _lines(text, start or 1, end), ()

        args = {"check": check, "start_line": start_line, "end_line": end_line}
        return call("read_ci_log", args, body)

    @tool
    def grep_ci_log(check: str, pattern: str, context: int = 0) -> str:
        """Search the log of a GitHub Actions check of the PR head for an RE2 regular expression.

        `(?i)` ignores case. A match is `line:text`. `context` adds lines `line-text` before and
        after each match, and `--` between groups. At most 200 lines in all.
        """

        def body():
            n = max(0, min(context, GREP_CONTEXT))
            lines = doc_store.grep_text(log_of(check), pattern, GREP_LIMIT + 1, LINE_CHARS, n)
            return _capped(lines, GREP_LIMIT, "[more matches not shown]") or "[no matches]", ()

        return call("grep_ci_log", {"check": check, "pattern": pattern, "context": context}, body)

    @tool
    def search_github(query: str, kind: Literal["issue", "pr", "any"] = "any") -> str:
        """Search the issues and PRs of the readable repositories with GitHub search syntax.

        A result holds all the words of the query. One rare name from the code, such as
        `create_render_pipeline_async`, is best. `kind` limits the results to issues or PRs.
        Repository qualifiers are replaced. The PR under triage is left out. At most 10 results, the
        best match first. Each has a `snippet`: the text around the hits in the body and the
        comments, on one line, at most 300 characters; all snippets together stop at 2,000
        characters. Read an item with `get_issue_or_pr` when its snippet is not enough.
        """

        def body():
            q = scoped_query(query, context.readable) + KIND_QUALIFIER[kind]
            try:
                data = client.run(SEARCH, q=q, n=SEARCH_RESULTS, snippets=True)
            except github.RateLimited:
                raise
            except github.GraphQLError:
                # GitHub fails on the text matches of some queries. The search without them works.
                data = client.run(SEARCH, q=q, n=SEARCH_RESULTS, snippets=False)
            data = data["search"]
            results, left, total = [], SNIPPETS_CHARS, data["issueCount"]
            for e in data["edges"]:
                n = e and e["node"]
                repo = n and n["repository"]["nameWithOwner"]
                if repo not in context.readable:
                    continue
                if (repo, n["number"]) == (context.slug, context.number):
                    total -= 1
                    continue
                text = snippet(e.get("textMatches") or [])[: min(LINE_CHARS, left)]
                left -= len(text)
                item_kind, state = _kind_state(n)
                results.append(
                    {
                        "repo": repo,
                        "number": n["number"],
                        "kind": item_kind,
                        "title": n["title"],
                        "state": state,
                        "author": github.login(n["author"]),
                        "created_at": n["createdAt"],
                        "snippet": text,
                    }
                )
            if not results:
                return "[no results]", ()
            items = [{"repo": r["repo"], "number": r["number"]} for r in results]
            return json.dumps({"total": total, "results": results}), items

        return call("search_github", {"query": query, "kind": kind}, body)

    @tool
    def get_issue_or_pr(repo: str, number: int) -> str:
        """Read one issue or PR: its body, labels, last comments and, for a PR, its files.

        `repo` is `owner/name` of a readable repository. Not the PR under triage.
        """

        def body():
            if repo not in context.readable:
                raise ValueError(f"{repo!r} is not readable; readable: {context.readable}")
            if (repo, number) == (context.slug, context.number):
                raise ValueError("this is the PR under triage: the user message holds it")
            owner, name = repo.split("/")
            found = client.run(ITEM, owner=owner, name=name, number=number)["repository"]
            node = found and found["issueOrPullRequest"]
            if node is None:
                raise ValueError(f"{repo}#{number} does not exist")
            return json.dumps(item_view(node)), [{"repo": repo, "number": number}]

        return call("get_issue_or_pr", {"repo": repo, "number": number}, body)

    return app


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--context", type=Path, required=True)
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--limit", type=int, required=True)
    a = p.parse_args()
    client = github.ReadClient(os.environ["GH_TOKEN"])
    server(Context.load(a.context.read_text()), client, a.trace, a.limit).run("stdio")


if __name__ == "__main__":
    main()
