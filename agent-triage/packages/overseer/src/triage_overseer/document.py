"""The user message of the model: the facts, the body, the conversation and the diff of one PR.

`build` makes a document of the parts, each cut to fixed limits, and `message` renders it as
sections. See DESIGN.md, "Input".
"""

import json
import re
from pathlib import Path, PurePosixPath

from triage_core import store
from triage_core.config import Config, Repo
from triage_mcp import git
from triage_mcp import github as mcp_github

from . import github

# Limits, in characters.
BODY_LIMIT = 6000
HUMAN_LIMIT = 2000
BOT_LIMIT = 300
OPEN_THREAD_LIMIT = 1000
CONVERSATION_LIMIT = 30000
DIFF_BUDGET = 200000
# The entries of `diff.omitted` in the document. A count gives all.
PATH_LIMIT = 50
# A longer path is not in `diff.omitted` or in the `shared` list of an overlapping PR. The path
# of a review thread is cut there.
PATH_CHARS = 300
CHECK_LIMIT = 30
OVERLAP_LIMIT = 10
SHARED_LIMIT = 10
REFERENCE_LIMIT = 20
# An issue or PR in PR text: its URL, `owner/name#N` or `#N`. Not in a word, such as `abc#12`,
# or in an HTML entity, such as `&#39;`.
# At most 9 digits, so the number fits a GraphQL `Int`.
REFERENCE = re.compile(
    r"(?<![\w/&#])(?:https://github\.com/([\w.-]+/[\w.-]+)/(?:issues|pull)/|([\w.-]+/[\w.-]+)?#)"
    r"([1-9]\d{0,8})(?!\w)",
    re.ASCII,
)
FAILED = {"FAILURE", "TIMED_OUT", "STARTUP_FAILURE", "ACTION_REQUIRED", "ERROR"}
# The start of each section header of the message. Text of the PR never holds it.
MARKER = "===== triage:"
# What `MARKER` becomes in text of the PR. It has no `=`, so no marker can form around it.
DEFUSED = "~~~~~ triage:"

CLASS_ORDER = {"source": 0, "test": 1, "generated": 2}
# A path in C-style quotes, as git writes a path with a quote, a backslash or a control character.
QUOTED = r'"(?:[^"\\]|\\.)*"'
# The escapes of the C-style quotes, other than `\ooo`. Other characters stand for themselves.
ESCAPES = {
    b"a": b"\a",
    b"b": b"\b",
    b"t": b"\t",
    b"n": b"\n",
    b"v": b"\v",
    b"f": b"\f",
    b"r": b"\r",
}


def clip(text: str, limit: int) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[:limit] + f"\n[... {len(text) - limit} chars cut]"


def strip_template(body: str) -> str:
    """Drop HTML comments, which in a PR body are mostly template help text."""
    return re.sub(r"<!--.*?-->", "", body or "", flags=re.DOTALL).strip()


def matches(path: str, patterns: list[str]) -> bool:
    p = PurePosixPath(path)
    return any(p.full_match(pattern) for pattern in patterns)


def file_class(repo: Repo, path: str) -> str:
    if matches(path, repo.generated_paths):
        return "generated"
    if matches(path, repo.test_paths):
        return "test"
    return "source"


def path_labels(repo: Repo, changed: list[str]) -> list[str]:
    """Return the labels of `repo.path_labels` that a path of `changed` matches."""
    return [p.label for p in repo.path_labels if any(matches(c, p.paths) for c in changed)]


def author_class(cfg: Config, repo: Repo, actor: dict | None) -> str:
    """Return `maintainer`, `bot` or `contributor` for a GraphQL actor (DESIGN.md, "PR facts")."""
    login = mcp_github.login(actor)
    if cfg.is_reviewer(login):
        return "maintainer"
    bots = {b.casefold() for b in repo.bots}
    if (actor and actor.get("__typename") == "Bot") or login.casefold() in bots:
        return "bot"
    return "contributor"


def who(cfg: Config, repo: Repo, actor: dict | None) -> dict:
    """Return `{author, author_class}` of a GraphQL actor."""
    return {"author": mcp_github.login(actor), "author_class": author_class(cfg, repo, actor)}


def conversation(cfg: Config, repo: Repo, pr: dict) -> dict:
    """Return the reviews, comments and inline threads of a PR, cut to the limits."""
    items = []
    minimized = 0
    for c in pr["comments"]["nodes"]:
        if c["isMinimized"]:
            minimized += 1
            continue
        w = who(cfg, repo, c["author"])
        limit = BOT_LIMIT if w["author_class"] == "bot" else HUMAN_LIMIT
        items.append({"kind": "comment", "at": c["createdAt"], **w, "body": clip(c["body"], limit)})
    for r in pr["reviews"]["nodes"]:
        # A COMMENTED review with no body only holds inline comments; the threads show them.
        if r["state"] == "PENDING" or (r["state"] == "COMMENTED" and not r["body"].strip()):
            continue
        w = who(cfg, repo, r["author"])
        items.append(
            {
                "kind": "review",
                "at": r["submittedAt"],
                **w,
                "state": r["state"],
                "body": clip(r["body"], BOT_LIMIT if w["author_class"] == "bot" else HUMAN_LIMIT),
            }
        )
    items.sort(key=lambda i: i["at"] or "")
    threads = []
    for t in pr["reviewThreads"]["nodes"]:
        comments = t["comments"]["nodes"]
        if t["isResolved"] or t["isOutdated"]:
            last = comments[-1] if comments else None
            threads.append(
                {
                    "path": t["path"][:PATH_CHARS],
                    "resolved": t["isResolved"],
                    "outdated": t["isOutdated"],
                    "comment_count": t["comments"]["totalCount"],
                    "last_author": mcp_github.login(last["author"]) if last else None,
                }
            )
            continue
        threads.append(
            {
                "path": t["path"][:PATH_CHARS],
                "line": t["line"] or t["originalLine"],
                "comments": [
                    {
                        "at": c["createdAt"],
                        **who(cfg, repo, c["author"]),
                        "body": clip(c["body"], OPEN_THREAD_LIMIT),
                    }
                    for c in comments
                ],
                "more_comments": t["comments"]["totalCount"] - len(comments),
            }
        )
    omitted = {
        "minimized_comments": minimized,
        "older_comments": pr["comments"]["totalCount"] - len(pr["comments"]["nodes"]),
        "older_reviews": pr["reviews"]["totalCount"] - len(pr["reviews"]["nodes"]),
        "older_threads": pr["reviewThreads"]["totalCount"] - len(pr["reviewThreads"]["nodes"]),
    }
    conv = {
        "timeline": items,
        "threads": threads,
        "omitted": {k: v for k, v in omitted.items() if v},
    }
    return _drop_oldest(conv)


def _drop_oldest(conv: dict) -> dict:
    """Over `CONVERSATION_LIMIT`, drop the oldest timeline items, then the oldest comments of open
    threads, and count them in `omitted`.
    """
    omitted = conv["omitted"]
    while len(json.dumps(conv, ensure_ascii=False)) > CONVERSATION_LIMIT and conv["timeline"]:
        conv["timeline"].pop(0)
        omitted["dropped_timeline_items"] = omitted.get("dropped_timeline_items", 0) + 1
    while len(json.dumps(conv, ensure_ascii=False)) > CONVERSATION_LIMIT:
        open_threads = [t for t in conv["threads"] if t.get("comments")]
        if not open_threads:
            break
        min(open_threads, key=lambda t: t["comments"][0]["at"])["comments"].pop(0)
        omitted["dropped_thread_comments"] = omitted.get("dropped_thread_comments", 0) + 1
    return conv


def unquote(text: str) -> str:
    """Return a path of a diff header with the C-style quotes of git removed, if it has them."""
    if not re.fullmatch(QUOTED, text):
        return text

    def escape(m: re.Match) -> bytes:
        e = m[1]
        return bytes([int(e, 8)]) if len(e) == 3 else ESCAPES.get(e, e)

    return re.sub(rb"\\([0-3][0-7]{2}|.)", escape, text[1:-1].encode()).decode(errors="replace")


def _path(head: str) -> str | None:
    """Return the new path from the header lines of one file of `git diff`, or None."""
    for line, prefix in ((r"\+\+\+ ", "b/"), ("rename to ", ""), ("--- ", "a/")):
        if m := re.search(f"^{line}(.*)$", head, re.MULTILINE):
            # Git ends the path with a tab if it holds a space.
            path = unquote(m[1].removesuffix("\t"))
            if path.startswith(prefix):
                return path.removeprefix(prefix)
    # With no quotes and no rename, the two paths are the same, also if they hold " b/".
    if m := re.match(r"diff --git a/(.*) b/\1$", head, re.MULTILINE):
        return m[1]
    if m := re.match(rf"diff --git (?:{QUOTED}|a/.*?) ({QUOTED}|b/.*)$", head, re.MULTILINE):
        path = unquote(m[1])
        if path.startswith("b/"):
            return path.removeprefix("b/")
    return None


def split_diff(text: str) -> list[dict]:
    """Split the output of `git diff` into files: `{path, old, patch, why, add, del}`.

    `old` is the old path of a renamed file, or None. `why` is `binary`, `unparsed` for headers
    with no path (then `path` is the first line), or None.
    """
    files = []
    for patch in re.split(r"^(?=diff --git )", text, flags=re.MULTILINE):
        if not patch.startswith("diff --git "):
            continue
        head, _, hunks = patch.partition("\n@@")
        path, why = _path(head), None
        if path is None:
            path, why = patch.partition("\n")[0][:300], "unparsed"
        elif re.search(r"^Binary files .* differ$", head, re.MULTILINE):
            why = "binary"
        renamed = re.search(r"^rename from (.*)$", head, re.MULTILINE)
        old = unquote(renamed[1]) if renamed else None
        add = delete = 0
        for line in hunks.splitlines():
            add += line.startswith("+")
            delete += line.startswith("-")
        files.append(
            {"path": path, "old": old, "patch": patch, "why": why, "add": add, "del": delete}
        )
    return files


def build_diff(repo: Repo, git_dir: Path, base: str, head: str) -> dict:
    """Return the diff of the PR from the merge base, as whole files in `DIFF_BUDGET`.

    Source files get the budget first, then test and generated files; in each class the smallest
    patch first, so that the most files fit. A file costs its patch and the JSON of its path in
    the section header. A file that does not fit, a binary file and a file with headers that do
    not parse go to `omitted`. Both lists are by class, then by path. `changed` lists the path of
    each file, and the old path of each renamed file.
    """
    files = split_diff(git.diff(git_dir, base, head))
    for f in files:
        f["class"] = file_class(repo, f["path"])
        f["cost"] = len(f["patch"]) + len(json.dumps(f["path"]))
    files.sort(key=lambda f: (CLASS_ORDER[f["class"]], f["path"]))
    used = 0
    for f in sorted(files, key=lambda f: (CLASS_ORDER[f["class"]], f["cost"])):
        f["fits"] = not f["why"] and used + f["cost"] <= DIFF_BUDGET
        used += f["cost"] if f["fits"] else 0
    kept, omitted = [], []
    for f in files:
        counts = {"path": f["path"], "class": f["class"], "add": f["add"], "del": f["del"]}
        if f["fits"]:
            kept.append({"path": f["path"], "class": f["class"], "patch": f["patch"]})
        else:
            omitted.append(counts | {"why": f["why"] or "budget"})
    loc = {c: {"add": 0, "del": 0} for c in CLASS_ORDER}
    for f in files:
        loc[f["class"]]["add"] += f["add"]
        loc[f["class"]]["del"] += f["del"]
    return {
        "complete": not omitted,
        "files": kept,
        "omitted": omitted,
        "loc": loc,
        "changed": [f["path"] for f in files] + [f["old"] for f in files if f["old"]],
    }


def checks(pr: dict) -> list[dict]:
    """Return `{name, state, job}` of each check of the PR head.

    `state` is `passed`, `failed`, `pending` or `other`. `job` is the id of the GitHub Actions
    job, or None. A name that repeats gets ` (2)`, ` (3)` and so on, so that each name is unique.
    """
    rollup = github.rollup(pr)
    out, names = [], set()
    for c in rollup["contexts"]["nodes"] if rollup else []:
        if c["__typename"] == "CheckRun":
            name, job = c["name"], None
            state = "pending" if c["status"] != "COMPLETED" else _state(c["conclusion"])
            if (c["checkSuite"]["app"] or {}).get("slug") == "github-actions":
                job = c["databaseId"]
        else:
            name, job = c["context"], None
            state = "pending" if c["state"] in ("PENDING", "EXPECTED") else _state(c["state"])
        unique, n = name, 1
        while unique in names:
            n += 1
            unique = f"{name} ({n})"
        names.add(unique)
        out.append({"name": unique, "state": state, "job": job})
    return out


def _state(conclusion: str | None) -> str:
    if conclusion == "SUCCESS":
        return "passed"
    return "failed" if conclusion in FAILED else "other"


def ci_facts(pr: dict, checks: list[dict]) -> dict:
    """Return the CI facts of the input: the state, and the names of the failed checks."""
    rollup = github.rollup(pr)
    failed = [c["name"] for c in checks if c["state"] == "failed"]
    counts = {s: sum(c["state"] == s for c in checks) for s in ("passed", "pending", "other")}
    return {
        "state": rollup["state"] if rollup else None,
        "failed": failed[:CHECK_LIMIT],
        "failed_count": len(failed),
        **counts,
    }


def overlapping(number: int, changed: list[str], open_prs: list[dict]) -> list[dict]:
    """Return the other open PRs that change a file that this PR changes, most shared first."""
    mine = set(changed)
    out = []
    for p in open_prs:
        shared = sorted(mine & set(p["files"]))
        if p["number"] != number and shared:
            entry = {k: p[k] for k in ("number", "title", "draft", "author")}
            listed = [s for s in shared if len(s) <= PATH_CHARS][:SHARED_LIMIT]
            out.append(entry | {"shared_count": len(shared), "shared": listed})
    out.sort(key=lambda p: (-p["shared_count"], p["number"]))
    return out[:OVERLAP_LIMIT]


def references(cfg: Config, doc: dict) -> list[tuple[str, int]]:
    """Return the issues and PRs of `cfg.repos` that `doc` names, at most `REFERENCE_LIMIT`.

    The items of `pr.closes` come first, then the references in the title, the body and the
    conversation of the message, in the order of the message. A bare `#N` is of the repository
    of the PR. The PR itself is not in the list.
    """
    slugs = {r.slug.casefold(): r.slug for r in cfg.repos}
    pr, conv = doc["pr"], doc["conversation"]
    found = [(slugs.get(c["repo"].casefold()), c["number"]) for c in pr["closes"]]
    texts = [pr["title"], doc["body"], *(i["body"] for i in conv["timeline"])]
    texts += [c["body"] for t in conv["threads"] for c in t.get("comments", [])]
    for text in texts:
        for m in REFERENCE.finditer(text):
            found.append((slugs.get((m[1] or m[2] or pr["repo"]).casefold()), int(m[3])))
    this = (pr["repo"], pr["number"])
    keep = [r for r in dict.fromkeys(found) if r[0] in slugs.values() and r != this]
    return keep[:REFERENCE_LIMIT]


def build(
    cfg: Config,
    repo: Repo,
    pr: dict,
    diff: dict,
    ci: dict,
    overlap: list[dict],
    trees: dict[str, str],
    docs: dict[str, str],
) -> dict:
    """Return the document of one PR, which `message` renders.

    `pr` is its GraphQL node, `diff` the output of `build_diff`, `ci` the output of `ci_facts`,
    `overlap` the output of `overlapping`, and `trees` and `docs` the description of each tree
    and doc that the tools can read. `referenced` is empty; `triage.prepare` fills it.
    """
    omitted = diff["omitted"]
    listed = [f for f in omitted if len(f["path"]) <= PATH_CHARS]
    return {
        "pr": {
            "repo": repo.slug,
            "number": pr["number"],
            "title": pr["title"],
            **who(cfg, repo, pr["author"]),
            "base_ref": pr["baseRefName"],
            "created_at": pr["createdAt"],
            "labels": [label["name"] for label in pr["labels"]["nodes"]],
            "path_labels": path_labels(repo, diff["changed"]),
            "closes": [
                {"repo": i["repository"]["nameWithOwner"], "number": i["number"]}
                for i in pr["closingIssuesReferences"]["nodes"]
            ],
            "loc": diff["loc"],
            "ci": ci,
        },
        "overlapping_prs": overlap,
        "referenced": [],
        "trees": trees,
        "docs": docs,
        "body": clip(strip_template(pr["body"]), BODY_LIMIT),
        "conversation": conversation(cfg, repo, pr),
        "diff": {
            "complete": diff["complete"],
            "files": diff["files"],
            "omitted": listed[:PATH_LIMIT],
            "omitted_count": len(omitted),
        },
    }


def defuse(text: str) -> str:
    """Return `text` with each `MARKER` replaced by `DEFUSED`."""
    return text.replace(MARKER, DEFUSED)


def _section(kind: str, meta: dict | None = None, text: str = "") -> str:
    """Return one section: the header line with ASCII JSON, then `text` with each marker defused."""
    head = MARKER + kind
    if meta is not None:
        head += " " + defuse(json.dumps(meta))
    text = defuse(text)
    if text and not text.endswith("\n"):
        text += "\n"
    return f"{head} =====\n{text}"


def message(doc: dict) -> str:
    """Return the user message and `run.input` text of `doc`, with each lone surrogate as `?`.

    Each section starts at a line that starts with `MARKER`. Only a header has the marker: each
    text and JSON value of the PR has it defused. See DESIGN.md, "Input".
    """
    conv, diff = doc["conversation"], doc["diff"]
    facts = {k: doc[k] for k in ("pr", "overlapping_prs", "referenced", "trees", "docs")}
    facts["conversation"] = {"omitted": conv["omitted"]}
    facts["diff"] = {k: diff[k] for k in ("complete", "omitted", "omitted_count")}
    parts = [
        _section("facts", text=json.dumps(facts, ensure_ascii=False, indent=2)),
        _section("body", text=doc["body"]),
    ]
    for item in conv["timeline"]:
        meta = {k: v for k, v in item.items() if k not in ("kind", "body")}
        parts.append(_section(item["kind"], meta, item["body"]))
    for t in conv["threads"]:
        if "comments" not in t:
            parts.append(_section("resolved-thread", t))
            continue
        parts.append(_section("thread", {k: v for k, v in t.items() if k != "comments"}))
        for c in t["comments"]:
            meta = {k: v for k, v in c.items() if k != "body"}
            parts.append(_section("thread-comment", meta, c["body"]))
    for f in diff["files"]:
        parts.append(_section("file", {"path": f["path"], "class": f["class"]}, f["patch"]))
    parts.append(_section("end"))
    return store.clean("".join(parts))
