"""The triage of one PR: read, build the document, run the model, validate, label and log.

See DESIGN.md, "Run".
"""

import hashlib
import json
import re
import subprocess
import tempfile
import tomllib
from datetime import UTC, datetime
from pathlib import Path

import httpx

from triage_mcp import docs as mcp_docs
from triage_mcp import git as mcp_git
from triage_mcp import github as mcp_github
from triage_mcp.server import Context, Tree

from . import claude, docs, document, git, github, output
from .config import Config, Repo

# The tool calls of one process. `triage_mcp.server` refuses more.
TOOL_CALL_LIMIT = 40
# After this count of failed runs of a PR, `poll` does not try it again.
MAX_FAILURES = 3
ERRORS_LIMIT = 300
# The HTTP status codes of GitHub that stop `poll`: they are not of one PR.
STOP_STATUS = {401, 403, 429}


class Failed(RuntimeError):
    """The triage of the PR failed. The failure log holds the reason."""


def now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def system_prompt(cfg: Config, repo: Repo) -> str:
    """Return the prompt, the labels that the model can choose, and the repository guidance."""
    parts = [(cfg.root / "config" / "prompt.md").read_text().strip()]
    if repo.tags:
        tags = "\n".join(f"- `{t.label}`: {t.description}" for t in repo.tags)
        parts.append(f"## Labels\n\n{tags}")
    if repo.guidance:
        guidance = (cfg.root / "config" / "guidance" / repo.guidance).read_text().strip()
        parts.append(f"## Repository guidance\n\n{guidance}")
    return "\n\n".join(parts)


def path_labels(repo: Repo, changed: list[str]) -> list[str]:
    """Return the labels of `repo.path_labels` that a path of `changed` matches."""
    return [p.label for p in repo.path_labels if any(document.matches(c, p.paths) for c in changed)]


def log_path(cfg: Config, slug: str, number: int) -> Path:
    return cfg.var / "log" / slug / f"{number}.json"


def failure_path(cfg: Config, slug: str, number: int) -> Path:
    return cfg.var / "log" / slug / f"{number}.failed.json"


def failures(cfg: Config, slug: str, number: int) -> list[dict]:
    path = failure_path(cfg, slug, number)
    return json.loads(path.read_text()) if path.exists() else []


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    # A lone surrogate in model text cannot be UTF-8.
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", errors="replace")
    tmp.replace(path)


def _trace(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def triage(
    cfg: Config,
    client: github.Client,
    read_token: str,
    slug: str,
    number: int,
    apply: bool,
    open_prs: list[dict] | None = None,
) -> dict:
    """Triage PR `number` of `slug` and write its log. Return the log.

    `read_token` goes to the tools of the model. With `apply`, add the labels to the PR.
    `open_prs` is the output of `github.open_pr_files`, or None to read it.

    A failure of this PR adds an entry to its failure file and raises `Failed`. A network error, a
    GitHub rate limit, a status of `STOP_STATUS` or a missing program writes nothing and raises as
    it is. A `ClaudeError` of the CLI itself, such as a lost login, adds an entry and raises as it
    is.
    """
    try:
        return _triage(cfg, client, read_token, slug, number, apply, open_prs)
    except (httpx.TransportError, mcp_github.RateLimited, FileNotFoundError):
        raise
    except httpx.HTTPStatusError as e:
        # A 5xx can be of this PR: GitHub can time out on a PR with a very long conversation.
        if e.response.status_code in STOP_STATUS:
            raise
        reason = e
    # Anything else counts as a failure of this PR, such as a git timeout on a huge diff.
    except Exception as e:
        reason = e
    text = str(reason) if isinstance(reason, Failed) else f"{type(reason).__name__}: {reason}"
    entry = {"at": now(), "reason": text[:1000]}
    _write(failure_path(cfg, slug, number), [*failures(cfg, slug, number), entry])
    if isinstance(reason, claude.ClaudeError) and not isinstance(reason, claude.TaskError):
        raise reason
    raise Failed(f"{slug}#{number}: {reason}") from reason


def pins(cfg: Config, repo: Repo, git_dir: Path, base: str) -> dict[str, tuple[Tree, str]]:
    """Fetch each pin of `repo` that `Cargo.lock` of the base branch names.

    Return the tree and the description of each, by name. The first entry of the package in
    `Cargo.lock` is used. A pin that is not from crates.io or from the git repository of the pin,
    or that git cannot fetch, has no tree.
    """
    lock = mcp_git.show(git_dir, base, "Cargo.lock")
    try:
        packages = tomllib.loads(lock.decode(errors="replace")).get("package", []) if lock else []
    except tomllib.TOMLDecodeError:
        return {}
    if not isinstance(packages, list):
        return {}
    out = {}
    for pin in repo.pins:
        package = next(
            (p for p in packages if isinstance(p, dict) and p.get("name") == pin.package), None
        )
        if package is None:
            continue
        source, version = str(package.get("source", "")), str(package.get("version", ""))
        url, _, sha = source.removeprefix("git+").partition("#")
        url = url.partition("?")[0].removesuffix(".git")
        if source.startswith("git+"):
            if url != f"https://github.com/{pin.slug}" or not re.fullmatch(r"[0-9a-f]{40}", sha):
                continue
            spec, what = f"+{sha}:refs/pin/{pin.name}", f"commit {sha}"
        elif source.startswith("registry+") and re.fullmatch(r"[0-9A-Za-z.+-]+", version):
            tag = pin.tag.format(version=version)
            spec, what = f"+refs/tags/{tag}:refs/pin/{pin.name}", f"tag {tag}"
        else:
            continue
        mirror = git.mirror(cfg.var, pin.slug)
        try:
            git.fetch(mirror, f"https://github.com/{pin.slug}.git", [spec])
        except subprocess.SubprocessError:
            continue
        if commit := git.resolve(mirror, f"refs/pin/{pin.name}"):
            text = f"{pin.slug} at {what}, which Cargo.lock of the base branch pins"
            out[pin.name] = (Tree(mirror, commit), text)
    return out


def trees(cfg: Config, repo: Repo, pr: dict, git_dir: Path) -> dict[str, tuple[Tree, str]]:
    """Return the trees that the tools can read, with a description of each, by name."""
    base, head = pr["baseRefOid"], pr["headRefOid"]
    out = {
        "base": (Tree(git_dir, base), f"{repo.slug} at the tip of {pr['baseRefName']}"),
        "head": (Tree(git_dir, head), "the head of the PR"),
    }
    return out | pins(cfg, repo, git_dir, base)


def stored_docs(cfg: Config) -> dict[str, str]:
    """Return the version of each doc of the config that the store has, by name."""
    db = mcp_docs.connect(docs.store_path(cfg.var))
    try:
        stored = docs.versions(db)
    finally:
        if db:
            db.close()
    return {d.name: stored[d.name] for d in cfg.docs if d.name in stored}


def prepare(
    cfg: Config, client: github.Client, slug: str, number: int, open_prs: list[dict] | None
) -> dict:
    """Read the PR, fetch its commits and return `{pr, context, diff, doc, docs}`.

    `docs` is the version of each doc that the tools can read.

    `open_prs` is the output of `github.open_pr_files`, or None to read it.
    """
    repo = cfg.repo(slug)
    pr = github.pull_request(client, slug, number)
    if pr is None or pr["state"] != "OPEN" or pr["isDraft"]:
        raise Failed("the PR is not open and ready for review")
    git_dir = git.fetch_pr(cfg.var, slug, number, pr["baseRefName"])
    base, head = pr["baseRefOid"], pr["headRefOid"]
    if not git.has_commits(git_dir, [base, head]):
        raise Failed("the PR changed during the fetch")
    diff = document.build_diff(repo, git_dir, base, head)
    checks = document.checks(pr)
    if open_prs is None:
        open_prs = github.open_pr_files(client, slug)
    changed = [f for f in diff["changed"] if document.file_class(repo, f) != "generated"]
    overlap = document.overlapping(number, changed, open_prs)
    found = trees(cfg, repo, pr, git_dir)
    versions = stored_docs(cfg)
    context = Context(
        slug=slug,
        readable=cfg.readable,
        trees={name: t for name, (t, _) in found.items()},
        checks={c["name"]: c["job"] for c in checks if c["job"] is not None},
        store=str(docs.store_path(cfg.var)),
        docs=sorted(versions),
    )
    ci = document.ci_facts(pr, checks)
    descriptions = {name: text for name, (_, text) in found.items()}
    doc_descriptions = {d.name: d.description for d in cfg.docs if d.name in versions}
    doc = document.build(repo, pr, diff, ci, overlap, descriptions, doc_descriptions)
    return {"pr": pr, "context": context, "diff": diff, "doc": doc, "docs": versions}


def _triage(
    cfg: Config,
    client: github.Client,
    read_token: str,
    slug: str,
    number: int,
    apply: bool,
    open_prs: list[dict] | None,
) -> dict:
    repo = cfg.repo(slug)
    started = now()
    p = prepare(cfg, client, slug, number, open_prs)
    pr, diff, doc = p["pr"], p["diff"], p["doc"]
    system = system_prompt(cfg, repo)
    schema = output.schema(repo, cfg.readable)
    with tempfile.TemporaryDirectory(prefix="triage-harness-trace-") as directory:
        trace_file = Path(directory) / "trace.jsonl"
        context_file = Path(directory) / "context.json"
        context_file.write_text(p["context"].dump())
        server_args = ["--context", str(context_file), "--trace", str(trace_file)]
        server_args += ["--limit", str(TOOL_CALL_LIMIT)]
        attempts = []
        # Invalid output gets one more run with the same input.
        for _ in range(2):
            trace_file.unlink(missing_ok=True)
            result = claude.run(system, doc, schema, cfg.model, cfg.effort, server_args, read_token)
            trace = _trace(trace_file)
            seen = {(i["repo"], i["number"]) for t in trace for i in t["items"]}
            value, errors, cuts = output.validate(result.output, schema, doc, seen)
            attempts.append(
                {
                    "errors": errors,
                    "tool_calls": trace,
                    "notes": result.notes,
                    "usage": result.usage,
                    "cost_usd": result.cost_usd,
                    "duration_ms": result.duration_ms,
                }
            )
            if value is not None:
                break
        else:
            raise Failed("invalid output: " + "; ".join(errors[:3])[:ERRORS_LIMIT])
    by_path = path_labels(repo, diff["changed"])
    by_model = [t["label"] for t in value["tags"]]
    # Text of the PR can steer the model. With an injection, only the path labels go on.
    withheld = value["injection"]["verdict"]
    wanted = by_path + ([] if withheld else by_model)
    new = [label for label in dict.fromkeys(wanted) if label not in doc["pr"]["labels"]]
    missing = []
    if apply and new:
        missing = github.add_labels(client, slug, pr["id"], new)
    record = {
        "repo": slug,
        "number": number,
        "title": pr["title"],
        "url": pr["url"],
        "base_sha": pr["baseRefOid"],
        "head_sha": pr["headRefOid"],
        "trees": {name: tree.commit for name, tree in p["context"].trees.items()},
        "docs": p["docs"],
        "ready_at": github.ready_at(pr),
        "started_at": started,
        "finished_at": now(),
        "model": result.model,
        "effort": cfg.effort,
        "prompt_sha": hashlib.sha256(system.encode()).hexdigest()[:12],
        "input": {
            "chars": len(json.dumps(doc, ensure_ascii=False)),
            "diff_complete": diff["complete"],
            "omitted": diff["omitted"],
        },
        "output": value,
        "cuts": cuts,
        "attempts": attempts,
        "labels": {
            "by_path": by_path,
            "by_model": by_model,
            "withheld": withheld,
            "new": new,
            "applied": apply,
            "missing": missing,
        },
        "cost_usd": sum(a["cost_usd"] or 0 for a in attempts),
    }
    _write(log_path(cfg, slug, number), record)
    return record
