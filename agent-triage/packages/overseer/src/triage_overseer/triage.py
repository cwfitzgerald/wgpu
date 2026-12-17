"""One run: one classification of one PR at one head commit, stored in the `run` table.

See DESIGN.md, "Runs".
"""

import hashlib
import json
import logging
import re
import sqlite3
import subprocess
import tempfile
import tomllib
from pathlib import Path

from triage_mcp import docs as mcp_docs
from triage_mcp import git as mcp_git
from triage_mcp.server import Context, Tree

from . import claude, docs, document, git, github, output, store
from .config import FORBIDDEN_LABEL, Config, Repo, label_key

log = logging.getLogger(__name__)

# The tool calls of one process. `triage_mcp.server` refuses more.
TOOL_CALL_LIMIT = 40
ERROR_LIMIT = 1000
# How the system prompt states the field value that selects each field tag.
FIELD_TEXT = {
    "type.bug": "`type.value` is `bug`",
    "type.enhancement": "`type.value` is `enhancement`",
    "webgpu.true": "`webgpu.verdict` is true",
    "webgpu.false": "`webgpu.verdict` is false",
}


class Failed(RuntimeError):
    """The run of the PR failed. Its `run` row holds the reason."""


def system_prompt(cfg: Config, repo: Repo) -> str:
    """Return the prompt, the `webgpu` rule, the free tags, the field tags and the guidance.

    A repository with `impact` gets no `webgpu` rule.
    """
    parts = [(cfg.root / "config" / "prompt.md").read_text().strip()]
    if not repo.impact:
        parts.append((cfg.root / "config" / "prompt-webgpu.md").read_text().strip())
    if repo.free_tags:
        tags = "\n".join(f"- `{t.label}`: {t.description}" for t in repo.free_tags)
        parts.append(f"## Labels\n\n{tags}")
    fields = "\n".join(
        f"- `{t.label}`, when {FIELD_TEXT[t.field]}: {t.description}" for t in repo.tags if t.field
    )
    parts.append(f"## Classification labels\n\n{fields}")
    if repo.guidance:
        guidance = (cfg.root / "config" / "guidance" / repo.guidance).read_text().strip()
        parts.append(f"## Repository guidance\n\n{guidance}")
    return "\n\n".join(parts)


def path_labels(repo: Repo, changed: list[str]) -> list[str]:
    """Return the labels of `repo.path_labels` that a path of `changed` matches."""
    return [p.label for p in repo.path_labels if any(document.matches(c, p.paths) for c in changed)]


def labels(repo: Repo, value: dict, changed: list[str], pr_labels: list[str]) -> dict:
    """Return the labels of a run, less `applied` and `missing`. See DESIGN.md, "Labels".

    `value` is the validated output, `changed` the changed paths, and `pr_labels` the labels of
    the PR. Labels of the PR compare by `config.label_key`.
    """
    by_path = path_labels(repo, changed)
    selected = [repo.field_tag(f"type.{value['type']['value']}")]
    if "webgpu" in value:
        verdict = "true" if value["webgpu"]["verdict"] else "false"
        selected.append(repo.field_tag(f"webgpu.{verdict}"))
    by_model = [t["label"] for t in value["tags"]] + [t.label for t in selected]
    withheld = value["injection"]["verdict"]
    have = {label_key(label) for label in pr_labels}
    # The fields that a label of the PR sets.
    on_pr = {t.field.partition(".")[0] for t in repo.tags if t.field and label_key(t.label) in have}
    skipped = [t.label for t in selected if t.field.partition(".")[0] in on_pr]
    virtual_tags = {t.label for t in repo.tags if t.virtual}
    virtual = [label for label in by_model if label in virtual_tags]
    dropped = {label_key(x) for x in (*skipped, *virtual, *(by_model if withheld else ()))} | have
    return {
        "by_path": by_path,
        "by_model": by_model,
        "withheld": withheld,
        "skipped": skipped,
        "virtual": virtual,
        "new": [x for x in dict.fromkeys(by_path + by_model) if label_key(x) not in dropped],
    }


def add_labels(
    cfg: Config,
    client: github.Client,
    slug: str,
    node_id: str,
    new: list[str],
    pr_labels: list[str],
) -> list[str]:
    """Add the labels of `new` that the config allows and the PR does not have. Return the missing.

    `pr_labels` are the current labels of the PR. The config allows the tags that are not virtual
    and the path labels, never `FORBIDDEN_LABEL`. A field tag does not go on if the PR has a label
    of the same field. Labels compare by `config.label_key`.
    """
    repo = cfg.repo(slug)
    allowed = {label_key(t.label): t.label for t in repo.tags if not t.virtual}
    allowed |= {label_key(p.label): p.label for p in repo.path_labels}
    allowed.pop(label_key(FORBIDDEN_LABEL), None)
    have = {label_key(label) for label in pr_labels}
    fields = [(t.field.partition(".")[0], label_key(t.label)) for t in repo.tags if t.field]
    on_pr = {field for field, key in fields if key in have}
    have |= {key for field, key in fields if field in on_pr}
    keys = [label_key(label) for label in new]
    if refused := [label for label, key in zip(new, keys, strict=True) if key not in allowed]:
        log.warning("%s: labels that the config does not allow: %r", slug, refused)
    send = [allowed[k] for k in dict.fromkeys(keys) if k in allowed and k not in have]
    return github.add_labels(client, slug, node_id, send)


def _trace(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def message(doc: dict) -> str:
    """Return the user message and `run.input` text: the JSON of `doc`, a lone surrogate as `?`."""
    return store.json_text(doc)


def run(
    db: sqlite3.Connection,
    cfg: Config,
    client: github.Client,
    read_token: str,
    slug: str,
    number: int,
    trigger: str,
    apply: bool,
    open_prs: list[dict] | None = None,
) -> int:
    """Make one run of PR `number` of `slug`, which has a `pr` row. Return the id of the run.

    `read_token` goes to the tools of the model. With `apply`, add the labels to the PR.
    `open_prs` is the output of `github.open_pr_files`, or None to read it.

    A failure of this PR stores a failed run and raises `Failed`. An error that `github.stops`
    raises as it is; it stores no run, or marks the started run failed. A `ClaudeError` of the CLI
    itself, such as a lost login, stores a failed run with the error prefix `store.CLI_ERROR` and
    raises as it is.
    """
    pr = db.execute("SELECT * FROM pr WHERE repo = ? AND number = ?", (slug, number)).fetchone()
    state = {"head_sha": pr["head_sha"], "started_at": store.ts(store.now()), "run_id": None}
    try:
        return _run(db, cfg, client, read_token, pr, trigger, apply, open_prs, state)
    except Exception as e:
        if github.stops(e) and state["run_id"] is None:
            raise
        cli = isinstance(e, claude.ClaudeError) and not isinstance(e, claude.TaskError)
        text = str(e) if isinstance(e, Failed) else f"{type(e).__name__}: {e}"
        if cli:
            text = store.CLI_ERROR + text
        finish = {"status": "failed", "error": store.clean(text[:ERROR_LIMIT])}
        if state["run_id"] is None:
            # A failure before the model process: the run has no prompt and no input.
            state["run_id"] = _insert(db, cfg, slug, number, trigger, state, finish)
        _finish(db, state["run_id"], finish)
        if cli or github.stops(e):
            raise
        raise Failed(f"{slug}#{number}: {text}") from e


def _insert(db, cfg, slug, number, trigger, state, values: dict) -> int:
    row = {
        "repo": slug,
        "number": number,
        "head_sha": state["head_sha"],
        "trigger": trigger,
        "status": "running",
        "started_at": state["started_at"],
        "model": cfg.model,
        "effort": cfg.effort,
    } | values
    with store.write(db):
        cursor = db.execute(
            f"INSERT INTO run ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})",
            list(row.values()),
        )
    return cursor.lastrowid


def _finish(db, run_id: int, values: dict) -> None:
    """End the run: set `values`, `finished_at` and the cost of its attempts."""
    values = values | {"finished_at": store.ts(store.now())}
    sets = ", ".join(f"{k} = ?" for k in values)
    cost = "(SELECT sum(cost_usd) FROM attempt WHERE run_id = run.id)"
    with store.write(db):
        db.execute(
            f"UPDATE run SET {sets}, cost_usd = {cost} WHERE id = ?", [*values.values(), run_id]
        )


def _attempt(db, run_id: int, n: int, trace: list[dict], **values) -> None:
    row = {"run_id": run_id, "n": n, "tool_calls": store.json_text(trace), "notes": "[]"} | values
    with store.write(db):
        db.execute(
            f"INSERT INTO attempt ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})",
            list(row.values()),
        )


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
        # The lock covers the resolve: another run can fetch another commit into the same ref.
        with git.locked(mirror):
            try:
                git.fetch(mirror, f"https://github.com/{pin.slug}.git", [spec])
            except subprocess.SubprocessError:
                continue
            commit = git.resolve(mirror, f"refs/pin/{pin.name}")
        if commit:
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
    doc = document.build(cfg, repo, pr, diff, ci, overlap, descriptions, doc_descriptions)
    return {"pr": pr, "context": context, "diff": diff, "doc": doc, "docs": versions}


def _run(db, cfg, client, read_token, pr_row, trigger, apply, open_prs, state) -> int:
    slug, number = pr_row["repo"], pr_row["number"]
    repo = cfg.repo(slug)
    p = prepare(cfg, client, slug, number, open_prs)
    pr, diff, doc = p["pr"], p["diff"], p["doc"]
    state["head_sha"] = pr["headRefOid"]
    system = system_prompt(cfg, repo)
    schema = output.schema(repo, cfg.readable)
    text = message(doc)
    state["run_id"] = run_id = _insert(
        db,
        cfg,
        slug,
        number,
        trigger,
        state,
        {
            "base_sha": pr["baseRefOid"],
            "prompt_sha": hashlib.sha256(system.encode()).hexdigest()[:12],
            "system_prompt": system,
            "input": text,
            "schema": json.dumps(schema),
            "trees": store.json_text(
                {name: tree.commit for name, tree in p["context"].trees.items()}
            ),
            "docs": store.json_text(p["docs"]),
        },
    )
    with tempfile.TemporaryDirectory(prefix="triage-overseer-trace-") as directory:
        trace_file = Path(directory) / "trace.jsonl"
        context_file = Path(directory) / "context.json"
        context_file.write_text(p["context"].dump())
        server_args = ["--context", str(context_file), "--trace", str(trace_file)]
        server_args += ["--limit", str(TOOL_CALL_LIMIT)]
        # Invalid output gets one more process with the same input.
        for n in (1, 2):
            trace_file.unlink(missing_ok=True)
            try:
                result = claude.run(
                    system, text, schema, cfg.model, cfg.effort, server_args, read_token
                )
            except claude.ClaudeError as e:
                _attempt(db, run_id, n, _trace(trace_file), errors=store.json_text([str(e)]))
                raise
            trace = _trace(trace_file)
            seen = {(i["repo"], i["number"]) for t in trace for i in t["items"]}
            value, errors, cuts = output.validate(result.output, schema, doc, seen)
            _attempt(
                db,
                run_id,
                n,
                trace,
                raw_output=store.json_text(result.output),
                errors=store.json_text(errors),
                notes=store.json_text(result.notes),
                usage=store.json_text(result.usage),
                cost_usd=result.cost_usd,
                duration_ms=result.duration_ms,
            )
            if value is not None:
                break
        else:
            raise Failed("invalid output: " + "; ".join(errors[:3]))
    found = labels(repo, value, diff["changed"], doc["pr"]["labels"])
    found |= {"applied": apply, "missing": []}
    if apply:
        found["missing"] = add_labels(
            cfg, client, slug, pr["id"], found["new"], doc["pr"]["labels"]
        )
    _finish(
        db,
        run_id,
        {
            "status": "ok",
            "model": result.model,
            "output": store.json_text(value),
            "cuts": store.json_text(cuts),
            "labels": store.json_text(found),
        },
    )
    return run_id
