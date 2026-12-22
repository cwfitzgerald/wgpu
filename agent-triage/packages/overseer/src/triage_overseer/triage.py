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

from triage_core import store
from triage_core.config import FORBIDDEN_LABELS, Config, Repo, label_key
from triage_mcp import docs as mcp_docs
from triage_mcp import git as mcp_git
from triage_mcp.server import Context, Tree

from . import claude, crates, docs, document, git, github, output

log = logging.getLogger(__name__)

# The tool calls of one process. `triage_mcp.server` refuses more.
TOOL_CALL_LIMIT = 60
ERROR_LIMIT = 1000
# How the system prompt states the field value that selects each field tag.
FIELD_TEXT = {
    "type.bug": "`type.value` is `bug`",
    "type.enhancement": "`type.value` is `enhancement`",
    "webgpu.true": "`webgpu.verdict` is true",
    "webgpu.false": "`webgpu.verdict` is false",
}


# The token kinds of the CLI usage that count as input in the end line of a run.
INPUT_TOKENS = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")


def tag(slug: str, number: int, run_id: int | None = None, attempt: int | None = None) -> str:
    """Return the start of each log line of a run: `owner/name#n run id attempt n:`."""
    text = f"{slug}#{number}" + (f" run {run_id}" if run_id is not None else "")
    return text + (f" attempt {attempt}" if attempt else "") + ":"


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


def labels(repo: Repo, value: dict, changed: list[str], pr_labels: list[str]) -> dict:
    """Return the labels of a run, less `applied` and `missing`. See DESIGN.md, "Labels".

    `value` is the validated output, `changed` the changed paths, and `pr_labels` the labels of
    the PR. Labels of the PR compare by `config.label_key`.
    """
    by_path = document.path_labels(repo, changed)
    selected = [repo.field_tag(f"type.{value['type']['value']}")]
    if "webgpu" in value:
        verdict = "true" if value["webgpu"]["verdict"] else "false"
        selected.append(repo.field_tag(f"webgpu.{verdict}"))
    by_model = [t["label"] for t in value["tags"]] + [t.label for t in selected]
    withheld = value["injection"]["verdict"]
    # An injection verdict withholds the drops too: the path labels stay.
    dropped = [] if withheld else [d["label"] for d in value["drop"] if d["label"] in by_path]
    have = {label_key(label) for label in pr_labels}
    # The fields that a label of the PR sets.
    on_pr = repo.fields_on(pr_labels)
    skipped = [t.label for t in selected if t.field.partition(".")[0] in on_pr]
    virtual_tags = {t.label for t in repo.tags if t.virtual}
    virtual = [label for label in by_model if label in virtual_tags]
    out = {label_key(x) for x in (*skipped, *virtual, *dropped, *(by_model if withheld else ()))}
    out |= have
    return {
        "by_path": by_path,
        "by_model": by_model,
        "withheld": withheld,
        "dropped": dropped,
        "skipped": skipped,
        "virtual": virtual,
        "new": [x for x in dict.fromkeys(by_path + by_model) if label_key(x) not in out],
    }


def send_labels(
    cfg: Config,
    client: github.Client,
    slug: str,
    node_id: str,
    new: list[str],
) -> list[str]:
    """Add the labels of `new` that the config allows and the PR does not have. Return the missing.

    The config allows the tags that are not virtual and the path labels, never one of
    `FORBIDDEN_LABELS`. A field tag does not go on if the PR has a label of the same field. The
    labels of the PR are read from GitHub just before the write. Labels compare by
    `config.label_key`.
    """
    repo = cfg.repo(slug)
    allowed = {label_key(t.label): t.label for t in repo.tags if not t.virtual}
    allowed |= {label_key(p.label): p.label for p in repo.path_labels}
    for label in FORBIDDEN_LABELS:
        allowed.pop(label_key(label), None)
    current = github.pr_labels(client, node_id)
    have = {label_key(label) for label in current}
    on_pr = repo.fields_on(current)
    have |= {
        label_key(t.label) for t in repo.tags if t.field and t.field.partition(".")[0] in on_pr
    }
    keys = [label_key(label) for label in new]
    if refused := [label for label, key in zip(new, keys, strict=True) if key not in allowed]:
        log.warning("%s: labels that the config does not allow: %r", slug, refused)
    send = [allowed[k] for k in dict.fromkeys(keys) if k in allowed and k not in have]
    return github.add_labels(client, slug, node_id, send)


def _trace(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def run(
    db: sqlite3.Connection,
    cfg: Config,
    client: github.Client,
    read_token: str,
    slug: str,
    number: int,
    trigger: str,
    apply: bool,
) -> int:
    """Make one run of PR `number` of `slug`, which has a `pr` row. Return the id of the run.

    `read_token` goes to the tools of the model. With `apply`, add the labels to the PR. A failed
    label write is logged, and the run ends `ok` with `labels.applied` false.

    A failure of this PR stores a failed run and raises `Failed`. An error that `github.stops`
    raises as it is; it stores no run, or marks the started run failed. A `ClaudeError` of the CLI
    itself, such as a lost login, stores a failed run with the error prefix `store.CLI_ERROR` and
    raises as it is.
    """
    pr = db.execute("SELECT * FROM pr WHERE repo = ? AND number = ?", (slug, number)).fetchone()
    state = {"head_sha": pr["head_sha"], "started_at": store.ts(store.now()), "run_id": None}
    try:
        run_id = _run(db, cfg, client, read_token, pr, trigger, apply, state)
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
        _log_end(db, state["run_id"])
        if cli or github.stops(e):
            raise
        raise Failed(f"{slug}#{number}: {text}") from e
    _log_end(db, run_id)
    return run_id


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
    return store.insert(db, "run", row)


def _log_end(db, run_id: int) -> None:
    """Log the end line of a run: the state, the wall time, the cost, the tokens and the error.

    The first line of the error goes as a repr: it can hold text of the CLI or of GitHub.
    """
    run = db.execute("SELECT * FROM run WHERE id = ?", (run_id,)).fetchone()
    seconds = (store.parse(run["finished_at"]) - store.parse(run["started_at"])).total_seconds()
    parts = [f"{run['status']} in {store.span(seconds)}"]
    if run["cost_usd"] is not None:
        parts.append(f"${run['cost_usd']:.2f}")
    query = "SELECT usage FROM attempt WHERE run_id = ? AND usage IS NOT NULL"
    if used := [json.loads(a["usage"]) for a in db.execute(query, (run_id,))]:
        tokens = sum(u.get(k, 0) for u in used for k in INPUT_TOKENS)
        parts.append(f"{tokens:,} tokens in, {sum(u.get('output_tokens', 0) for u in used):,} out")
    text = ", ".join(parts)
    if run["error"]:
        text += f": {run['error'].splitlines()[0]!r}"
    level = logging.INFO if run["status"] == "ok" else logging.WARNING
    log.log(level, "%s %s", tag(run["repo"], run["number"], run_id), text)


def _finish(db, run_id: int, values: dict) -> None:
    """End the run: set `values`, `finished_at` and the cost of its attempts."""
    values = values | {"finished_at": store.ts(store.now())}
    sets = ", ".join(f"{k} = ?" for k in values)
    cost = "(SELECT sum(cost_usd) FROM attempt WHERE run_id = run.id)"
    with store.write(db):
        db.execute(
            f"UPDATE run SET {sets}, cost_usd = {cost} WHERE id = ?", [*values.values(), run_id]
        )


def _attempt(
    db, run_id: int, n: int, trace: list[dict], transcript: claude.Transcript, **values
) -> None:
    row = {
        "run_id": run_id,
        "n": n,
        "transcript": store.json_text(transcript.entries),
        "tool_calls": store.json_text(trace),
    }
    store.insert(db, "attempt", row | values)


def locked_packages(git_dir: Path, base: str) -> list[dict]:
    """Return the packages of `Cargo.lock` of the base branch, or none if it is not valid."""
    lock = mcp_git.show(git_dir, base, "Cargo.lock")
    try:
        packages = tomllib.loads(lock.decode(errors="replace")).get("package", []) if lock else []
    except tomllib.TOMLDecodeError:
        return []
    return [p for p in packages if isinstance(p, dict)] if isinstance(packages, list) else []


def deps(cfg: Config, git_dir: Path, base: str) -> dict[str, tuple[Tree, str]]:
    """Return the tree `deps` of the crates of `Cargo.lock` of the base branch, and its
    description. An error of git gives no tree."""
    try:
        tree = crates.tree(cfg.var, locked_packages(git_dir, base))
    except subprocess.SubprocessError as error:
        if claude.STOP.is_set():
            raise claude.Stopped from error
        log.warning("no source of the dependencies: %s", error)
        return {}
    text = "the source of each crates.io crate in Cargo.lock of the base branch"
    return {"deps": (tree, f"{text}, in a directory <name>-<version>")} if tree else {}


def pins(cfg: Config, repo: Repo, git_dir: Path, base: str) -> dict[str, tuple[Tree, str]]:
    """Fetch each pin of `repo` that `Cargo.lock` of the base branch names.

    Return the tree and the description of each, by name. The first entry of the package in
    `Cargo.lock` is used. A pin that is not from crates.io or from the git repository of the pin,
    or that git cannot fetch, has no tree.
    """
    packages = locked_packages(git_dir, base)
    out = {}
    for pin in repo.pins:
        package = next((p for p in packages if p.get("name") == pin.package), None)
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
    db: sqlite3.Connection | None,
    cfg: Config,
    client: github.Client,
    slug: str,
    number: int,
    draft: bool = False,
) -> dict:
    """Read the PR, fetch its commits and return `{pr, base, context, diff, doc, docs}`.

    A PR that is not open fails, and a draft fails unless `draft` is true.

    `base` is the commit of the base branch that the fetch got. `docs` is the version of each doc
    that the tools can read. The overlapping PRs come from the open `pr` rows of `db`; with no
    `db`, there are none.
    """
    repo = cfg.repo(slug)
    pr = github.pull_request(client, slug, number)
    if pr is None or pr["state"] != "OPEN":
        raise Failed("the PR is not open")
    if pr["isDraft"] and not draft:
        raise Failed("the PR is a draft")
    git_dir, base = git.fetch_pr(cfg.var, slug, number, pr["baseRefName"])
    head = pr["headRefOid"]
    if base is None or not git.has_commits(git_dir, [head]):
        raise Failed("the PR changed during the fetch")
    diff = document.build_diff(repo, git_dir, base, head)
    checks = document.checks(pr)
    others = store.open_files(db, slug) if db else []
    changed = [f for f in diff["changed"] if document.file_class(repo, f) != "generated"]
    overlap = document.overlapping(number, changed, others)
    trees = {
        "base": (Tree(git_dir, base), f"{repo.slug} at the tip of {pr['baseRefName']}"),
        "head": (Tree(git_dir, head), "the head of the PR"),
    }
    trees |= deps(cfg, git_dir, base) | pins(cfg, repo, git_dir, base)
    versions = stored_docs(cfg)
    context = Context(
        slug=slug,
        number=number,
        readable=cfg.readable,
        trees={name: t for name, (t, _) in trees.items()},
        checks={c["name"]: c["job"] for c in checks if c["job"] is not None},
        store=str(docs.store_path(cfg.var)),
        docs=sorted(versions),
    )
    ci = document.ci_facts(pr, checks)
    descriptions = {name: text for name, (_, text) in trees.items()}
    doc_descriptions = {d.name: d.description for d in cfg.docs if d.name in versions}
    doc = document.build(cfg, repo, pr, diff, ci, overlap, descriptions, doc_descriptions)
    if refs := document.references(cfg, doc):
        # The facts are complete without it, so an error of one PR leaves `referenced` empty.
        with github.of_one_pr(slug, number, "read of the referenced items"):
            doc["referenced"] = github.referenced(client, refs)
    return {"pr": pr, "base": base, "context": context, "diff": diff, "doc": doc, "docs": versions}


def _run(db, cfg, client, read_token, pr_row, trigger, apply, state) -> int:
    slug, number = pr_row["repo"], pr_row["number"]
    repo = cfg.repo(slug)
    p = prepare(db, cfg, client, slug, number, draft=trigger == "manual")
    pr, diff, doc = p["pr"], p["diff"], p["doc"]
    state["head_sha"] = pr["headRefOid"]
    system = system_prompt(cfg, repo)
    schema = output.schema(repo, cfg.readable, doc["pr"]["path_labels"])
    text = document.message(doc)
    state["run_id"] = run_id = _insert(
        db,
        cfg,
        slug,
        number,
        trigger,
        state,
        {
            "base_sha": p["base"],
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
    head = pr["headRefOid"][:12]
    log.info(
        "%s start: %s, %s %s, head %s",
        tag(slug, number, run_id),
        trigger,
        cfg.model,
        cfg.effort,
        head,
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
            transcript = claude.Transcript()
            try:
                result = claude.run(
                    system,
                    text,
                    schema,
                    cfg.model,
                    cfg.effort,
                    server_args,
                    read_token,
                    transcript,
                    max_output_tokens=cfg.max_output_tokens,
                    max_thinking_tokens=cfg.max_thinking_tokens,
                )
            except claude.ClaudeError as e:
                errors = store.json_text([str(e)])
                _attempt(db, run_id, n, _trace(trace_file), transcript, errors=errors)
                raise
            trace = _trace(trace_file)
            seen = {(i["repo"], i["number"]) for t in trace for i in t["items"]}
            value, errors, cuts = output.validate(result.output, schema, doc, seen)
            _attempt(
                db,
                run_id,
                n,
                trace,
                transcript,
                raw_output=store.json_text(result.output),
                errors=store.json_text(errors),
                usage=store.json_text(result.usage),
                cost_usd=result.cost_usd,
                duration_ms=result.duration_ms,
            )
            if value is not None:
                break
            if n == 1:
                log.info(
                    "%s output not valid, attempt 2 starts: %r",
                    tag(slug, number, run_id, 1),
                    "; ".join(errors[:1]),
                )
        else:
            raise Failed("invalid output: " + "; ".join(errors[:3]))
    found = labels(repo, value, diff["changed"], doc["pr"]["labels"])
    found |= {"applied": apply, "missing": []}
    if apply:
        try:
            found["missing"] = send_labels(cfg, client, slug, pr["id"], found["new"])
        except Exception as e:
            # `daemon.apply_stored` tries again at the next poll with `--apply`.
            log.warning("%s label write failed: %r", tag(slug, number, run_id), e)
            found["applied"] = False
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
