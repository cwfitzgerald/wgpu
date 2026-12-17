"""The bare mirrors of the repositories, and the git reads of the harness and of its tools.

A mirror has no working tree. Nothing here checks out, builds or runs the code of a PR. Each
command runs with no external diff or text conversion, no hooks, and no automatic maintenance.
"""

import os
import re
import subprocess
import tempfile
import threading
from pathlib import Path

# The largest file that `diff` shows as text and that `show` returns.
BIG_FILE = 4 * 1024 * 1024
# The settings of each git command. No hook, fsmonitor, pager or diff program runs, and a file
# over `BIG_FILE` is binary to `diff`, so its text does not go into the diff.
SAFE = [
    *["-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false"],
    *["-c", "maintenance.auto=false", "-c", "gc.auto=0", "-c", "core.quotePath=false"],
    *["-c", "diff.external=", "-c", "core.pager=cat", "-c", f"core.bigFileThreshold={BIG_FILE}"],
]
DIFF_ARGS = ["--no-color", "--no-ext-diff", "--no-textconv", "--submodule=short", "-M"]
DIFF_ARGS += ["--src-prefix=a/", "--dst-prefix=b/"]
# The variables of the machine that git gets: the locale, and the proxy and CA of `fetch`.
ENV = ("PATH", "LANG", "LC_ALL", "TMPDIR", "HTTPS_PROXY", "https_proxy", "NO_PROXY", "no_proxy")
ENV += ("SSL_CERT_FILE", "SSL_CERT_DIR")
FETCH_FLAGS = ["--quiet", "--no-tags", "--no-write-fetch-head"]


def mirror(var: Path, slug: str) -> Path:
    return var / "git" / (slug.replace("/", "-") + ".git")


def run(
    git_dir: Path, *args: str, check: bool = True, timeout: float = 60
) -> subprocess.CompletedProcess:
    """Run git in `git_dir` with `SAFE`, and return its output as bytes."""
    cmd = ["git", *SAFE, *args]
    return subprocess.run(cmd, env=_env(git_dir), check=check, capture_output=True, timeout=timeout)


def _env(git_dir: Path) -> dict[str, str]:
    """A fresh environment: no `GIT_*` variable, token or config of the machine gets through."""
    env = {k: os.environ[k] for k in ENV if k in os.environ}
    return env | {
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_DIR": str(git_dir),
    }


def fetch(git_dir: Path, url: str, specs: list[str]) -> None:
    """Fetch `specs` from `url` into the bare mirror `git_dir`. Make the mirror if it is missing."""
    if not git_dir.exists():
        git_dir.parent.mkdir(parents=True, exist_ok=True)
        run(git_dir, "init", "-q", "--bare", str(git_dir))
    run(git_dir, "fetch", *FETCH_FLAGS, url, *specs, timeout=3600)


def fetch_pr(var: Path, slug: str, number: int, base_ref: str) -> Path:
    """Fetch the head of PR `number` and the branch `base_ref` into the mirror of `slug`.

    Return the path of the mirror. The first fetch gets the whole history.
    """
    git_dir = mirror(var, slug)
    specs = [f"+refs/pull/{number}/head:refs/pr/{number}", f"+refs/heads/{base_ref}:refs/base"]
    fetch(git_dir, f"https://github.com/{slug}.git", specs)
    return git_dir


def resolve(git_dir: Path, ref: str) -> str | None:
    """Return the commit id of `ref`, or None if the mirror does not have it."""
    if not git_dir.exists():
        return None
    out = run(git_dir, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}", check=False)
    return out.stdout.decode().strip() if out.returncode == 0 else None


def has_commits(git_dir: Path, revs: list[str]) -> bool:
    """True if the mirror has each commit of `revs`."""
    return all(
        run(git_dir, "cat-file", "-e", f"{r}^{{commit}}", check=False).returncode == 0 for r in revs
    )


def diff(git_dir: Path, base: str, head: str, path: str | None = None) -> str:
    """Return `git diff base...head` with `DIFF_ARGS`.

    With no `path`, each hunk holds its whole function. With `path`, only that file, with 10
    lines of context.
    """
    if path is None:
        args = ["--function-context", f"{base}...{head}"]
    else:
        args = ["-U10", f"{base}...{head}", "--", f":(literal){path}"]
    return run(git_dir, "diff", *DIFF_ARGS, *args).stdout.decode(errors="replace")


def show(git_dir: Path, rev: str, path: str) -> bytes | None:
    """Return the blob at `rev:path`, or None if it is not a file.

    Raise `ValueError` if the blob is larger than `BIG_FILE`.
    """
    spec = f"{rev}:{path}"
    kind = run(git_dir, "cat-file", "-t", spec, check=False)
    if kind.returncode != 0 or kind.stdout.strip() != b"blob":
        return None
    if int(run(git_dir, "cat-file", "-s", spec).stdout) > BIG_FILE:
        raise ValueError(f"{path} is larger than {BIG_FILE} bytes")
    return run(git_dir, "cat-file", "blob", spec).stdout


def ls_tree(git_dir: Path, rev: str, path: str) -> list[str] | None:
    """Return the entries of the directory `path` at `rev`, with `/` after a directory."""
    spec = f"{rev}:{path}" if path else rev
    kind = run(git_dir, "cat-file", "-t", spec, check=False)
    if kind.returncode != 0 or kind.stdout.strip() not in (b"tree", b"commit"):
        return None
    out = run(git_dir, "ls-tree", "-z", spec).stdout.decode(errors="replace")
    entries = []
    for line in filter(None, out.split("\0")):
        meta, name = line.split("\t", 1)
        entries.append(name + ("/" if meta.split()[1] == "tree" else ""))
    return entries


def grep(
    git_dir: Path, rev: str, pattern: str, path: str, limit: int, timeout: float = 60
) -> list[str]:
    """Return at most `limit` lines `path:line:text` that match the extended regex `pattern`.

    Git stops when the harness has `limit` lines, so a pattern that matches each line costs
    little. Git is stopped after `timeout` seconds.
    """
    args = ["grep", "-I", "-n", "-E", "--no-color", "-e", pattern, rev]
    if path:
        # A literal pathspec: no magic such as `:(exclude)` from the model.
        args += ["--", f":(literal){path}"]
    with (
        tempfile.TemporaryFile() as stderr,
        subprocess.Popen(
            ["git", *SAFE, *args], env=_env(git_dir), stdout=subprocess.PIPE, stderr=stderr
        ) as process,
    ):
        timer = threading.Timer(timeout, process.kill)
        timer.start()
        try:
            lines = []
            for raw in process.stdout:
                lines.append(raw.decode(errors="replace").rstrip("\n").removeprefix(f"{rev}:"))
                if len(lines) >= limit:
                    process.kill()
                    return lines
            code = process.wait()
        finally:
            timer.cancel()
        if code < 0:
            raise ValueError(f"the search took more than {timeout} seconds")
        if code not in (0, 1):
            stderr.seek(0)
            raise ValueError(stderr.read()[-300:].decode(errors="replace").strip())
    return lines


def log(git_dir: Path, rev: str, path: str, limit: int) -> list[str]:
    """Return at most `limit` commits of `rev` that change `path`, newest first."""
    args = ["log", f"--max-count={limit}", "--format=%H %as %an: %s", rev]
    if path:
        args += ["--", f":(literal){path}"]
    return run(git_dir, *args).stdout.decode(errors="replace").splitlines()


def commits(git_dir: Path, base: str, head: str, limit: int) -> list[str]:
    """Return at most `limit` commits of `head` that `base` does not have, newest first."""
    args = ["log", f"--max-count={limit}", "--format=%H %as %an: %s", head, f"^{base}"]
    return run(git_dir, *args).stdout.decode(errors="replace").splitlines()


def commit(git_dir: Path, sha: str) -> str | None:
    """Return the message and the changed files of commit `sha`, or None if there is none."""
    if not re.fullmatch(r"[0-9a-f]{7,64}", sha):
        return None
    if run(git_dir, "cat-file", "-e", f"{sha}^{{commit}}", check=False).returncode != 0:
        return None
    args = ["--stat", "--no-color", "--no-ext-diff", "--no-textconv", "--format=%H%n%an %aI%n%n%B"]
    out = run(git_dir, "show", *args, sha)
    return out.stdout.decode(errors="replace")
