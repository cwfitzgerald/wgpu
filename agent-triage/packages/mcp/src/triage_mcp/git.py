"""The git reads of the tools, and the settings and environment of each git command.

A mirror has no working tree. Nothing here checks out, builds or runs the code of a PR. Each
command runs with no external diff or text conversion, no hooks, and no automatic maintenance.
"""

import os
import re
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import BinaryIO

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
# The variables of the machine that git gets: the locale, and the proxy and CA of
# `triage_overseer.git.fetch`.
ENV = ("PATH", "LANG", "LC_ALL", "TMPDIR", "HTTPS_PROXY", "https_proxy", "NO_PROXY", "no_proxy")
ENV += ("SSL_CERT_FILE", "SSL_CERT_DIR")
# The seconds after which `grep` stops git.
GREP_TIMEOUT = 60


def run(
    git_dir: Path,
    *args: str,
    check: bool = True,
    timeout: float = 60,
    stdin: BinaryIO | None = None,
) -> subprocess.CompletedProcess:
    """Run git in `git_dir` with `SAFE`, and return its output as bytes."""
    cmd = ["git", *SAFE, *args]
    env = _env(git_dir)
    return subprocess.run(
        cmd, env=env, check=check, capture_output=True, timeout=timeout, stdin=stdin
    )


def _env(git_dir: Path) -> dict[str, str]:
    """A fresh environment: no `GIT_*` variable, token or config of the machine gets through."""
    env = {k: os.environ[k] for k in ENV if k in os.environ}
    return env | {
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_DIR": str(git_dir),
    }


def diff(git_dir: Path, base: str, head: str, path: str | None = None) -> str:
    """Return `git diff base...head` with `DIFF_ARGS`.

    With no `path`, all files, with the 3 lines of context of git. With `path`, only that file,
    with 10 lines of context.
    """
    if path is None:
        args = [f"{base}...{head}"]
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


def exists(git_dir: Path, rev: str, path: str) -> bool:
    """Whether `rev` has the file or directory `path`."""
    return run(git_dir, "cat-file", "-e", f"{rev}:{path}", check=False).returncode == 0


def grep(
    git_dir: Path,
    rev: str,
    pattern: str,
    path: str,
    limit: int,
    context: int = 0,
) -> list[str]:
    """Return at most `limit` lines `line:text` that match the Perl regex `pattern`, below a line
    with the path of their file.

    With `context`, also that many lines `line-text` before and after each match, and `--`
    between groups, as `git grep -C`. All lines count to `limit`. Git stops when the tools have
    `limit` lines, so a pattern that matches each line costs little. Git is stopped after
    `GREP_TIMEOUT` seconds.
    """
    # `-E` depends on the regex library of the system: on macOS, `\b`, `\s` and `\w` match nothing.
    args = ["grep", "-I", "-n", "-P", "--no-color", "--heading"]
    args += [f"-C{context}", "-e", pattern, rev]
    if path:
        # A literal pathspec: no magic such as `:(exclude)` from the model.
        args += ["--", f":(literal){path}"]
    with (
        tempfile.TemporaryFile() as stderr,
        subprocess.Popen(
            ["git", *SAFE, *args], env=_env(git_dir), stdout=subprocess.PIPE, stderr=stderr
        ) as process,
    ):
        timer = threading.Timer(GREP_TIMEOUT, process.kill)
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
            raise ValueError(f"the search took more than {GREP_TIMEOUT} seconds")
        if code not in (0, 1):
            stderr.seek(0)
            raise ValueError(stderr.read()[-300:].decode(errors="replace").strip())
    return lines


def log(git_dir: Path, rev: str, path: str, limit: int) -> list[str]:
    """Return at most `limit` commits of `rev` that change `path`, newest first."""
    args = ["log", f"--max-count={limit}", "--format=%H %as %an: %s", rev]
    if path:
        args += ["--", f":(literal){path}"]
    return _rows(run(git_dir, *args).stdout)


def _rows(out: bytes) -> list[str]:
    """The lines of `out`. Only a newline ends a line, so that commit text adds none."""
    return out.decode(errors="replace").removesuffix("\n").split("\n") if out else []


def commits(git_dir: Path, base: str, head: str, limit: int) -> list[str]:
    """Return at most `limit` commits of `head` that `base` does not have, newest first.

    Each has the trailers of its message that name a co-author or an assistant.
    """
    keys = "key=Co-authored-by,key=Assisted-by,key=Generated-by"
    # The space after `%` adds a space only if there is a trailer.
    line = f"--format=%H %as %an: %s% (trailers:{keys},unfold,separator=%x2C )"
    args = ["log", f"--max-count={limit}", line, head, f"^{base}"]
    return _rows(run(git_dir, *args).stdout)


def commit(git_dir: Path, sha: str) -> str | None:
    """Return the message and the changed files of commit `sha`, or None if there is none."""
    if not re.fullmatch(r"[0-9a-f]{7,64}", sha):
        return None
    if run(git_dir, "cat-file", "-e", f"{sha}^{{commit}}", check=False).returncode != 0:
        return None
    args = ["--stat", "--no-color", "--no-ext-diff", "--no-textconv", "--format=%H%n%an %aI%n%n%B"]
    out = run(git_dir, "show", *args, sha)
    return out.stdout.decode(errors="replace")
