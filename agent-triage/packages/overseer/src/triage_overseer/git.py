"""The bare mirrors of the repositories, their fetch, and the git reads of the overseer only.

The tools do not get this module. Each command runs with the settings and environment of
`triage_mcp.git.run`.
"""

import contextlib
import fcntl
import signal
import subprocess
from pathlib import Path

from triage_mcp.git import run

from . import claude

FETCH_FLAGS = ["--quiet", "--no-tags", "--no-write-fetch-head"]


def mirror(var: Path, slug: str) -> Path:
    return var / "git" / (slug.replace("/", "-") + ".git")


@contextlib.contextmanager
def locked(git_dir: Path):
    """Hold the lock of the mirror `git_dir`: an `flock` of `<git_dir>.lock`.

    Two fetches into one repository can fail on a ref lock. The lock holds across threads and
    processes, as each call opens the file again. Reads of the mirror do not take it.
    """
    git_dir.parent.mkdir(parents=True, exist_ok=True)
    with open(git_dir.with_name(git_dir.name + ".lock"), "w") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        yield


def fetch(git_dir: Path, url: str, specs: list[str]) -> None:
    """Fetch `specs` from `url` into the bare mirror `git_dir`. Make the mirror if it is missing.

    The caller holds `locked(git_dir)`. Raise `claude.Stopped` if Ctrl-C stopped the fetch, and a
    `SubprocessError` with the error of git if it failed.
    """
    if not git_dir.exists():
        run(git_dir, "init", "-q", "--bare", str(git_dir))
    try:
        run(git_dir, "fetch", *FETCH_FLAGS, url, *specs, timeout=3600)
    except subprocess.CalledProcessError as error:
        # The fetch is in the process group of the overseer, so SIGINT gets to it too.
        if claude.STOP.is_set() or error.returncode == -signal.SIGINT:
            raise claude.Stopped from error
        text = (error.stderr or b"")[-300:].decode(errors="replace").strip()
        raise subprocess.SubprocessError(f"git fetch: {text}") from error


def fetch_pr(var: Path, slug: str, number: int, base_ref: str) -> tuple[Path, str | None]:
    """Fetch the head of PR `number` and the branch `base_ref` into the mirror of `slug`.

    Return the path of the mirror and the commit of `base_ref` that the fetch got. The first fetch
    gets the whole history.
    """
    git_dir = mirror(var, slug)
    specs = [f"+refs/pull/{number}/head:refs/pr/{number}", f"+refs/heads/{base_ref}:refs/base"]
    # The lock covers the resolve: a run on another base branch can fetch it into `refs/base`.
    with locked(git_dir):
        fetch(git_dir, f"https://github.com/{slug}.git", specs)
        base = resolve(git_dir, "refs/base")
    return git_dir, base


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
