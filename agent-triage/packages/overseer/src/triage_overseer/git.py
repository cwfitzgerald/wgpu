"""The bare mirrors of the repositories, their fetch, and the git reads of the overseer only.

The tools do not get this module. Each command runs with the settings and environment of
`triage_mcp.git.run`.
"""

from pathlib import Path

from triage_mcp.git import run

FETCH_FLAGS = ["--quiet", "--no-tags", "--no-write-fetch-head"]


def mirror(var: Path, slug: str) -> Path:
    return var / "git" / (slug.replace("/", "-") + ".git")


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
