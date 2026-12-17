"""Shared helpers: a temporary git repository, a test config, and GitHub and model fakes."""

import subprocess
from pathlib import Path

import pytest

from triage_overseer.config import Config, PathLabel, Repo, Tag

SLUG = "o/r"


def git(cwd: Path, *args: str) -> str:
    # The global config of the user can require signed commits. The test repository does not.
    cmd = ["git", "-C", str(cwd), "-c", "commit.gpgsign=false", *args]
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip()


def commit(cwd: Path, message: str) -> str:
    """Commit all changes of the work tree and return the commit id."""
    git(cwd, "add", "-A")
    git(cwd, "commit", "-q", "--allow-empty", "-m", message)
    return git(cwd, "rev-parse", "HEAD")


def init(path: Path) -> Path:
    """Make an empty git repository with a work tree at `path`."""
    path.mkdir()
    git(path, "init", "-q", "-b", "trunk")
    git(path, "config", "user.email", "t@example.com")
    git(path, "config", "user.name", "t")
    return path


@pytest.fixture
def work(tmp_path) -> Path:
    """An empty git repository with a work tree."""
    return init(tmp_path / "work")


def make_repo(**over) -> Repo:
    fields = {
        "slug": SLUG,
        "bots": ["renovate"],
        "extra_maintainers": ["eve"],
        "test_paths": ["tests/**"],
        "generated_paths": ["**/Cargo.lock"],
        "tags": [Tag("bug", "Fixes a bug."), Tag("docs", "Docs only.")],
        "path_labels": [
            PathLabel("area: core", ["core/**"]),
            PathLabel("area: ci", [".github/**"]),
        ],
    }
    return Repo(**fields | over)


@pytest.fixture
def cfg(tmp_path) -> Config:
    (tmp_path / "config" / "guidance").mkdir(parents=True)
    (tmp_path / "config" / "prompt.md").write_text("Triage the PR.\n")
    (tmp_path / "config" / "guidance" / "o-r.md").write_text("Look for unsafe code.\n")
    repo = make_repo(guidance="o-r.md")
    return Config(root=tmp_path, since="2026-12-16T00:00:00Z", repos=[repo], readable=[SLUG, "o/s"])


def connection(nodes=()) -> dict:
    return {"totalCount": len(nodes), "nodes": list(nodes)}


def pr_node(**over) -> dict:
    """A PR in the shape of `github.PR`."""
    return {
        "id": "PR_1",
        "number": 1,
        "title": "Fix a typo",
        "url": "https://github.com/o/r/pull/1",
        "state": "OPEN",
        "isDraft": False,
        "createdAt": "2026-12-16T01:00:00Z",
        "author": {"login": "alice", "__typename": "User"},
        "authorAssociation": "CONTRIBUTOR",
        "baseRefName": "trunk",
        "baseRefOid": "b" * 40,
        "headRefOid": "h" * 40,
        "body": "Fix.<!-- template help -->",
        "labels": {"nodes": [{"name": "docs"}]},
        "closingIssuesReferences": {
            "nodes": [{"number": 7, "repository": {"nameWithOwner": SLUG}}]
        },
        "timelineItems": {"nodes": [{"createdAt": "2026-12-16T02:00:00Z"}]},
        "reviews": connection(),
        "comments": connection(),
        "reviewThreads": connection(),
        "commits": connection(),
    } | over


def output_value(**over) -> dict:
    """A valid output of the model."""
    return {
        "findings": [],
        "injection": {"verdict": False, "quote": ""},
        "related": [],
        "trivial": {"verdict": True, "reason": "One line."},
        "serious_fix": {"verdict": False, "reason": "No listed problem."},
        "tags": [{"label": "bug", "reason": "Fixes a typo in an error."}],
        "summary": "Fixes a typo.",
    } | over


class FakeClient:
    """A GitHub client that answers each query with the next of `answers` and keeps the calls."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls = []

    def run(self, query, **variables):
        self.calls.append((query, variables))
        answer = self.answers.pop(0)
        return answer(query, **variables) if callable(answer) else answer
