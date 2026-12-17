"""Loading of `config/triage.toml`."""

import re
import tomllib
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse


@dataclass
class Tag:
    """A label that the model can choose."""

    label: str
    description: str


@dataclass
class PathLabel:
    """A label that the harness adds if a changed file matches one of `paths`."""

    label: str
    paths: list[str]


@dataclass
class Pin:
    """A repository that the base branch pins in `Cargo.lock`. Its tree has the name `name`."""

    name: str
    slug: str
    package: str
    """The package of `Cargo.lock` whose version or commit is the pin."""
    tag: str
    """The tag of a version from a registry, with `{version}` for the version."""


@dataclass
class Doc:
    """Docs or specs that `triage-harness docs` fetches and the model reads.

    A doc is a branch of a GitHub repository (`repo` and `ref`) or a list of PDFs (`pdfs`).
    """

    name: str
    description: str
    repo: str | None = None
    """The repository as `owner/name`."""
    ref: str | None = None
    """The branch."""
    pdfs: list[str] = field(default_factory=list)
    """The https URLs of PDFs. The harness converts each to text."""

    def pdf_names(self) -> list[str]:
        """Return the file name of the text of each PDF."""
        return [PurePosixPath(urlparse(url).path).stem + ".txt" for url in self.pdfs]


@dataclass
class Repo:
    slug: str
    guidance: str | None = None
    """File in `config/guidance/` that goes into the system prompt."""
    extra_maintainers: list[str] = field(default_factory=list)
    """Maintainers that GitHub reports as `CONTRIBUTOR`."""
    bots: list[str] = field(default_factory=list)
    test_paths: list[str] = field(default_factory=list)
    generated_paths: list[str] = field(default_factory=list)
    tags: list[Tag] = field(default_factory=list)
    path_labels: list[PathLabel] = field(default_factory=list)
    pins: list[Pin] = field(default_factory=list)


@dataclass
class Config:
    root: Path
    """The directory that holds `config/triage.toml`. Relative paths resolve against it."""
    since: str
    """`poll` triages only PRs that became ready for review at or after this time."""
    repos: list[Repo]
    readable: list[str]
    """The repositories that the GitHub tools of the model can read."""
    docs: list[Doc] = field(default_factory=list)
    model: str = "claude-sonnet-5-5"
    effort: str = "medium"

    @property
    def var(self) -> Path:
        return self.root / "var"

    def repo(self, slug: str) -> Repo:
        for repo in self.repos:
            if repo.slug == slug:
                return repo
        raise SystemExit(f"unknown repository {slug!r}; known: {[r.slug for r in self.repos]}")


def find(start: Path | None = None) -> Path:
    """Return the first `config/triage.toml` in `start` or its parents."""
    start = (start or Path.cwd()).resolve()
    for directory in [start, *start.parents]:
        if (directory / "config" / "triage.toml").is_file():
            return directory / "config" / "triage.toml"
    raise SystemExit(f"no config/triage.toml in {start} or its parents")


def load(path: Path) -> Config:
    raw = tomllib.loads(path.read_text())
    repos = [
        Repo(
            slug=r["slug"],
            guidance=r.get("guidance"),
            extra_maintainers=r.get("extra_maintainers", []),
            bots=r.get("bots", []),
            test_paths=r.get("test_paths", []),
            generated_paths=r.get("generated_paths", []),
            tags=[Tag(t["label"], t["description"]) for t in r.get("tag", [])],
            path_labels=[PathLabel(p["label"], p["paths"]) for p in r.get("path_label", [])],
            pins=[Pin(**p) for p in r.get("pin", [])],
        )
        for r in raw.get("repo", [])
    ]
    since = raw["since"]
    if isinstance(since, str):  # TOML reads an unquoted time as a `datetime`.
        since = datetime.fromisoformat(since)
    if not isinstance(since, datetime) or since.utcoffset() is None:
        raise SystemExit("since must be a time with a zone, such as 2026-12-16T00:00:00Z")
    docs = [Doc(**d) for d in raw.get("doc", [])]
    for doc in docs:
        if bool(doc.repo) == bool(doc.pdfs) or bool(doc.repo) != bool(doc.ref):
            raise SystemExit(f"doc {doc.name}: give repo and ref, or pdfs")
        if doc.repo and not re.fullmatch(r"[\w.-]+/[\w.-]+", doc.repo):
            raise SystemExit(f"doc {doc.name}: repo must be owner/name")
        names = set(doc.pdf_names())
        https = all(url.startswith("https://") for url in doc.pdfs)
        if not https or len(names) != len(doc.pdfs) or ".txt" in names:
            raise SystemExit(f"doc {doc.name}: each PDF needs an https URL and its own file name")
    if len({d.name for d in docs}) != len(docs):
        raise SystemExit("two docs have the same name")
    for repo in repos:
        names = ["base", "head", *(p.name for p in repo.pins)]
        if len(set(names)) != len(names):
            raise SystemExit(f"{repo.slug}: a pin is named base, head or another pin")
    options = {k: raw[k] for k in ("model", "effort") if k in raw}
    return Config(
        root=path.parent.parent.resolve(),
        # The form of the times of GitHub, so that a string compare is a time compare.
        since=since.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        repos=repos,
        readable=raw.get("readable", [r.slug for r in repos]),
        docs=docs,
        **options,
    )
