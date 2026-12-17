"""Loading of `config/triage.toml`. See DESIGN.md, "Config"."""

import re
import tomllib
import zoneinfo
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse

# The values of `Tag.field`. Each is on exactly one tag of each repository.
FIELDS = ("type.bug", "type.enhancement", "webgpu.true", "webgpu.false")
# The keys of `[defaults]`: the start values of the runtime settings of the assigner.
SETTINGS = (
    "draw_hour",
    "expire_days",
    "tier_maintainer_bug",
    "tier_maintainer_enhancement",
    "tier_webgpu_bug",
    "tier_webgpu_enhancement",
    "tier_native_bug",
    "tier_native_enhancement",
    "size_half",
    "author_floor",
    "author_half",
    "concurrency_half",
    "wait_days",
    "wait_cap",
)
# A label that another tool owns. The overseer never adds it.
FORBIDDEN_LABEL = "firefox: triaged"


def label_key(label: str) -> str:
    """Return the form of a label for a compare: casefolded, with each run of spaces as one."""
    return " ".join(label.split()).casefold()


@dataclass
class Tag:
    """A label of the system prompt: a free tag, which the model chooses, or a field tag."""

    label: str
    description: str
    field: str | None = None
    """One of `FIELDS` for a field tag, or None for a free tag."""
    virtual: bool = False
    """True if the label never goes to GitHub."""


@dataclass
class PathLabel:
    """A label that the overseer adds if a changed file matches one of `paths`."""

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
    """Docs or specs that `triage-overseer docs` fetches and the model reads.

    A doc is a branch of a GitHub repository (`repo` and `ref`) or a list of PDFs (`pdfs`).
    """

    name: str
    description: str
    repo: str | None = None
    """The repository as `owner/name`."""
    ref: str | None = None
    """The branch."""
    pdfs: list[str] = field(default_factory=list)
    """The https URLs of PDFs. The overseer converts each to text."""

    def pdf_names(self) -> list[str]:
        """Return the file name of the text of each PDF."""
        return [PurePosixPath(urlparse(url).path).stem + ".txt" for url in self.pdfs]


@dataclass
class Repo:
    slug: str
    guidance: str | None = None
    """File in `config/guidance/` that goes into the system prompt."""
    bots: list[str] = field(default_factory=list)
    test_paths: list[str] = field(default_factory=list)
    generated_paths: list[str] = field(default_factory=list)
    tags: list[Tag] = field(default_factory=list)
    path_labels: list[PathLabel] = field(default_factory=list)
    pins: list[Pin] = field(default_factory=list)

    @property
    def free_tags(self) -> list[Tag]:
        return [t for t in self.tags if t.field is None]

    def field_tag(self, name: str) -> Tag:
        """Return the tag whose `field` is `name`, one of `FIELDS`."""
        return next(t for t in self.tags if t.field == name)


@dataclass
class Reviewer:
    """A maintainer who reviews PRs. These are the start values of the assigner."""

    login: str
    write: bool = True
    """False if each pick of this reviewer needs a co-reviewer with write access."""
    limit: int = 3
    timezone: str = "America/New_York"


@dataclass
class Web:
    """The settings of the web process."""

    base_url: str
    github_client_id: str
    session_hours: int = 12
    draws_per_login_per_hour: int = 10
    login_per_ip_per_minute: int = 10
    public_per_ip_per_minute: int = 60


@dataclass(kw_only=True)
class Config:
    root: Path
    """The directory that holds `config/triage.toml`. Relative paths resolve against it."""
    since: str
    """PRs that became ready before this time get no run."""
    repos: list[Repo]
    readable: list[str]
    """The repositories that the GitHub tools of the model can read."""
    defaults: dict[str, float]
    """The start value of each runtime setting, by key of `SETTINGS`."""
    web: Web
    reviewers: list[Reviewer] = field(default_factory=list)
    docs: list[Doc] = field(default_factory=list)
    model: str = "claude-sonnet-5-5"
    effort: str = "medium"
    poll_minutes: int = 10
    retriage_hours: int = 24
    max_runs_per_hour: int = 10
    max_runs_per_day: int = 60
    max_failures: int = 3
    simulate_no_assignments: bool = True

    @property
    def var(self) -> Path:
        return self.root / "var"

    def repo(self, slug: str) -> Repo:
        for repo in self.repos:
            if repo.slug == slug:
                return repo
        raise SystemExit(f"unknown repository {slug!r}; known: {[r.slug for r in self.repos]}")

    def is_reviewer(self, login: str) -> bool:
        """True if `login` is in `[[reviewer]]`. Case is ignored."""
        return login.casefold() in {r.login.casefold() for r in self.reviewers}


def find(start: Path | None = None) -> Path:
    """Return the first `config/triage.toml` in `start` or its parents."""
    start = (start or Path.cwd()).resolve()
    for directory in [start, *start.parents]:
        if (directory / "config" / "triage.toml").is_file():
            return directory / "config" / "triage.toml"
    raise SystemExit(f"no config/triage.toml in {start} or its parents")


def _check_repo(repo: Repo) -> None:
    names = ["base", "head", *(p.name for p in repo.pins)]
    if len(set(names)) != len(names):
        raise SystemExit(f"{repo.slug}: a pin is named base, head or another pin")
    tags = [label_key(t.label) for t in repo.tags]
    paths = [label_key(p.label) for p in repo.path_labels]
    if label_key(FORBIDDEN_LABEL) in tags + paths:
        raise SystemExit(f"{repo.slug}: the label {FORBIDDEN_LABEL!r} is not allowed")
    if len(set(tags)) != len(tags):
        raise SystemExit(f"{repo.slug}: two tags have the same label")
    if {label_key(t.label) for t in repo.tags if t.virtual} & set(paths):
        raise SystemExit(f"{repo.slug}: a path label is the label of a virtual tag")
    fields = [t.field for t in repo.tags if t.field is not None]
    if sorted(fields) != sorted(FIELDS):
        raise SystemExit(f"{repo.slug}: each of {FIELDS} must be the field of exactly one tag")


def _check_docs(docs: list[Doc]) -> None:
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


def _check_reviewers(reviewers: list[Reviewer]) -> None:
    logins = [r.login.casefold() for r in reviewers]
    if len(set(logins)) != len(logins):
        raise SystemExit("two reviewers have the same login")
    for r in reviewers:
        if not isinstance(r.limit, int) or r.limit < 0:
            raise SystemExit(f"reviewer {r.login}: limit must be an integer of at least 0")
        try:
            zoneinfo.ZoneInfo(r.timezone)
        except (ValueError, zoneinfo.ZoneInfoNotFoundError):
            raise SystemExit(f"reviewer {r.login}: unknown time zone {r.timezone!r}") from None


def load(path: Path) -> Config:
    raw = tomllib.loads(path.read_text())
    repos = [
        Repo(
            slug=r["slug"],
            guidance=r.get("guidance"),
            bots=r.get("bots", []),
            test_paths=r.get("test_paths", []),
            generated_paths=r.get("generated_paths", []),
            tags=[Tag(**t) for t in r.get("tag", [])],
            path_labels=[PathLabel(p["label"], p["paths"]) for p in r.get("path_label", [])],
            pins=[Pin(**p) for p in r.get("pin", [])],
        )
        for r in raw.get("repo", [])
    ]
    for repo in repos:
        _check_repo(repo)
    since = raw["since"]
    if isinstance(since, str):  # TOML reads an unquoted time as a `datetime`.
        since = datetime.fromisoformat(since)
    if not isinstance(since, datetime) or since.utcoffset() is None:
        raise SystemExit("since must be a time with a zone, such as 2026-12-16T00:00:00Z")
    docs = [Doc(**d) for d in raw.get("doc", [])]
    _check_docs(docs)
    reviewers = [Reviewer(**r) for r in raw.get("reviewer", [])]
    _check_reviewers(reviewers)
    defaults = raw.get("defaults", {})
    if set(defaults) != set(SETTINGS):
        raise SystemExit(f"[defaults] must have exactly the keys {SETTINGS}")
    if "web" not in raw:
        raise SystemExit("the config has no [web] table")
    options = (
        "model",
        "effort",
        "poll_minutes",
        "retriage_hours",
        "max_runs_per_hour",
        "max_runs_per_day",
        "max_failures",
        "simulate_no_assignments",
    )
    return Config(
        root=path.parent.parent.resolve(),
        # The form of the times of GitHub, so that a string compare is a time compare.
        since=since.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        repos=repos,
        readable=raw.get("readable", [r.slug for r in repos]),
        defaults=defaults,
        web=Web(**raw["web"]),
        reviewers=reviewers,
        docs=docs,
        **{k: raw[k] for k in options if k in raw},
    )
