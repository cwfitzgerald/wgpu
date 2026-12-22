"""Loading of `config/triage.toml`. See DESIGN.md, "Config"."""

import re
import tomllib
import zoneinfo
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse

# The values of `Tag.field`. Each is on exactly one tag of each repository, less the `webgpu`
# fields in a repository with `impact`.
FIELDS = ("type.bug", "type.enhancement", "webgpu.true", "webgpu.false")
# The allowed values of `Repo.impact`.
IMPACTS = ("native",)
# The keys of `[defaults]`: the start values of the settings of the assigner.
SETTINGS = (
    "queue_limit",
    "dispatch_hour",
    "expire_days",
    "share_webgpu_bug",
    "share_native_bug",
    "share_webgpu_enhancement",
    "share_native_enhancement",
    "size_half",
    "size_floor",
    "author_floor",
    "author_half",
    "concurrency_half",
    "wait_days",
    "wait_cap",
    "max_session_percent",
    "max_weekly_percent",
    "max_concurrent_runs",
)
# The highest value of the `max_concurrent_runs` setting: the size of the pool of run threads.
MAX_CONCURRENT_RUNS = 16
# Labels that change a CI guard or the merge. The overseer never adds them.
FORBIDDEN_LABELS = (
    "firefox: triaged",
    "changelog: released entry changed",
    "merge: rebase",
    "queue: queued",
    "queue: dequeued",
)

# The most characters of the description of a label on GitHub.
DESCRIPTION_CHARS = 100


def label_key(label: str) -> str:
    """Return the form of a label for a compare: casefolded, with each run of spaces as one."""
    return " ".join(label.split()).casefold()


@dataclass
class Tag:
    """A label of the system prompt: a free tag, which the model chooses, or a field tag."""

    label: str
    description: str
    """Also the description of the label on GitHub, if the tag is not virtual."""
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


# The suffix of the text of a file of `Doc.urls`, by the suffix of the file.
DOC_SUFFIXES = {".pdf": ".txt", ".html": ".html", ".json": ".md"}


@dataclass
class Doc:
    """Docs or specs that `triage-overseer docs` fetches and the model reads.

    A doc is a branch of a GitHub repository (`repo` and `ref`), a list of files (`urls`),
    headers of the macOS SDK (`sdk`) or pages of Apple's docs (`apple`).
    """

    name: str
    description: str
    repo: str | None = None
    """The repository as `owner/name`."""
    ref: str | None = None
    """The branch."""
    paths: list[str] = field(default_factory=list)
    """Globs of the files of `repo` to keep. Empty: all."""
    sdk: list[str] = field(default_factory=list)
    """Globs of headers in the frameworks directory of the macOS SDK."""
    apple: list[str] = field(default_factory=list)
    """Globs of pages below `developer.apple.com/documentation/`, in lower case. Each starts with a
    framework."""
    urls: list[str] = field(default_factory=list)
    """The https URLs of PDFs, HTML pages and Vulkan's `validusage.json`."""

    def url_names(self) -> list[str]:
        """Return the file name of the text of each file of `urls`. The keys of `DOC_SUFFIXES` are
        the kinds of file."""
        paths = [PurePosixPath(urlparse(url).path) for url in self.urls]
        return [p.stem + DOC_SUFFIXES[p.suffix] for p in paths if p.suffix in DOC_SUFFIXES]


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
    impact: str | None = None
    """The impact of each PR, one of `IMPACTS`. None: the model sets it with the `webgpu` field."""

    @property
    def free_tags(self) -> list[Tag]:
        return [t for t in self.tags if t.field is None]

    @property
    def fields(self) -> tuple[str, ...]:
        """The values of `FIELDS` that the tags of this repository must have."""
        return FIELDS[:2] if self.impact else FIELDS

    def field_tag(self, name: str) -> Tag:
        """Return the tag whose `field` is `name`, one of `FIELDS`."""
        return next(t for t in self.tags if t.field == name)

    def fields_on(self, labels: list[str]) -> set[str]:
        """Return the fields, such as `type`, that a tag in `labels` sets, by `label_key`."""
        keys = {label_key(label) for label in labels}
        return {
            t.field.partition(".")[0] for t in self.tags if t.field and label_key(t.label) in keys
        }


@dataclass
class Reviewer:
    """A maintainer who reviews PRs."""

    login: str
    write: bool = True
    """False if each pick of this reviewer needs a co-reviewer with write access."""
    timezone: str = "America/New_York"
    """The time zone that the assigner gives the reviewer when it creates the reviewer's row."""


@dataclass
class Web:
    """The `[web]` config of the web process."""

    base_url: str
    github_client_id: str
    session_hours: int = 12
    login_per_ip_per_minute: int = 10
    public_per_ip_per_minute: int = 60


@dataclass(kw_only=True)
class Config:
    root: Path
    """The directory that holds `config/triage.toml`. Relative paths resolve against it."""
    repos: list[Repo]
    readable: list[str]
    """The repositories that the GitHub tools of the model can read."""
    defaults: dict[str, float]
    """The start value of each setting, by key of `SETTINGS`."""
    web: Web
    reviewers: list[Reviewer] = field(default_factory=list)
    docs: list[Doc] = field(default_factory=list)
    model: str = "claude-sonnet-5-5"
    effort: str = "medium"
    max_output_tokens: int = 64000
    """`CLAUDE_CODE_MAX_OUTPUT_TOKENS` of the CLI."""
    max_thinking_tokens: int = 32000
    """`MAX_THINKING_TOKENS` of the CLI."""
    poll_minutes: int = 10
    retriage_hours: int = 24
    docs_hours: int = 24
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

    def reviewer(self, login: str) -> Reviewer | None:
        """Return the `[[reviewer]]` entry of `login`, or None. Case is ignored."""
        return next((r for r in self.reviewers if r.login.casefold() == login.casefold()), None)

    def is_reviewer(self, login: str) -> bool:
        """True if `login` is in `[[reviewer]]`. Case is ignored."""
        return self.reviewer(login) is not None


def find(start: Path | None = None) -> Path:
    """Return the first `config/triage.toml` in `start` or its parents."""
    start = (start or Path.cwd()).resolve()
    for directory in [start, *start.parents]:
        if (directory / "config" / "triage.toml").is_file():
            return directory / "config" / "triage.toml"
    raise SystemExit(f"no config/triage.toml in {start} or its parents")


def _check_repo(repo: Repo) -> None:
    names = ["base", "head", "deps", *(p.name for p in repo.pins)]
    if len(set(names)) != len(names):
        raise SystemExit(f"{repo.slug}: a pin is named base, head, deps or another pin")
    tags = [label_key(t.label) for t in repo.tags]
    paths = [label_key(p.label) for p in repo.path_labels]
    if forbidden := [x for x in FORBIDDEN_LABELS if label_key(x) in tags + paths]:
        raise SystemExit(f"{repo.slug}: the label {forbidden[0]!r} is not allowed")
    if len(set(tags)) != len(tags):
        raise SystemExit(f"{repo.slug}: two tags have the same label")
    if long := [t.label for t in repo.tags if len(t.description) > DESCRIPTION_CHARS]:
        raise SystemExit(
            f"{repo.slug}: the description of {long[0]!r} is over {DESCRIPTION_CHARS} characters"
        )
    if {label_key(t.label) for t in repo.tags if t.virtual} & set(paths):
        raise SystemExit(f"{repo.slug}: a path label is the label of a virtual tag")
    if repo.impact not in (None, *IMPACTS):
        raise SystemExit(f"{repo.slug}: impact must be one of {IMPACTS}")
    fields = [t.field for t in repo.tags if t.field is not None]
    if sorted(fields) != sorted(repo.fields):
        raise SystemExit(f"{repo.slug}: each of {repo.fields} must be the field of exactly one tag")


def _check_docs(docs: list[Doc]) -> None:
    for doc in docs:
        one = sum(map(bool, (doc.repo, doc.urls, doc.sdk, doc.apple))) == 1
        if not one or bool(doc.repo) != bool(doc.ref) or (doc.paths and not doc.repo):
            raise SystemExit(
                f"doc {doc.name}: give repo and ref, urls, sdk, or apple; paths needs repo"
            )
        # `sdk` globs read files of this computer.
        if any(".." in g.split("/") or g.startswith("/") for g in doc.sdk):
            raise SystemExit(f"doc {doc.name}: an sdk glob must stay in the SDK")
        if any(not re.fullmatch(r"[a-z-]+/[^A-Z]+", g) for g in doc.apple):
            raise SystemExit(f"doc {doc.name}: an apple glob must be framework/..., in lower case")
        if doc.repo and not re.fullmatch(r"[\w.-]+/[\w.-]+", doc.repo):
            raise SystemExit(f"doc {doc.name}: repo must be owner/name")
        https = all(url.startswith("https://") for url in doc.urls)
        if not https or len(set(doc.url_names())) != len(doc.urls):
            raise SystemExit(
                f"doc {doc.name}: each URL must be https, with its own file name that ends in"
                f" {', '.join(DOC_SUFFIXES)}"
            )
    if len({d.name for d in docs}) != len(docs):
        raise SystemExit("two docs have the same name")


def _check_reviewers(reviewers: list[Reviewer]) -> None:
    logins = [r.login.casefold() for r in reviewers]
    if len(set(logins)) != len(logins):
        raise SystemExit("two reviewers have the same login")
    for r in reviewers:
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
            impact=r.get("impact"),
        )
        for r in raw.get("repo", [])
    ]
    for repo in repos:
        _check_repo(repo)
    docs = [Doc(**d) for d in raw.get("doc", [])]
    _check_docs(docs)
    reviewers = [Reviewer(**r) for r in raw.get("reviewer", [])]
    _check_reviewers(reviewers)
    defaults = raw.get("defaults", {})
    if set(defaults) != set(SETTINGS):
        raise SystemExit(f"[defaults] must have exactly the keys {SETTINGS}")
    if "web" not in raw:
        raise SystemExit("the config has no [web] table")
    keys = (
        "model",
        "effort",
        "max_output_tokens",
        "max_thinking_tokens",
        "poll_minutes",
        "retriage_hours",
        "docs_hours",
        "max_runs_per_hour",
        "max_runs_per_day",
        "max_failures",
        "simulate_no_assignments",
    )
    for key in ("max_output_tokens", "max_thinking_tokens"):
        value = raw.get(key)
        if value is not None and (type(value) is not int or value < 1):
            raise SystemExit(f"{key} must be a positive integer")
    return Config(
        root=path.parent.parent.resolve(),
        repos=repos,
        readable=raw.get("readable", [r.slug for r in repos]),
        defaults=defaults,
        web=Web(**raw["web"]),
        reviewers=reviewers,
        docs=docs,
        **{k: raw[k] for k in keys if k in raw},
    )
