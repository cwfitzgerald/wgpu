"""The GitHub client of the overseer, and the GitHub reads and the one write of the overseer.

The one write is `add_labels`. The tools do not get this module. Each query is fixed: GitHub
data goes only into its variables.
"""

import contextlib
import logging
import os
import re
import subprocess
from collections.abc import Callable

import httpx

from triage_mcp.github import URL, GraphQLError, RateLimited, ReadClient, data
from triage_overseer.github_app import AppError

log = logging.getLogger(__name__)

# The HTTP status codes of GitHub that stop a poll: they are not of one PR.
STOP_STATUS = {401, 403, 429}

# The conversation of a PR, as `document.conversation` reads it.
CONVERSATION = """
reviews(last: 100) { totalCount nodes {
  author { login __typename } state body submittedAt
} }
comments(last: 100) { totalCount nodes {
  author { login __typename } body createdAt isMinimized
} }
reviewThreads(last: 100) { totalCount nodes {
  isResolved isOutdated path line originalLine
  comments(first: 30) { totalCount nodes {
    author { login __typename } body createdAt
  } }
} }
"""

# One page of the checks of a commit, in `contexts`.
CHECK_PAGE = """
  pageInfo { hasNextPage endCursor }
  nodes {
    __typename
    ... on CheckRun { name status conclusion databaseId checkSuite { app { slug } } }
    ... on StatusContext { context state }
  }
"""

PR = (
    """
query($owner: String!, $name: String!, $number: Int!) {
  repository(owner: $owner, name: $name) { pullRequest(number: $number) {
    id number title url state isDraft createdAt
    author { login __typename }
    baseRefName headRefOid body
    labels(first: 100) { nodes { name } }
    closingIssuesReferences(first: 10) { nodes { number repository { nameWithOwner } } }
    commits(last: 1) { nodes { commit { oid statusCheckRollup { state contexts(first: 100) {
"""
    + CHECK_PAGE
    + "} } } } }"
    + CONVERSATION
    + "} } }"
)

# The next page of the checks of the PR head, after the first page of `PR`.
CHECKS = (
    """
query($owner: String!, $name: String!, $number: Int!, $after: String!) {
  repository(owner: $owner, name: $name) { pullRequest(number: $number) {
    commits(last: 1) { nodes { commit { oid statusCheckRollup {
      contexts(first: 100, after: $after) {
"""
    + CHECK_PAGE
    + "} } } } } } } }"
)

# The open PRs of a repository.
OPEN_PRS = """
query($owner: String!, $name: String!, $after: String) {
  repository(owner: $owner, name: $name) {
    pullRequests(states: OPEN, first: 100, after: $after) {
      pageInfo { hasNextPage endCursor }
      nodes { id number isDraft updatedAt }
    }
  }
}
"""

# The labels of a repository.
LABELS = """
query($owner: String!, $name: String!, $after: String) {
  repository(owner: $owner, name: $name) {
    labels(first: 100, after: $after) {
      pageInfo { hasNextPage endCursor }
      nodes { id name color description }
    }
  }
}
"""

# One page of the changed files of a PR, in `files`.
FILE_PAGE = "pageInfo { hasNextPage endCursor } nodes { path additions deletions }"

# The facts of a PR. See DESIGN.md, "PR facts".
FACT_FIELDS = (
    """
    id number title url state isDraft createdAt updatedAt
    author { login __typename }
    headRefOid baseRefName
    labels(first: 100) { nodes { name } }
    assignees(first: 100) { nodes { login } }
    reviews(last: 100) { nodes {
      author { login } state submittedAt body commit { oid }
      comments(first: 20) { nodes { replyTo { id } } }
    } }
    labeled: timelineItems(itemTypes: [LABELED_EVENT], last: 100) { nodes {
      ... on LabeledEvent { createdAt actor { login __typename } label { name } }
    } }
    assigned: timelineItems(itemTypes: [ASSIGNED_EVENT], last: 100) { nodes {
      ... on AssignedEvent {
        createdAt actor { login __typename } assignee { ... on User { login } }
      }
    } }
    requested: timelineItems(itemTypes: [REVIEW_REQUESTED_EVENT], last: 100) { nodes {
      ... on ReviewRequestedEvent {
        createdAt actor { login __typename }
        requestedReviewer { __typename ... on User { login } }
      }
    } }
    ready: timelineItems(itemTypes: [READY_FOR_REVIEW_EVENT], last: 1) { nodes {
      ... on ReadyForReviewEvent { createdAt }
    } }
    files(first: 100) { """
    + FILE_PAGE
    + "}"
)

# The facts of one PR.
FACTS = (
    """
query($owner: String!, $name: String!, $number: Int!) {
  repository(owner: $owner, name: $name) { pullRequest(number: $number) {"""
    + FACT_FIELDS
    + "} } }"
)

# The most PRs of one `FACTS_BY_ID` request.
FACTS_BATCH = 25

# The facts of at most `FACTS_BATCH` PRs, by node id.
FACTS_BY_ID = (
    "query($ids: [ID!]!) { nodes(ids: $ids) { ... on PullRequest {" + FACT_FIELDS + "} } }"
)

# The next page of the changed files of a PR, after the first page of `FACTS`.
FILES = (
    """
query($owner: String!, $name: String!, $number: Int!, $after: String!) {
  repository(owner: $owner, name: $name) { pullRequest(number: $number) {
    files(first: 100, after: $after) { """
    + FILE_PAGE
    + "} } } }"
)

STATE = """
query($owner: String!, $name: String!, $number: Int!) {
  repository(owner: $owner, name: $name) { pullRequest(number: $number) { state } }
}
"""

# The most PRs of one `STATES` request: the limit of `nodes`.
STATE_BATCH = 100

# The states of at most `STATE_BATCH` PRs, by node id.
STATES = "query($ids: [ID!]!) { nodes(ids: $ids) { ... on PullRequest { state } } }"

# The most authors of one `COUNTS` request.
COUNT_BATCH = 20

# The search `q<i>` gives the count `c<i>` if `u<i>` is true. The text depends on no data.
COUNTS = (
    "query("
    + ", ".join(f'$q{i}: String = "", $u{i}: Boolean = false' for i in range(COUNT_BATCH))
    + ") { "
    + " ".join(
        f"c{i}: search(query: $q{i}, type: ISSUE, first: 1) @include(if: $u{i}) {{ issueCount }}"
        for i in range(COUNT_BATCH)
    )
    + " }"
)

VIEWER = "query { viewer { login } }"

# The fields of one issue or PR of `referenced`.
REFERENCE_FIELDS = (
    "__typename ... on Issue { title issueState: state }"
    " ... on PullRequest { title prState: state isDraft }"
)


def token() -> str:
    """Return the token from `GH_TOKEN`, `GITHUB_TOKEN`, or `gh auth token`."""
    for var in ("GH_TOKEN", "GITHUB_TOKEN"):
        if value := os.environ.get(var):
            return value
    try:
        out = subprocess.run(
            ["gh", "auth", "token"], capture_output=True, text=True, check=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError) as e:
        raise SystemExit(f"no GitHub token: set GH_TOKEN or log in with gh ({e})") from e
    return out.stdout.strip()


def stops(error: Exception) -> bool:
    """True if `error` stops the poll: a network error, auth, a rate limit or a missing program."""
    if isinstance(error, httpx.TransportError | RateLimited | AppError | FileNotFoundError):
        return True
    # A 5xx can be of one PR: GitHub can time out on a PR with a very long conversation.
    return isinstance(error, httpx.HTTPStatusError) and error.response.status_code in STOP_STATUS


@contextlib.contextmanager
def of_one_pr(slug: str, number: int, what: str):
    """Log an error of the block that `stops` does not match as a failed `what` of one PR.

    Yield a list. After a logged error, the list holds the error.
    """
    errors = []
    try:
        yield errors
    except Exception as e:
        if stops(e):
            raise
        log.warning("%s#%d: %s failed: %r", slug, number, what, e)
        errors.append(e)


class Client(ReadClient):
    """A `ReadClient` that can also run a mutation. It calls `token` for each request."""

    def __init__(self, token: Callable[[], str]):
        super().__init__("")

        def sign(request: httpx.Request) -> httpx.Request:
            request.headers["Authorization"] = f"bearer {token()}"
            return request

        self.http.auth = sign

    def run(self, query: str, **variables) -> dict:
        """Run a query or a mutation and return its `data`."""
        if "mutation" not in query:
            return super().run(query, **variables)
        # Do not try a mutation again: it can be done on GitHub.
        return data(self.http.post(URL, json={"query": query, "variables": variables}))


def pull_request(client: Client, slug: str, number: int) -> dict | None:
    """Return the PR, with each page of the checks of its head, or None if it does not exist."""
    owner, name = slug.split("/")
    pr = client.run(PR, owner=owner, name=name, number=number)["repository"]["pullRequest"]
    commits = pr["commits"]["nodes"] if pr else []
    checks = commits[0]["commit"]["statusCheckRollup"] if commits else None
    while checks and checks["contexts"]["pageInfo"]["hasNextPage"]:
        after = checks["contexts"]["pageInfo"]["endCursor"]
        answer = client.run(CHECKS, owner=owner, name=name, number=number, after=after)
        commit = answer["repository"]["pullRequest"]["commits"]["nodes"][0]["commit"]
        if commit["oid"] != commits[0]["commit"]["oid"]:
            raise GraphQLError("the head of the PR changed during the read of its checks")
        page = commit["statusCheckRollup"]["contexts"]
        checks["contexts"] = page | {"nodes": checks["contexts"]["nodes"] + page["nodes"]}
    return pr


def rollup(pr: dict) -> dict | None:
    """Return the check rollup of the PR head, or None if GitHub has none for that commit."""
    commits = pr["commits"]["nodes"]
    commit = commits[0]["commit"] if commits else None
    return commit["statusCheckRollup"] if commit and commit["oid"] == pr["headRefOid"] else None


def open_prs(client: Client, slug: str) -> list[dict]:
    """Return `{number, isDraft, updatedAt}` of each open PR."""
    owner, name = slug.split("/")
    out, after = [], None
    while True:
        page = client.run(OPEN_PRS, owner=owner, name=name, after=after)
        page = page["repository"]["pullRequests"]
        out += page["nodes"]
        if not page["pageInfo"]["hasNextPage"]:
            return out
        after = page["pageInfo"]["endCursor"]


def labels(client: Client, slug: str) -> list[dict]:
    """Return `{id, name, color, description}` of each label of a repository."""
    owner, name = slug.split("/")
    out, after = [], None
    while True:
        page = client.run(LABELS, owner=owner, name=name, after=after)["repository"]["labels"]
        out += page["nodes"]
        if not page["pageInfo"]["hasNextPage"]:
            return out
        after = page["pageInfo"]["endCursor"]


def _all_files(client: Client, slug: str, pr: dict) -> dict:
    """Add each next page of the files of the `FACTS` node `pr` to it, and return it."""
    owner, name = slug.split("/")
    files = pr["files"]
    while files and files["pageInfo"]["hasNextPage"]:
        after = files["pageInfo"]["endCursor"]
        answer = client.run(FILES, owner=owner, name=name, number=pr["number"], after=after)
        page = answer["repository"]["pullRequest"]["files"]
        files = page | {"nodes": files["nodes"] + page["nodes"]}
        pr["files"] = files
    return pr


def pr_facts(client: Client, slug: str, number: int) -> dict | None:
    """Return the `FACTS` node of a PR with each page of its files, or None if it does not exist."""
    owner, name = slug.split("/")
    pr = client.run(FACTS, owner=owner, name=name, number=number)["repository"]["pullRequest"]
    return pr and _all_files(client, slug, pr)


def prs_facts(client: Client, slug: str, ids: list[str]) -> list[dict | None]:
    """Return the `FACTS` node of each PR of `ids` with each page of its files.

    A PR that does not exist is None. `ids` has at most `FACTS_BATCH` node ids of PRs of `slug`.
    """
    nodes = client.run(FACTS_BY_ID, ids=ids)["nodes"]
    return [node and _all_files(client, slug, node) for node in nodes]


def pr_state(client: Client, slug: str, number: int) -> str:
    """Return `open`, `closed` or `merged`. A PR that does not exist is `closed`."""
    owner, name = slug.split("/")
    pr = client.run(STATE, owner=owner, name=name, number=number)["repository"]["pullRequest"]
    return pr["state"].lower() if pr else "closed"


def pr_states(client: Client, ids: list[str]) -> list[str]:
    """Return the `pr_state` of each PR of `ids`, at most `STATE_BATCH` node ids."""
    nodes = client.run(STATES, ids=ids)["nodes"]
    return [node["state"].lower() if node else "closed" for node in nodes]


def merged_counts(client: Client, slug: str, authors: list[str]) -> list[int | None]:
    """Return the count of merged PRs in `slug` of each author, at most `COUNT_BATCH` logins.

    A login that is not a plain login does not go into the search and has None.
    """
    if len(authors) > COUNT_BATCH:
        raise ValueError(f"more than {COUNT_BATCH} authors")
    plain = {i: a for i, a in enumerate(authors) if re.fullmatch(r"[A-Za-z0-9-]+", a)}
    if not plain:
        return [None] * len(authors)
    variables = {}
    for i, a in plain.items():
        variables |= {f"q{i}": f"repo:{slug} is:pr is:merged author:{a}", f"u{i}": True}
    found = client.run(COUNTS, **variables)
    return [found[f"c{i}"]["issueCount"] if i in plain else None for i in range(len(authors))]


def referenced(client: Client, refs: list[tuple[str, int]]) -> list[dict]:
    """Return `{repo, number, kind, state, draft, title}` of each issue or PR of `refs`, in order.

    One request reads the items of each repository. An item that does not exist is left out.
    `draft` is only on a PR.
    """
    found = {}
    for slug in dict.fromkeys(repo for repo, _ in refs):
        numbers = [n for repo, n in refs if repo == slug]
        owner, name = slug.split("/")
        aliases = " ".join(
            f"i{i}: issueOrPullRequest(number: $n{i}) {{ {REFERENCE_FIELDS} }}"
            for i in range(len(numbers))
        )
        params = "".join(f", $n{i}: Int!" for i in range(len(numbers)))
        query = (
            f"query($owner: String!, $name: String!{params}) {{"
            f" repository(owner: $owner, name: $name) {{ {aliases} }} }}"
        )
        variables = {f"n{i}": n for i, n in enumerate(numbers)}
        items = client.run(query, owner=owner, name=name, **variables)["repository"] or {}
        for i, n in enumerate(numbers):
            if node := items.get(f"i{i}"):
                found[slug, n] = node
    out = []
    for slug, n in refs:
        if (node := found.get((slug, n))) is None:
            continue
        pr = node["__typename"] == "PullRequest"
        entry = {"repo": slug, "number": n, "kind": "pr" if pr else "issue"}
        entry["state"] = (node.get("prState") or node.get("issueState")).lower()
        out.append(entry | ({"draft": node["isDraft"]} if pr else {}) | {"title": node["title"]})
    return out


def viewer(client: Client) -> str:
    """Return the login of the token."""
    return client.run(VIEWER)["viewer"]["login"]


def describe_label(client: Client, label_id: str, description: str) -> None:
    """Set the description of a label of a repository."""
    client.run(
        "mutation($id: ID!, $description: String!) {"
        " updateLabel(input: { id: $id, description: $description }) { clientMutationId } }",
        id=label_id,
        description=description,
    )


PR_LABELS = """
query($id: ID!) {
  node(id: $id) { ... on PullRequest { labels(first: 100) { nodes { name } } } }
}
"""


def pr_labels(client: Client, pr_id: str) -> list[str]:
    """Return the current labels of the PR, at most 100."""
    node = client.run(PR_LABELS, id=pr_id)["node"]
    return [label["name"] for label in node["labels"]["nodes"]] if node else []


def add_labels(client: Client, slug: str, pr_id: str, labels: list[str]) -> list[str]:
    """Add the labels that exist in the repository to the PR. Return the labels that do not."""
    if not labels:
        return []
    owner, name = slug.split("/")
    aliases = " ".join(f"l{i}: label(name: $n{i}) {{ id }}" for i in range(len(labels)))
    params = "".join(f", $n{i}: String!" for i in range(len(labels)))
    query = (
        f"query($owner: String!, $name: String!{params}) {{"
        f" repository(owner: $owner, name: $name) {{ {aliases} }} }}"
    )
    names = {f"n{i}": label for i, label in enumerate(labels)}
    found = client.run(query, owner=owner, name=name, **names)["repository"]
    ids = [found[f"l{i}"]["id"] for i in range(len(labels)) if found[f"l{i}"]]
    if ids:
        client.run(
            "mutation($id: ID!, $labels: [ID!]!) {"
            " addLabelsToLabelable(input: { labelableId: $id, labelIds: $labels }) {"
            " clientMutationId } }",
            id=pr_id,
            labels=ids,
        )
    return [label for i, label in enumerate(labels) if not found[f"l{i}"]]
