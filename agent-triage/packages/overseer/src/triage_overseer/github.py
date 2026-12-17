"""The GitHub client of the overseer, and the GitHub reads and the one write of the overseer.

The one write is `add_labels`. The tools do not get this module. Each query is fixed: GitHub
data goes only into its variables.
"""

import contextlib
import logging
import os
import re
import subprocess

import httpx

from triage_mcp.github import URL, GraphQLError, RateLimited, ReadClient, data, login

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
    baseRefName baseRefOid headRefOid body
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
      nodes { number isDraft updatedAt }
    }
  }
}
"""

# One page of the changed files of a PR, in `files`.
FILE_PAGE = "pageInfo { hasNextPage endCursor } nodes { path additions deletions }"

# The facts of one PR. See DESIGN.md, "PR facts".
FACTS = (
    """
query($owner: String!, $name: String!, $number: Int!) {
  repository(owner: $owner, name: $name) { pullRequest(number: $number) {
    id number title url state isDraft createdAt updatedAt
    author { login __typename }
    headRefOid baseRefName
    labels(first: 100) { nodes { name } }
    assignees(first: 100) { nodes { login } }
    reviews(last: 100) { nodes { author { login } state submittedAt } }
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
    + "} } } }"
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

COUNT = "query($q: String!) { search(query: $q, type: ISSUE, first: 1) { issueCount } }"

VIEWER = "query { viewer { login } }"

# The changed files of each open PR.
OPEN_PR_FILES = """
query($owner: String!, $name: String!, $after: String) {
  repository(owner: $owner, name: $name) {
    pullRequests(states: OPEN, first: 50, after: $after) {
      pageInfo { hasNextPage endCursor }
      nodes {
        number title isDraft author { login }
        files(first: 100) { totalCount nodes { path } }
      }
    }
  }
}
"""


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
    if isinstance(error, httpx.TransportError | RateLimited | FileNotFoundError):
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
    """A `ReadClient` that can also run a mutation."""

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
    rollup = commits[0]["commit"]["statusCheckRollup"] if commits else None
    while rollup and rollup["contexts"]["pageInfo"]["hasNextPage"]:
        after = rollup["contexts"]["pageInfo"]["endCursor"]
        data = client.run(CHECKS, owner=owner, name=name, number=number, after=after)
        commit = data["repository"]["pullRequest"]["commits"]["nodes"][0]["commit"]
        if commit["oid"] != commits[0]["commit"]["oid"]:
            raise GraphQLError("the head of the PR changed during the read of its checks")
        page = commit["statusCheckRollup"]["contexts"]
        rollup["contexts"] = page | {"nodes": rollup["contexts"]["nodes"] + page["nodes"]}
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


def pr_facts(client: Client, slug: str, number: int) -> dict | None:
    """Return the `FACTS` node of a PR with each page of its files, or None if it does not exist."""
    owner, name = slug.split("/")
    pr = client.run(FACTS, owner=owner, name=name, number=number)["repository"]["pullRequest"]
    files = pr and pr["files"]
    while files and files["pageInfo"]["hasNextPage"]:
        after = files["pageInfo"]["endCursor"]
        data = client.run(FILES, owner=owner, name=name, number=number, after=after)
        page = data["repository"]["pullRequest"]["files"]
        files = page | {"nodes": files["nodes"] + page["nodes"]}
        pr["files"] = files
    return pr


def pr_state(client: Client, slug: str, number: int) -> str:
    """Return `open`, `closed` or `merged`. A PR that does not exist is `closed`."""
    owner, name = slug.split("/")
    pr = client.run(STATE, owner=owner, name=name, number=number)["repository"]["pullRequest"]
    return pr["state"].lower() if pr else "closed"


def merged_count(client: Client, slug: str, author: str) -> int:
    """Return the count of merged PRs of `author` in `slug`."""
    if not re.fullmatch(r"[A-Za-z0-9-]+", author):
        raise ValueError(f"not a GitHub login: {author!r}")
    query = f"repo:{slug} is:pr is:merged author:{author}"
    return client.run(COUNT, q=query)["search"]["issueCount"]


def viewer(client: Client) -> str:
    """Return the login of the token."""
    return client.run(VIEWER)["viewer"]["login"]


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


def open_pr_files(client: Client, slug: str) -> list[dict]:
    """Return `{number, title, draft, author, files, files_complete}` of each open PR.

    `files` holds at most 100 paths.
    """
    owner, name = slug.split("/")
    out, after = [], None
    while True:
        page = client.run(OPEN_PR_FILES, owner=owner, name=name, after=after)
        page = page["repository"]["pullRequests"]
        for pr in page["nodes"]:
            files = pr["files"] or {"totalCount": 0, "nodes": []}
            out.append(
                {
                    "number": pr["number"],
                    "title": pr["title"],
                    "draft": pr["isDraft"],
                    "author": login(pr["author"]),
                    "files": [f["path"] for f in files["nodes"]],
                    "files_complete": files["totalCount"] == len(files["nodes"]),
                }
            )
        if not page["pageInfo"]["hasNextPage"]:
            return out
        after = page["pageInfo"]["endCursor"]
