"""GitHub GraphQL client and the queries of the harness.

The one write is `add_labels`. The MCP server (`server.py`) uses the reads only.
"""

import os
import subprocess

import httpx

URL = "https://api.github.com/graphql"

# The conversation of a PR, as `document.conversation` reads it.
CONVERSATION = """
reviews(last: 100) { totalCount nodes {
  author { login __typename } authorAssociation state body submittedAt
} }
comments(last: 100) { totalCount nodes {
  author { login __typename } authorAssociation body createdAt isMinimized
} }
reviewThreads(last: 100) { totalCount nodes {
  isResolved isOutdated path line originalLine
  comments(first: 30) { totalCount nodes {
    author { login __typename } authorAssociation body createdAt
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
    author { login __typename } authorAssociation
    baseRefName baseRefOid headRefOid body
    labels(first: 100) { nodes { name } }
    closingIssuesReferences(first: 10) { nodes { number repository { nameWithOwner } } }
    timelineItems(itemTypes: [READY_FOR_REVIEW_EVENT], last: 1) {
      nodes { ... on ReadyForReviewEvent { createdAt } }
    }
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

# Open PRs, the most recently updated first.
OPEN_PRS = """
query($owner: String!, $name: String!, $after: String) {
  repository(owner: $owner, name: $name) {
    pullRequests(states: OPEN, first: 50, after: $after,
                 orderBy: { field: UPDATED_AT, direction: DESC }) {
      pageInfo { hasNextPage endCursor }
      nodes {
        number isDraft createdAt updatedAt
        timelineItems(itemTypes: [READY_FOR_REVIEW_EVENT], last: 1) {
          nodes { ... on ReadyForReviewEvent { createdAt } }
        }
      }
    }
  }
}
"""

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

JOB_LOG = "https://api.github.com/repos/{slug}/actions/jobs/{job}/logs"
# The most bytes of a job log that the harness downloads.
LOG_DOWNLOAD_LIMIT = 64 * 1024 * 1024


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


class GraphQLError(RuntimeError):
    """A request that GitHub answered with errors."""


class RateLimited(GraphQLError):
    """GitHub refused a query because the token is over its rate limit."""


class Client:
    def __init__(self, token: str):
        self.http = httpx.Client(
            headers={"Authorization": f"bearer {token}", "User-Agent": "triage-harness"},
            timeout=60,
        )

    def run(self, query: str, **variables) -> dict:
        """Run a query or a mutation and return its `data`."""
        # GitHub returns 502 for queries that time out on its side. Try a query again, but not a
        # mutation: it can be done on GitHub.
        tries = 1 if query.lstrip().startswith("mutation") else 3
        for attempt in range(tries):
            resp = self.http.post(URL, json={"query": query, "variables": variables})
            if resp.status_code not in (502, 503, 504) or attempt == tries - 1:
                break
        resp.raise_for_status()
        out = resp.json()
        # A missing item gives a NOT_FOUND error and a null node. The caller handles the null.
        errors = [e for e in out.get("errors", []) if e.get("type") != "NOT_FOUND"]
        if any(e.get("type") == "RATE_LIMITED" for e in errors):
            raise RateLimited(f"GraphQL errors: {errors}")
        if errors or not out.get("data"):
            raise GraphQLError(f"GraphQL errors: {out.get('errors')}")
        return out["data"]


class ReadClient(Client):
    """Refuses a query that contains `mutation`. The MCP server gets only this client."""

    def run(self, query: str, **variables) -> dict:
        if "mutation" in query:
            raise ValueError("the tools cannot write to GitHub")
        return super().run(query, **variables)


def login(actor: dict | None) -> str:
    """Return the login of a GraphQL actor. A deleted account is `ghost`, as on GitHub."""
    return actor["login"] if actor else "ghost"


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


def ready_at(pr: dict) -> str:
    """The time of the last change to ready for review, or the creation time if there is none."""
    events = pr["timelineItems"]["nodes"]
    return events[-1]["createdAt"] if events else pr["createdAt"]


def ready_prs(client: Client, slug: str, since: str) -> list[int]:
    """Return the open PRs that are not drafts and became ready at or after `since`."""
    owner, name = slug.split("/")
    out, after = [], None
    while True:
        page = client.run(OPEN_PRS, owner=owner, name=name, after=after)
        page = page["repository"]["pullRequests"]
        for pr in page["nodes"]:
            if not pr["isDraft"] and ready_at(pr) >= since:
                out.append(pr["number"])
        # A PR that became ready after `since` was updated after `since`.
        nodes = page["nodes"]
        if not page["pageInfo"]["hasNextPage"] or not nodes or nodes[-1]["updatedAt"] < since:
            return sorted(out)
        after = page["pageInfo"]["endCursor"]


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


def job_log_tail(client: Client, slug: str, job: int, size: int) -> bytes:
    """Return the last `size` bytes of the log of the GitHub Actions job `job`.

    GitHub answers with a redirect to a signed URL of another host. That request gets no token.
    """
    resp = client.http.get(JOB_LOG.format(slug=slug, job=job), follow_redirects=False)
    location = resp.headers.get("location", "")
    if resp.status_code != 302 or not location.startswith("https://"):
        raise ValueError(f"GitHub has no log for this check (HTTP {resp.status_code})")
    tail, total = bytearray(), 0
    with httpx.stream("GET", location, timeout=60, follow_redirects=False) as log:
        log.raise_for_status()
        for chunk in log.iter_bytes():
            total += len(chunk)
            if total > LOG_DOWNLOAD_LIMIT:
                raise ValueError("the log is too large")
            tail += chunk
            del tail[:-size]
    return bytes(tail)
