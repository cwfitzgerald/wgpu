"""The read-only GitHub client of the tools, and the GitHub reads of the tools.

The MCP server (`server.py`) gets only `ReadClient`. The one write, `add_labels`, and the client
that can send it are in `triage_overseer.github`.
"""

import httpx

URL = "https://api.github.com/graphql"

JOB_LOG = "https://api.github.com/repos/{slug}/actions/jobs/{job}/logs"
# The most bytes of a job log that the harness downloads.
LOG_DOWNLOAD_LIMIT = 64 * 1024 * 1024


class GraphQLError(RuntimeError):
    """A request that GitHub answered with errors."""


class RateLimited(GraphQLError):
    """GitHub refused a query because the token is over its rate limit."""


class ReadClient:
    """Refuses a query that contains `mutation`. The MCP server gets only this client."""

    def __init__(self, token: str):
        self.http = httpx.Client(
            headers={"Authorization": f"bearer {token}", "User-Agent": "triage-harness"},
            timeout=60,
        )

    def run(self, query: str, **variables) -> dict:
        """Run a query and return its `data`."""
        if "mutation" in query:
            raise ValueError("the tools cannot write to GitHub")
        # GitHub returns 502 for queries that time out on its side. Try a query again.
        for attempt in range(3):
            resp = self.http.post(URL, json={"query": query, "variables": variables})
            if resp.status_code not in (502, 503, 504) or attempt == 2:
                break
        return data(resp)


def data(resp: httpx.Response) -> dict:
    """Return the `data` of a GraphQL response. Raise if GitHub answered with errors."""
    resp.raise_for_status()
    out = resp.json()
    # A missing item gives a NOT_FOUND error and a null node. The caller handles the null.
    errors = [e for e in out.get("errors", []) if e.get("type") != "NOT_FOUND"]
    if any(e.get("type") == "RATE_LIMITED" for e in errors):
        raise RateLimited(f"GraphQL errors: {errors}")
    if errors or not out.get("data"):
        raise GraphQLError(f"GraphQL errors: {out.get('errors')}")
    return out["data"]


def login(actor: dict | None) -> str:
    """Return the login of a GraphQL actor. A deleted account is `ghost`, as on GitHub."""
    return actor["login"] if actor else "ghost"


def job_log_tail(client: ReadClient, slug: str, job: int, size: int) -> bytes:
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
