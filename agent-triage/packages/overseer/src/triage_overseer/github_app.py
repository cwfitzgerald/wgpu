"""The tokens of a GitHub App.

A GitHub App has no fixed token. It signs a JWT with its private key, and GitHub answers with an
installation token, which is valid for one hour.
"""

import os
import threading
import time
from datetime import timedelta
from pathlib import Path

import httpx
import jwt

from triage_core import store

API = "https://api.github.com"
READ = {
    "actions": "read",
    "checks": "read",
    "contents": "read",
    "issues": "read",
    "metadata": "read",
    "pull_requests": "read",
    "statuses": "read",
}
# The permissions of `--apply`: to add labels to PRs and to describe labels.
WRITE = READ | {"issues": "write", "pull_requests": "write"}
# The least time that a returned token stays valid: the two attempts of a run, and some more.
MARGIN = timedelta(minutes=35)


class AppError(RuntimeError):
    """GitHub gave no installation token."""


class AppToken:
    """Gives a token with `permissions` on `slugs`, repositories of one owner, at each call.

    It makes a new token when the last one has less than `MARGIN` left. Threads can share it.
    """

    def __init__(self, client_id: str, key: str, slugs: list[str], permissions: dict[str, str]):
        self.client_id, self.key = client_id, key
        self.slugs, self.permissions = slugs, permissions
        self.http = httpx.Client(base_url=API, timeout=60)
        self.lock = threading.Lock()
        self.token, self.expires = "", None

    def __call__(self) -> str:
        with self.lock:
            if self.expires is None or self.expires - store.now() < MARGIN:
                try:
                    self._renew()
                except (KeyError, TypeError, ValueError) as e:
                    raise AppError(f"GitHub App: an answer of another form: {e!r}") from e
            return self.token

    def _renew(self) -> None:
        found = self._send("GET", f"/repos/{self.slugs[0]}/installation")
        body = {
            "repositories": [slug.split("/")[1] for slug in self.slugs],
            "permissions": self.permissions,
        }
        path = f"/app/installations/{found['id']}/access_tokens"
        answer = self._send("POST", path, json=body)
        self.token, self.expires = answer["token"], store.parse(answer["expires_at"])

    def _send(self, method: str, path: str, **kw) -> dict:
        """Send a request as the app and return its JSON."""
        headers = {"Authorization": f"Bearer {sign(self.client_id, self.key)}"}
        resp = self.http.request(method, path, headers=headers, **kw)
        if not resp.is_success:
            raise AppError(
                f"GitHub App: {method} {path} gave {resp.status_code}: {resp.text[:300]}"
            )
        return resp.json()


def sign(client_id: str, key: str) -> str:
    """The JWT of the app, valid for 5 minutes."""
    # 60 s in the past, for a clock that is ahead of GitHub.
    now = int(time.time())
    return jwt.encode({"iss": client_id, "iat": now - 60, "exp": now + 300}, key, algorithm="RS256")


def tokens(slugs: list[str], apply: bool) -> tuple[AppToken, AppToken] | None:
    """The tokens of the overseer and of the tools, or None if the environment names no app.

    The token of the overseer can write only with `apply`. This removes `TRIAGE_APP_KEY` from the
    environment, so that no child process gets the key.
    """
    client_id, path = os.environ.get("TRIAGE_APP_CLIENT_ID"), os.environ.get("TRIAGE_APP_KEY_FILE")
    key = os.environ.pop("TRIAGE_APP_KEY", None)
    if not client_id and not path and not key:
        return None
    if not client_id or bool(path) == bool(key):
        raise SystemExit(
            "set TRIAGE_APP_CLIENT_ID and one of TRIAGE_APP_KEY and TRIAGE_APP_KEY_FILE, or none"
        )
    try:
        key = key or Path(path).read_text()
        sign(client_id, key)
    # PyJWT gives an error of any of these types for a file that is not an RSA private key.
    except (OSError, ValueError, TypeError, AttributeError, jwt.PyJWTError) as e:
        raise SystemExit(f"cannot use the key of the GitHub App: {e}") from e
    if len({slug.split("/")[0] for slug in slugs}) > 1:
        raise SystemExit("a GitHub App needs the repositories of [[repo]] to have one owner")
    read = AppToken(client_id, key, slugs, READ)
    return (AppToken(client_id, key, slugs, WRITE) if apply else read), read
