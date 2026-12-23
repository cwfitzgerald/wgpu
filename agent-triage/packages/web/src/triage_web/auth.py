"""GitHub OAuth login with `state` and PKCE, the session login, and the CSRF token.

The login asks for no scopes. The callback trades the code for a user token, reads the login and the
account ID with `GET /user`, and drops the token. The session holds only the login, the ID, the
login time, the CSRF token, the public view flag, and during login the state and the PKCE verifier.
"""

import base64
import hashlib
import hmac
import re
import secrets
import time
from urllib.parse import urlencode

import httpx

AUTHORIZE_URL = "https://github.com/login/oauth/authorize"
TOKEN_URL = "https://github.com/login/oauth/access_token"
USER_URL = "https://api.github.com/user"
# A GitHub login: letters, digits and single hyphens, at most 39 characters.
LOGIN = re.compile(r"[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}")


class LoginError(Exception):
    """The OAuth flow failed. The text is fixed and safe to show."""


def http(method: str, url: str, *, headers: dict, data: dict | None = None) -> dict:
    """Send one request to GitHub and return the JSON body. The two OAuth calls use it."""
    response = httpx.request(
        method, url, headers=headers, data=data, timeout=10, follow_redirects=False
    )
    response.raise_for_status()
    return response.json()


def challenge(verifier: str) -> str:
    """The PKCE `S256` challenge of a verifier."""
    digest = hashlib.sha256(verifier.encode()).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode()


def start(session: dict, client_id: str, redirect_uri: str) -> str:
    """Store a new state and PKCE verifier in the session, and return the authorize URL."""
    session["state"] = secrets.token_urlsafe(32)
    session["verifier"] = secrets.token_urlsafe(64)
    query = {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "state": session["state"],
        "code_challenge": challenge(session["verifier"]),
        "code_challenge_method": "S256",
        "allow_signup": "false",
    }
    return f"{AUTHORIZE_URL}?{urlencode(query)}"


def finish(
    session: dict, query: dict, client_id: str, client_secret: str, redirect_uri: str, send=http
) -> str:
    """Check the callback, read the user from GitHub, and start a new session with it.

    Raises `LoginError`. `send` has the signature of `http`.
    """
    state = session.pop("state", None)
    verifier = session.pop("verifier", None)
    given = query.get("state", "")
    if not state or not verifier or not hmac.compare_digest(given.encode(), state.encode()):
        raise LoginError("The login state does not match. Start the login again.")
    code = query.get("code", "")
    if not code or len(code) > 100:
        raise LoginError("GitHub sent no valid code.")
    try:
        answer = send(
            "POST",
            TOKEN_URL,
            headers={"Accept": "application/json"},
            data={
                "client_id": client_id,
                "client_secret": client_secret,
                "code": code,
                "redirect_uri": redirect_uri,
                "code_verifier": verifier,
            },
        )
        token = answer.get("access_token") if isinstance(answer, dict) else None
        if not isinstance(token, str) or not token:
            raise LoginError("GitHub gave no token.")
        user = send(
            "GET",
            USER_URL,
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {token}",
            },
        )
    except (httpx.HTTPError, ValueError) as e:
        raise LoginError("The request to GitHub failed.") from e
    login = user.get("login") if isinstance(user, dict) else None
    if not isinstance(login, str) or not LOGIN.fullmatch(login):
        raise LoginError("GitHub gave no valid login.")
    user_id = user.get("id")
    if type(user_id) is not int:
        raise LoginError("GitHub gave no valid account ID.")
    session.clear()
    session["login"] = login
    session["id"] = user_id
    session["since"] = int(time.time())
    session["csrf"] = secrets.token_urlsafe(32)
    return login


def session_user(session: dict, hours: int) -> tuple[str | None, int | None]:
    """The login and the account ID of the session, or None for both.

    Clears a session that logged in `hours` or more ago.
    """
    login = session.get("login")
    if login is None:
        return None, None
    user_id, since = session.get("id"), session.get("since")
    if (
        not isinstance(login, str)
        or not isinstance(user_id, int)
        or not isinstance(since, int)
        or time.time() - since >= hours * 3600
    ):
        session.clear()
        return None, None
    return login, user_id


def csrf_ok(session: dict, given: str | None) -> bool:
    """True if `given` is the CSRF token of the session. The compare takes constant time."""
    expected = session.get("csrf")
    if not isinstance(expected, str) or not expected or not isinstance(given, str):
        return False
    return hmac.compare_digest(given.encode(), expected.encode())
