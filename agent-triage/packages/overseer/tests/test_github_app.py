import json
import os
from datetime import timedelta

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from triage_core import store
from triage_overseer import claude, github, github_app


@pytest.fixture(autouse=True)
def no_app(monkeypatch):
    monkeypatch.delenv("TRIAGE_APP_CLIENT_ID", raising=False)
    monkeypatch.delenv("TRIAGE_APP_KEY_FILE", raising=False)
    monkeypatch.delenv("TRIAGE_APP_KEY", raising=False)


@pytest.fixture(scope="module")
def key():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


@pytest.fixture
def pem(key):
    return key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.TraditionalOpenSSL,
        serialization.NoEncryption(),
    ).decode()


class FakeGitHub:
    """Checks the JWT of each request, and gives the tokens `t1`, `t2` and so on."""

    def __init__(self, key):
        self.key, self.bodies, self.answer = key.public_key(), [], None

    def __call__(self, request):
        signed = request.headers["authorization"].removeprefix("Bearer ")
        claims = jwt.decode(signed, self.key, algorithms=["RS256"], issuer="client")
        assert claims["exp"] - claims["iat"] <= 600
        if self.answer:
            return self.answer
        if request.method == "GET":
            assert request.url.path == "/repos/o/r/installation"
            return httpx.Response(200, json={"id": 7})
        assert request.url.path == "/app/installations/7/access_tokens"
        self.bodies.append(json.loads(request.content))
        expires = store.ts(store.now() + timedelta(hours=1))
        return httpx.Response(201, json={"token": f"t{len(self.bodies)}", "expires_at": expires})


def app_token(pem, hub, permissions=github_app.READ):
    token = github_app.AppToken("client", pem, ["o/r", "o/s"], permissions)
    token.http = httpx.Client(base_url=github_app.API, transport=httpx.MockTransport(hub))
    return token


def test_a_token_is_used_until_it_is_near_its_end(key, pem):
    hub = FakeGitHub(key)
    token = app_token(pem, hub)
    assert [token(), token()] == ["t1", "t1"]
    assert hub.bodies == [{"repositories": ["r", "s"], "permissions": github_app.READ}]
    # A run has two attempts with one token.
    assert github_app.MARGIN.total_seconds() > 2 * claude.TIMEOUT
    token.expires = store.now() + github_app.MARGIN - timedelta(seconds=1)
    assert [token(), token()] == ["t2", "t2"]


@pytest.mark.parametrize(
    "answer,error",
    [
        (httpx.Response(404, json={}), "/repos/o/r/installation gave 404"),
        (httpx.Response(301, json={}), "/repos/o/r/installation gave 301"),
        (httpx.Response(502), "/repos/o/r/installation gave 502"),
        (httpx.Response(200, text="<html>"), "an answer of another form"),
        (httpx.Response(200, json=[]), "an answer of another form"),
        (httpx.Response(200, json={}), "an answer of another form"),
    ],
)
def test_an_error_of_the_app_stops_the_poll(key, pem, answer, error):
    hub = FakeGitHub(key)
    hub.answer = answer
    with pytest.raises(github_app.AppError, match=error) as e:
        app_token(pem, hub)()
    assert github.stops(e.value)


def test_only_apply_gets_a_token_that_can_write(pem, tmp_path, monkeypatch):
    path = tmp_path / "key.pem"
    path.write_text(pem)
    assert github_app.tokens(["o/r"], True) is None
    monkeypatch.setenv("TRIAGE_APP_CLIENT_ID", "client")
    with pytest.raises(SystemExit, match="set TRIAGE_APP_CLIENT_ID and one of"):
        github_app.tokens(["o/r"], True)
    monkeypatch.setenv("TRIAGE_APP_KEY_FILE", str(path))
    own, tools = github_app.tokens(["o/r"], False)
    assert set(own.permissions.values()) == set(tools.permissions.values()) == {"read"}
    own, tools = github_app.tokens(["o/r"], True)
    assert {k for k, v in own.permissions.items() if v == "write"} == {"issues", "pull_requests"}
    assert set(tools.permissions.values()) == {"read"}
    with pytest.raises(SystemExit, match="one owner"):
        github_app.tokens(["o/r", "p/r"], True)


def test_the_key_can_be_in_the_environment_and_does_not_stay_there(pem, monkeypatch):
    monkeypatch.setenv("TRIAGE_APP_CLIENT_ID", "client")
    monkeypatch.setenv("TRIAGE_APP_KEY", pem)
    own, _ = github_app.tokens(["o/r"], False)
    assert own.key == pem and "TRIAGE_APP_KEY" not in os.environ
    monkeypatch.setenv("TRIAGE_APP_KEY", pem)
    monkeypatch.setenv("TRIAGE_APP_KEY_FILE", "key.pem")
    with pytest.raises(SystemExit, match="one of"):
        github_app.tokens(["o/r"], False)


def test_a_key_that_cannot_sign_stops_the_start(key, tmp_path, monkeypatch):
    public = key.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    locked = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.BestAvailableEncryption(b"x"),
    )
    monkeypatch.setenv("TRIAGE_APP_CLIENT_ID", "client")
    path = tmp_path / "key.pem"
    monkeypatch.setenv("TRIAGE_APP_KEY_FILE", str(path))
    for text in (None, b"", b"no key", public, locked):
        if text is not None:
            path.write_bytes(text)
        with pytest.raises(SystemExit, match="cannot use the key"):
            github_app.tokens(["o/r"], True)


def test_the_client_asks_for_the_token_at_each_request():
    given = iter(["t1", "t2"])
    client = github.Client(lambda: next(given))
    seen = []

    def answer(request):
        seen.append(request.headers["authorization"])
        return httpx.Response(200, json={"data": {"viewer": {"login": "app[bot]"}}})

    client.http._transport = httpx.MockTransport(answer)
    client.http._mounts = {}
    assert [github.viewer(client) for _ in range(2)] == ["app[bot]"] * 2
    assert seen == ["bearer t1", "bearer t2"]
