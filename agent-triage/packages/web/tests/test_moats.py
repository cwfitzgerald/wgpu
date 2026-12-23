"""The moat tests of the web process. See DESIGN.md, "Safety moats"."""

import re
import subprocess
import sys
from pathlib import Path

import httpx
from starlette.testclient import TestClient

from triage_core import config
from triage_core.config import Config, Reviewer, Web
from triage_web import app as web

ENV = {"TRIAGE_SESSION_SECRET": "s" * 40, "TRIAGE_OAUTH_CLIENT_SECRET": "client-secret"}


def config_with_alice(tmp_path) -> Config:
    return Config(
        root=tmp_path,
        repos=[],
        readable=[],
        defaults={"queue_limit": 3},
        web=Web("https://t", "c"),
        reviewers=[Reviewer("alice", 1)],
    )


def serve(monkeypatch, cfg) -> list:
    """Make `main` load `cfg` and give each app and host to the list instead of serving."""
    calls = []
    for name in ("TRIAGE_APP_CLIENT_ID", "TRIAGE_APP_KEY", "TRIAGE_APP_KEY_FILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(config, "find", lambda: None)
    monkeypatch.setattr(config, "load", lambda path: cfg)
    monkeypatch.setattr(web.uvicorn, "run", lambda app, **kw: calls.append((app, kw["host"])))
    return calls


def test_web_imports_no_model():
    code = "import sys, triage_web.app; print(*(m for m in sys.modules if 'triage' in m))"
    run = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    loaded = set(run.stdout.split())
    assert {m for m in loaded if m.startswith(("triage_mcp.", "triage_overseer."))} == {
        "triage_mcp.git",
        "triage_mcp.github",
        "triage_overseer.document",
        "triage_overseer.facts",
        "triage_overseer.github",
        "triage_overseer.github_app",
    }
    assert "triage_web.app" in loaded and "triage_assigner" in loaded


def test_the_web_token_can_only_read(tmp_path, monkeypatch):
    given = []

    def tokens(slugs, apply):
        given.append(apply)
        return (lambda: "own"), (lambda: "read")

    monkeypatch.setattr(web.github_app, "tokens", tokens)
    calls = serve(monkeypatch, config_with_alice(tmp_path))
    web.main(["--dev-login", "alice"])
    client = calls[0][0].app.state.github
    request = next(client.http.auth.auth_flow(httpx.Request("GET", "https://t")))
    assert given == [False] and request.headers["Authorization"] == "bearer read"


def test_no_variable_turns_dev_login_on(tmp_path, monkeypatch):
    for name, value in ENV.items():
        monkeypatch.setenv(name, value)
    for name in ("TRIAGE_DEV_LOGIN", "TRIAGE_DEV", "DEV_LOGIN", "DEV"):
        monkeypatch.setenv(name, "alice")
    calls = serve(monkeypatch, config_with_alice(tmp_path))
    web.main(["--port", "1"])
    client = TestClient(calls[0][0], base_url="http://127.0.0.1:8000", client=("127.0.0.1", 1))
    assert client.get("/queue").status_code == 404


def test_host_sets_the_listen_address(tmp_path, monkeypatch):
    calls = serve(monkeypatch, config_with_alice(tmp_path))
    web.main(["--port", "1", "--dev-login", "alice"])
    web.main(["--port", "1", "--dev-login", "alice", "--host", "0.0.0.0"])
    assert [host for _, host in calls] == ["127.0.0.1", "0.0.0.0"]


def test_scripts_come_only_from_the_static_file():
    root = Path(web.__file__).parent
    for path in (root / "templates").glob("*.jinja"):
        text = path.read_text()
        # The only script tag loads the static file and has no body.
        tags = re.findall(r"<script\b.*?</script>", text, re.S | re.I)
        assert set(tags) <= {'<script src="/static/app.js" defer></script>'}, path
        assert text.lower().count("<script") == len(tags), path
        assert not re.search(r"\son\w+\s*=", text, re.I), path
        assert "javascript:" not in text.lower(), path
    # The script puts server text into the page only as text.
    script = (root / "static" / "app.js").read_text()
    for word in (
        "innerHTML",
        "outerHTML",
        "insertAdjacentHTML",
        "eval",
        "Function(",
        "document.write",
    ):
        assert word not in script, word
    # The one HTML parse is of a fetch of the same page, for the live regions. Each other fetch
    # is a POST of `post` to a URL of the page.
    assert script.count("new DOMParser(") == 1
    assert set(re.findall(r"\bfetch\(([^,)]*)", script)) == {"location.href", "url"}
    posts = set(re.findall(r"\bpost\(([^,)]*)", script))
    assert posts == {
        "url",
        "form.action",
        "button.dataset.dispatch",
        "button.dataset.act",
        '"/logout"',
    }
