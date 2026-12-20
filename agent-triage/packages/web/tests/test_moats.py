"""The moat tests of the web process. See DESIGN.md, "Safety moats"."""

import re
import subprocess
import sys
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from triage_overseer import config
from triage_overseer.config import Config, Reviewer, Web
from triage_web import app as web

ENV = {"TRIAGE_SESSION_SECRET": "s" * 40, "TRIAGE_OAUTH_CLIENT_SECRET": "client-secret"}


def config_with_alice(tmp_path) -> Config:
    return Config(
        root=tmp_path,
        repos=[],
        readable=[],
        defaults={"queue_limit": 3},
        web=Web("https://t", "c"),
        reviewers=[Reviewer("alice")],
    )


def serve(monkeypatch, cfg) -> list:
    """Make `main` load `cfg` and give each app and host to the list instead of serving."""
    calls = []
    monkeypatch.setattr(config, "find", lambda: None)
    monkeypatch.setattr(config, "load", lambda path: cfg)
    monkeypatch.setattr(web.uvicorn, "run", lambda app, **kw: calls.append((app, kw["host"])))
    return calls


@pytest.mark.parametrize("name", ["GH_TOKEN", "GITHUB_TOKEN", "GH_READ_TOKEN"])
def test_web_holds_no_token(tmp_path, monkeypatch, name):
    cfg = config_with_alice(tmp_path)
    for value in ("", "token"):
        with pytest.raises(SystemExit, match=name):
            web.create_app(cfg, tmp_path / "db", env=ENV | {name: value})

    # `main` starts the process again with no token in the environment.
    calls = serve(monkeypatch, cfg)
    execs = []

    def execve(path, args, env):
        execs.append((path, args, env))
        raise SystemExit

    monkeypatch.setattr(web.os, "execve", execve)
    monkeypatch.setattr(web.sys, "argv", ["triage-web", "--port", "1"])
    monkeypatch.setenv(name, "token")
    monkeypatch.setenv("OTHER", "x")
    with pytest.raises(SystemExit):
        web.main(["--port", "1"])
    [(path, args, env)] = execs
    assert path == sys.executable and args == [sys.executable, "triage-web", "--port", "1"]
    assert env["OTHER"] == "x" and not set(web.TOKEN_VARIABLES) & set(env)
    assert calls == []


def test_web_imports_no_model():
    code = "import sys, triage_web.app; print(*(m for m in sys.modules if 'triage' in m))"
    run = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    loaded = set(run.stdout.split())
    assert not any(m.startswith("triage_mcp") for m in loaded)
    overseer = {m for m in loaded if m.startswith("triage_overseer")}
    assert overseer == {"triage_overseer", "triage_overseer.store", "triage_overseer.config"}
    assert "triage_web.app" in loaded and "triage_assigner" in loaded


def test_no_variable_turns_dev_login_on(tmp_path, monkeypatch):
    for name in web.TOKEN_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    for name, value in ENV.items():
        monkeypatch.setenv(name, value)
    for name in ("TRIAGE_DEV_LOGIN", "TRIAGE_DEV", "DEV_LOGIN", "DEV"):
        monkeypatch.setenv(name, "alice")
    calls = serve(monkeypatch, config_with_alice(tmp_path))
    web.main(["--port", "1"])
    client = TestClient(calls[0][0], base_url="http://127.0.0.1:8000", client=("127.0.0.1", 1))
    assert client.get("/queue").status_code == 404


def test_host_sets_the_listen_address(tmp_path, monkeypatch):
    for name in web.TOKEN_VARIABLES:
        monkeypatch.delenv(name, raising=False)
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
    assert posts == {"url", "form.action", "button.dataset.draw", '"/logout"'}
