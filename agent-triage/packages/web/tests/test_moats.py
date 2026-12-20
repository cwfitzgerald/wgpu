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


@pytest.mark.parametrize("name", ["GH_TOKEN", "GITHUB_TOKEN", "GH_READ_TOKEN"])
def test_web_has_no_token_and_no_model(tmp_path, name):
    cfg = Config(
        root=tmp_path,
        repos=[],
        readable=[],
        defaults={},
        web=Web("https://t", "c"),
    )
    for value in ("", "token"):
        env = ENV | {name: value, "OTHER": "x"}
        web.create_app(cfg, tmp_path / "db", env=env)
        assert env == ENV | {"OTHER": "x"}

    code = "import sys, triage_web.app; print(*(m for m in sys.modules if 'triage' in m))"
    run = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    loaded = set(run.stdout.split())
    assert not any(m.startswith("triage_mcp") for m in loaded)
    overseer = {m for m in loaded if m.startswith("triage_overseer")}
    assert overseer == {"triage_overseer", "triage_overseer.store", "triage_overseer.config"}
    assert "triage_web.app" in loaded and "triage_assigner" in loaded


def test_no_variable_turns_dev_login_on(tmp_path, monkeypatch):
    cfg = Config(
        root=tmp_path,
        repos=[],
        readable=[],
        defaults={"queue_limit": 3},
        web=Web("https://t", "c"),
        reviewers=[Reviewer("alice")],
    )
    for name, value in ENV.items():
        monkeypatch.setenv(name, value)
    for name in ("TRIAGE_DEV_LOGIN", "TRIAGE_DEV", "DEV_LOGIN", "DEV"):
        monkeypatch.setenv(name, "alice")
    calls = []
    monkeypatch.setattr(config, "find", lambda: None)
    monkeypatch.setattr(config, "load", lambda path: cfg)
    monkeypatch.setattr(web.uvicorn, "run", lambda app, **kw: calls.append((app, kw["host"])))
    web.main(["--port", "1"])
    web.main(["--port", "1", "--host", "0.0.0.0"])
    assert [host for _, host in calls] == ["127.0.0.1", "0.0.0.0"]
    client = TestClient(calls[0][0], base_url="http://127.0.0.1:8000", client=("127.0.0.1", 1))
    assert client.get("/queue").status_code == 404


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
    # HTML from the server goes in only through one `DOMParser`, from a fetch of the same page.
    assert script.count("new DOMParser(") == 1
    assert re.findall(r"fetch\(([\w.]+)", script) == ["location.href", "form.action"]
