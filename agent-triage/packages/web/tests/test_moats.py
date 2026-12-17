"""The moat tests of the web process. See DESIGN.md, "Safety moats"."""

import subprocess
import sys

import pytest

from triage_overseer.config import Config, Web
from triage_web import app as web

ENV = {"TRIAGE_SESSION_SECRET": "s" * 40, "TRIAGE_OAUTH_CLIENT_SECRET": "client-secret"}


@pytest.mark.parametrize("name", ["GH_TOKEN", "GITHUB_TOKEN", "GH_READ_TOKEN"])
def test_web_has_no_token_and_no_model(tmp_path, name):
    cfg = Config(
        root=tmp_path,
        since="2026-12-01T00:00:00Z",
        repos=[],
        readable=[],
        defaults={},
        web=Web("https://t", "c"),
    )
    web.create_app(cfg, tmp_path / "db", env=ENV)
    for value in ("", "token"):
        with pytest.raises(SystemExit, match=name):
            web.create_app(cfg, tmp_path / "db", env=ENV | {name: value})

    code = "import sys, triage_web.app; print(*(m for m in sys.modules if 'triage' in m))"
    run = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    loaded = set(run.stdout.split())
    assert not any(m.startswith("triage_mcp") for m in loaded)
    overseer = {m for m in loaded if m.startswith("triage_overseer")}
    assert overseer == {"triage_overseer", "triage_overseer.store", "triage_overseer.config"}
    assert "triage_web.app" in loaded and "triage_assigner" in loaded
