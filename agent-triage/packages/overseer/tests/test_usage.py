import json
import logging
import subprocess
from types import SimpleNamespace

import pytest

from conftest import NOW
from triage_core import store
from triage_overseer import usage

# The output of `codexbar usage --provider claude --format json`, with a made-up account.
SAMPLE = [
    {
        "pace": {
            "primary": {
                "deltaPercent": 2,
                "stage": "slightlyAhead",
                "summary": "2% in deficit | Expected 5% used | Projected empty in 3h 18m",
                "willLastToReset": False,
            },
            "secondary": {
                "stage": "behind",
                "summary": "8% in reserve | Expected 82% used | Lasts until reset",
                "willLastToReset": True,
            },
        },
        "provider": "claude",
        "rateWindowLabels": {"primary": "Session", "secondary": "Weekly"},
        "source": "web",
        "usage": {
            "accountEmail": "someone@example.com",
            "accountOrganization": "Example Org",
            "details": [{"rows": [{"label": "Limit Reset Credits", "value": "3 available"}]}],
            "extraRateWindows": [
                {
                    "id": "claude-weekly-scoped-fable",
                    "title": "Fable only",
                    "window": {
                        "resetsAt": "2026-12-22T03:00:00Z",
                        "usedPercent": 39,
                        "windowMinutes": 10080,
                    },
                }
            ],
            "identity": {"loginMethod": "Claude Enterprise", "providerID": "claude"},
            "loginMethod": "Claude Enterprise",
            "primary": {
                "resetDescription": "Dec 20 at 3:50AM",
                "resetsAt": "2026-12-20T08:50:00Z",
                "usedPercent": 7,
                "windowMinutes": 300,
            },
            "providerCost": {
                "currencyCode": "USD",
                "limit": 500,
                "period": "Monthly cap",
                "updatedAt": "2026-12-20T04:04:50Z",
                "used": 0,
            },
            "secondary": {
                "resetsAt": "2026-12-22T03:00:00.250+00:00",
                "usedPercent": 74.5,
                "windowMinutes": 10080,
            },
            "tertiary": None,
            "updatedAt": "2026-12-20T04:04:50Z",
        },
        "version": "2.1.346",
    }
]


def fake(stdout="", code=0, error=None):
    """A fake `subprocess.run` that gives `stdout` and `code`, or raises `error`."""

    def run(cmd, **kwargs):
        assert cmd == usage.COMMAND and kwargs["timeout"] == usage.TIMEOUT
        if error:
            raise error
        return SimpleNamespace(returncode=code, stdout=stdout)

    return run


def test_parse_keeps_the_fixed_shape():
    window = {"resets_at": "2026-12-22T03:00:00Z", "window_minutes": 10080}
    assert usage.parse(SAMPLE) == {
        "plan": "Claude Enterprise",
        "updated_at": "2026-12-20T04:04:50Z",
        "windows": [
            {
                "key": "primary",
                "label": "Session",
                "used_percent": 7,
                "resets_at": "2026-12-20T08:50:00Z",
                "window_minutes": 300,
                "pace_stage": "slightlyAhead",
                "pace_summary": "2% in deficit | Expected 5% used | Projected empty in 3h 18m",
            },
            window
            | {
                "key": "secondary",
                "label": "Weekly",
                "used_percent": 74.5,
                "pace_stage": "behind",
                "pace_summary": "8% in reserve | Expected 82% used | Lasts until reset",
            },
            window
            | {
                "key": None,
                "label": "Fable only",
                "used_percent": 39,
                "pace_stage": None,
                "pace_summary": None,
            },
        ],
        "cost": {"used": 0, "limit": 500, "currency": "USD", "period": "Monthly cap"},
    }


def test_parse_drops_values_that_are_not_valid():
    entry = {
        "provider": "claude",
        "usage": {
            "primary": {"usedPercent": 7, "resetsAt": "soon", "windowMinutes": -1},
            "secondary": {"usedPercent": 140},
            "tertiary": {"usedPercent": True},
            "extraRateWindows": "no",
            "loginMethod": "x" * 500,
            "providerCost": {"used": float("nan"), "limit": "500"},
        },
    }
    found = usage.parse(entry)
    assert found["windows"] == [
        {
            "key": "primary",
            "label": "Primary",
            "used_percent": 7,
            "resets_at": None,
            "window_minutes": None,
            "pace_stage": None,
            "pace_summary": None,
        }
    ]
    assert found["plan"] == "x" * usage.TEXT_CHARS and found["updated_at"] is None
    assert found["cost"] == {"used": None, "limit": None, "currency": None, "period": None}
    for data in ([], {}, [{"provider": "codex", "usage": SAMPLE[0]["usage"]}], "text"):
        with pytest.raises(ValueError):
            usage.parse(data)


def test_update_stores_the_read_without_the_account(db, monkeypatch):
    monkeypatch.setattr(store, "now", lambda: NOW)
    assert usage.update(db, None, fake(json.dumps(SAMPLE))) is None
    row = db.execute("SELECT * FROM usage").fetchone()
    assert row["read_at"] == store.ts(NOW)
    assert json.loads(row["data"]) == usage.parse(SAMPLE)
    for secret in ("someone@example.com", "Example Org", "Limit Reset Credits"):
        assert secret not in row["data"]


@pytest.mark.parametrize(
    ("run", "error"),
    [
        (fake(error=FileNotFoundError()), "codexbar is not on PATH"),
        (fake(error=subprocess.TimeoutExpired("codexbar", 60)), "codexbar took over 60 s"),
        (fake(code=1), "codexbar exited with code 1"),
        (fake("not json"), "codexbar gave no JSON"),
        (fake("[]"), "codexbar gave no usage window of claude"),
        (fake(error=PermissionError("denied")), "PermissionError('denied')"),
    ],
)
def test_update_keeps_the_last_good_row(db, monkeypatch, caplog, run, error):
    monkeypatch.setattr(store, "now", lambda: NOW)
    usage.update(db, None, fake(json.dumps(SAMPLE)))
    before = db.execute("SELECT * FROM usage").fetchone()
    monkeypatch.setattr(store, "now", lambda: NOW.replace(hour=23))
    assert usage.update(db, None, run) == error
    assert dict(db.execute("SELECT * FROM usage").fetchone()) == dict(before)
    assert f"no Claude usage: {error}" in caplog.text


def test_update_logs_a_change_of_state_only(db, caplog):
    caplog.set_level(logging.INFO)
    missing = fake(error=FileNotFoundError())
    last = usage.update(db, None, missing)
    last = usage.update(db, last, missing)
    assert caplog.text.count("no Claude usage") == 1
    assert usage.update(db, last, fake(json.dumps(SAMPLE))) is None
    assert "Claude usage: read again" in caplog.text
