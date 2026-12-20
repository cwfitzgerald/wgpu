"""The use of the Claude subscription, from the CodexBar CLI. See DESIGN.md, "Processes".

`poll`, the daemon and `triage` read it (`daemon.usage_reader`). The `usage` table keeps the last
good read. A failure keeps the old row. Only a fixed shape of numbers, times and short texts goes
into the row.
"""

import json
import logging
import math
import sqlite3
import subprocess
from datetime import datetime

from triage_core import store

log = logging.getLogger(__name__)

COMMAND = ["codexbar", "usage", "--provider", "claude", "--format", "json"]
TIMEOUT = 60
# The longest text that the row keeps of each label, summary or name.
TEXT_CHARS = 200


def read(run=subprocess.run) -> dict:
    """Run `COMMAND` and return the `parse` of its output. Raise `ValueError` on a failure."""
    try:
        done = run(
            COMMAND, capture_output=True, text=True, timeout=TIMEOUT, stdin=subprocess.DEVNULL
        )
    except FileNotFoundError:
        raise ValueError("codexbar is not on PATH") from None
    except subprocess.TimeoutExpired:
        raise ValueError(f"codexbar took over {TIMEOUT} s") from None
    if done.returncode != 0:
        raise ValueError(f"codexbar exited with code {done.returncode}")
    try:
        data = json.loads(done.stdout)
    except ValueError:
        raise ValueError("codexbar gave no JSON") from None
    return parse(data)


def parse(data) -> dict:
    """Return the usage of the `claude` entry of the CodexBar output. Raise `ValueError` if it has
    no valid window.

    The shape: `{"plan", "updated_at", "windows": [{"key", "label", "used_percent", "resets_at",
    "window_minutes", "pace_stage", "pace_summary"}], "cost": {"used", "limit", "currency",
    "period"} or None}`. A value that is not valid is None. `key` is `primary` (the session
    window), `secondary` (the weekly window) or `tertiary`, and None for each other window.
    """
    entries = data if isinstance(data, list) else [data]
    entry = next((e for e in entries if isinstance(e, dict) and e.get("provider") == "claude"), {})
    use, pace, labels = (_dict(entry.get(k)) for k in ("usage", "pace", "rateWindowLabels"))
    windows = [
        _window(use.get(key), key, labels.get(key) or key.title(), _dict(pace.get(key)))
        for key in ("primary", "secondary", "tertiary")
    ]
    extra = use.get("extraRateWindows")
    for w in extra if isinstance(extra, list) else []:
        w = _dict(w)
        windows.append(_window(w.get("window"), None, w.get("title"), {}))
    windows = [w for w in windows if w]
    if not windows:
        raise ValueError("codexbar gave no usage window of claude")
    cost = _dict(use.get("providerCost"))
    return {
        "plan": _text(use.get("loginMethod")),
        "updated_at": _time(use.get("updatedAt")),
        "windows": windows,
        "cost": {
            "used": _number(cost.get("used")),
            "limit": _number(cost.get("limit")),
            "currency": _text(cost.get("currencyCode")),
            "period": _text(cost.get("period")),
        }
        if cost
        else None,
    }


def update(db: sqlite3.Connection, last: str | None, run=subprocess.run) -> str | None:
    """Read the usage and store it as the one row of `usage`. Never raise an `Exception`.

    `last` is the error of the previous call, or None. Return the error of this call, or None.
    Log only a change of the error, so that a long outage logs once.
    """
    try:
        found = read(run)
        db.execute(
            "INSERT OR REPLACE INTO usage (id, read_at, data) VALUES (1, ?, ?)",
            (store.ts(store.now()), store.json_text(found)),
        )
        error = None
    except Exception as e:
        error = str(e) if isinstance(e, ValueError) else repr(e)
    if error != last:
        if error:
            log.warning("no Claude usage: %s", error)
        else:
            log.info("Claude usage: read again")
    return error


def _dict(value) -> dict:
    return value if isinstance(value, dict) else {}


def _text(value) -> str | None:
    return value[:TEXT_CHARS] if isinstance(value, str) and value else None


def _number(value) -> float | None:
    ok = isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)
    return value if ok else None


def _time(value) -> str | None:
    """An ISO 8601 time with a zone as `store.ts` text, else None."""
    try:
        dt = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    return store.ts(dt) if dt.tzinfo else None


def _window(value, key: str | None, label, pace: dict) -> dict | None:
    """A rate window with a used percent from 0 to 100, else None."""
    w = _dict(value)
    used = _number(w.get("usedPercent"))
    if used is None or not 0 <= used <= 100:
        return None
    minutes = _number(w.get("windowMinutes"))
    return {
        "key": key,
        "label": _text(label),
        "used_percent": used,
        "resets_at": _time(w.get("resetsAt")),
        "window_minutes": minutes if minutes and minutes > 0 else None,
        "pace_stage": _text(pace.get("stage")),
        "pace_summary": _text(pace.get("summary")),
    }
