"""The data of each page, read from the database with plain SQL and `triage_assigner`.

`public_pr` makes the only view of a PR that a public page gets, with `public_review`,
`public_text`, `public_labels` and `priority_view`. The result of another function can hold private
model text. The functions read `run.output` and `run.labels` with defaults, as rows from older code
can lack newer keys.
"""

import contextlib
import functools
import json
import os
import re
import shutil
import sqlite3
import zoneinfo
from datetime import datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import triage_assigner as assigner
from triage_core import store
from triage_core.config import Config, label_key

TYPES = ("bug", "enhancement")
IMPACTS = ("webgpu", "native")
AUTHOR_CLASSES = ("maintainer", "contributor", "bot")
# The name of each `authorship`. `not_stated` has a name only in the table of the verdicts.
AUTHORSHIP = {
    "hand_written": "Hand-written",
    "ai_assisted": "AI-assisted",
    "ai_written": "AI-written",
}
CONFIDENCE = ("low", "medium", "high")
# The rows of `verdicts` that are public.
PUBLIC_VERDICTS = ("authorship", "type", "impact", "trivial")
FACTORS = ("size", "author", "concurrency", "wait")
SLUG = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
# The most rows that a list page shows.
LIMIT = 500


# The groups of the settings form: the title and the keys.
SETTING_GROUPS = {
    "Shares": (
        "share_webgpu_bug",
        "share_native_bug",
        "share_webgpu_enhancement",
        "share_native_enhancement",
    ),
    "Size": ("size_half", "size_floor"),
    "Author": ("author_floor", "author_half"),
    "Concurrency": ("concurrency_half",),
    "Wait": ("wait_days", "wait_cap"),
    "Queue and dispatches": ("queue_limit", "dispatch_hour", "expire_days"),
    "Model runs": ("max_session_percent", "max_weekly_percent", "max_concurrent_runs"),
}


# The label of each field of the settings form and of the `/me` form.
LABELS = {
    "share_webgpu_bug": "WebGPU bug",
    "share_native_bug": "Native bug",
    "share_webgpu_enhancement": "WebGPU enhancement",
    "share_native_enhancement": "Native enhancement",
    "size_half": "Lines for halfway",
    "size_floor": "Smallest size factor",
    "author_floor": "First-PR weight",
    "author_half": "Merged PRs for halfway",
    "concurrency_half": "Older PRs for half weight",
    "wait_days": "Days for +1",
    "wait_cap": "Highest wait factor",
    "queue_limit": "Queue limit",
    "dispatch_hour": "Dispatch hour",
    "expire_days": "Days to take back",
    "max_session_percent": "Session limit (%)",
    "max_weekly_percent": "Weekly limit (%)",
    "max_concurrent_runs": "Parallel runs",
    "timezone": "Time zone",
    "paused": "Paused",
    "theme": "Theme",
    "schedule": "Refill",
}
# The name of each value of `assigner.SCHEDULES`.
SCHEDULE_NAMES = {
    "daily": "Every day",
    "weekdays": "Monday to Friday",
    "twice a week": "Monday and Thursday",
    "weekly": "Monday",
    "never": "Never",
}


# The chart of each settings group with a factor: the factor, the name of x, each x, and the x that
# have a label.
CURVES = {
    "Size": (assigner.size_factor, "source lines", range(0, 2001, 50), (0, 200, 500, 1000, 2000)),
    "Author": (assigner.author_factor, "merged PRs", range(11), (0, 1, 2, 3, 5, 10)),
    "Concurrency": (
        assigner.concurrency_factor,
        "rank among the open PRs of the author",
        range(1, 11),
        (1, 2, 3, 5, 10),
    ),
    "Wait": (assigner.wait_factor, "days since ready", range(0, 361, 10), (0, 30, 90, 180, 360)),
}


def curve(title: str, settings: dict) -> dict | None:
    """The chart of the factor of a settings group, or None if the group has none.

    `x` of a point is a percentage of the width, from 5 to 95. `y` is in pixels, from 110 for 0 up
    to 25 for `top`, which is at least 1. `width` is the distance of two points.
    """
    if title not in CURVES:
        return None
    factor, name, xs, labels = CURVES[title]
    values = [(x, factor(settings, x)) for x in xs]
    top = max(1, *(value for _, value in values))
    return {
        "name": name,
        "width": 90 / (len(xs) - 1),
        "one": 110 - 85 / top,
        "points": [
            {
                "x": 5 + 90 * i / (len(xs) - 1),
                "y": 110 - 85 * value / top,
                "at": x,
                "value": value,
                "label": x in labels,
            }
            for i, (x, value) in enumerate(values)
        ],
    }


def shares(settings: dict) -> list[dict]:
    """The share of each category in percent, with the place `x` of its part in one bar."""
    keys = SETTING_GROUPS["Shares"]
    total = sum(settings[k] for k in keys)
    out, x = [], 0
    for key in keys:
        percent = 100 * settings[key] / total if total else 0
        name = CATEGORIES[key.removeprefix("share_")]
        out.append({"key": key, "name": name, "x": x, "percent": percent})
        x += percent
    return out


def field_errors(errors: dict) -> dict:
    """`errors` with the key of a field at the start of its message replaced by its label."""
    return {
        key: LABELS[key] + message.removeprefix(key)
        if key in LABELS and message.startswith(key)
        else message
        for key, message in errors.items()
    }


def setting_text(value) -> str:
    """A setting value as the form shows it, exact, with no `.0` on a whole number."""
    return str(int(value)) if float(value).is_integer() else repr(float(value))


def settings_form(current: dict) -> list[dict]:
    """The groups of `SETTING_GROUPS` for the settings form, with the `current` values."""
    return [
        {
            "title": title,
            "curve": curve(title, current),
            "fields": [
                {
                    "key": key,
                    "label": LABELS[key],
                    "value": setting_text(current[key]),
                    "limit": assigner.limit(key),
                }
                for key in keys
            ],
        }
        for title, keys in SETTING_GROUPS.items()
    ]


@functools.cache
def timezones() -> list[tuple[str, list[str]]]:
    """The IANA time zones, grouped by the part before the first `/`; names with none go last."""
    groups: dict[str, list[str]] = {}
    for name in sorted(zoneinfo.available_timezones()):
        region = name.split("/", 1)[0] if "/" in name else "Other"
        groups.setdefault(region, []).append(name)
    other = groups.pop("Other", [])
    return [*groups.items(), *([("Other", other)] if other else [])]


def github_url(repo: str, number: int) -> str | None:
    """The GitHub page of a PR, made from the slug and the number only."""
    if not SLUG.fullmatch(repo):
        return None
    return f"https://github.com/{repo}/pull/{int(number)}"


def _enum(value, allowed: tuple) -> str:
    return value if value in allowed else "unknown"


def _config_labels(cfg: Config, repo: str) -> tuple[set[str], set[str]]:
    """The labels of the free tags and of the path labels of a repository of the config."""
    found = cfg.repo(repo)
    return {t.label for t in found.free_tags}, {p.label for p in found.path_labels}


def label_colors(db) -> dict[str, dict[str, str]]:
    """The GitHub color of each label as 6 hex digits, by repository and `label_key`."""
    out = {}
    for r in db.execute("SELECT repo, name, color FROM label"):
        out.setdefault(r["repo"], {})[label_key(r["name"])] = r["color"]
    return out


def review(db, cfg: Config, pr) -> dict:
    """The `reviewers` of a PR, and its `phase`: the first of `PHASES` that one of them is in.

    A PR with no reviewer has "Waiting for author" or "No reviewer". An approval with no write
    access alone does not make a PR "Approved".
    """
    found = reviewers(db, pr)
    if not found:
        waiting = assigner.waits_on_author(pr, cfg)
        return {"reviewers": [], "phase": PHASES[1] if waiting else "No reviewer"}
    phase = min((r["phase"] for r in found), key=PHASES.index)
    write = any(getattr(cfg.reviewer(r["login"]), "write", False) for r in found)
    if phase == "Approved" and not write:
        phase = PHASES[0]
    return {"reviewers": found, "phase": phase}


def origins(by_path, by_model) -> list[dict]:
    """Each label of the two lists once, sorted, with its origin: `path`, `model` or `both`."""
    path, model = set(by_path), set(by_model)
    origin = {(True, True): "both", (True, False): "path", (False, True): "model"}
    return [{"label": x, "origin": origin[x in path, x in model]} for x in sorted(path | model)]


# The words of GitHub for the state of a review.
REVIEW_STATES = {
    "APPROVED": "Approved",
    "CHANGES_REQUESTED": "Changes requested",
    "COMMENTED": "Commented",
    "DISMISSED": "Review dismissed",
}


# The phases of the review of a PR with a reviewer.
PHASES = ("Review requested", "Waiting for author", "Approved")


def review_status(pr, a, partner=None) -> dict:
    """The review of the reviewer of an open assignment. `partner` is its partner assignment.

    `status` is the state of the review, in the words of GitHub, or None if the review of the
    co-reviewer cleared the assignment and the reviewer has none. As on GitHub, a comment does not
    replace an approval or a request for changes. `new_commits`: the PR has commits after the
    review. `phase` is one of `PHASES`; a review of the co-reviewer decides it.
    """
    if a["state"] == "active":
        return {"status": PHASES[0], "new_commits": False, "phase": PHASES[0]}

    def newest(login: str) -> tuple[str | None, str | None]:
        own = [x for x in json.loads(pr["reviews"]) if x["by"].lower() == login.lower()]
        states = [x["state"] for x in own if x["state"] != "COMMENTED"]
        word = REVIEW_STATES.get(states[-1] if states else "COMMENTED", "Commented")
        return (word, own[-1].get("head")) if own else (None, None)

    status, head = newest(a["reviewer"])
    decision = status
    if a["source"] != "co" and partner and partner["state"] == "reviewed":
        decision, co_head = newest(partner["reviewer"])
        head = head if status else co_head
    return {
        "status": status,
        "new_commits": head is not None and head != pr["head_sha"],
        "phase": "Approved" if decision == "Approved" else "Waiting for author",
    }


def reviewers(db, pr) -> list[dict]:
    """The reviewers of the open assignments of a PR, each with its `review_status`."""
    rows = db.execute(
        "SELECT * FROM assignment WHERE repo = ? AND number = ? AND state != 'ended' ORDER BY id",
        (pr["repo"], pr["number"]),
    ).fetchall()
    by_id = {a["id"]: a for a in rows}
    return [
        {"login": a["reviewer"]} | review_status(pr, a, by_id.get(a["partner_id"])) for a in rows
    ]


def public_review(pr: sqlite3.Row, run: sqlite3.Row, findings: list[dict]) -> dict | None:
    """The findings of a run as a public review, or None if the run is not `reviewed`.

    `verdict` comes from the findings only, so it tells nothing of the rest of the output. Its
    `confidence` is the highest of the findings that decide it, or None if they have none.
    """
    if not run["reviewed"]:
        return None
    decide = [f for f in findings if f["blocking"]] or findings
    if decide:
        verdict = "Changes needed" if decide[0]["blocking"] else "Minor problems"
    else:
        verdict = "No findings"
    levels = {f.get("confidence") for f in decide}
    return {
        "verdict": verdict,
        "confidence": next((x for x in ("high", "medium") if x in levels), None),
        "head": str(run["head_sha"]),
        "outdated": run["head_sha"] != pr["head_sha"],
        "findings": [
            {
                "path": f["path"] and str(f["path"]),
                "line": f["line"] and int(f["line"]),
                "title": str(f["title"]),
                "text": str(f["text"]),
                "blocking": bool(f["blocking"]),
                "confidence": _enum(f.get("confidence"), CONFIDENCE),
            }
            for f in findings
        ],
    }


def public_text(output: dict) -> dict:
    """The public texts of an output, less the findings and the reasons of labels, in a new dict."""
    return {
        "summary": str(output["summary"]),
        "authorship": AUTHORSHIP.get(output["authorship"]["value"]),
        "verdicts": [v for v in verdicts(output) if v["name"] in PUBLIC_VERDICTS],
        "related": [
            {
                "repo": str(r["repo"]),
                "number": int(r["number"]),
                "relation": str(r["relation"]),
                "confidence": _enum(r["confidence"], CONFIDENCE),
                "reason": str(r["reason"]),
            }
            for r in output["related"]
        ],
    }


def public_pr(
    pr: sqlite3.Row,
    run: sqlite3.Row | None,
    entry: dict | None,
    cfg: Config,
    review: dict | None = None,
) -> dict:
    """The public view of a PR: GitHub facts, fixed values, `public_review`, `public_text` and
    `public_labels`, in a new dict.

    `text` is None if the run is not `described`. `label_table` is for the PR page. `labels` are the
    free tags and the path labels of the config that the run holds, less the path labels that the
    model dropped. `review` is the result of `review`: its `reviewers` and its `phase`. A draft gets
    the facts and the `reviewers` only. A PR with no `ok` run, or whose run has an injection
    verdict, gets the facts only: a dispatched PR had an `ok` run with no injection verdict, so its
    reviewer would show which of the two it is.
    """
    view = {
        "repo": str(pr["repo"]),
        "number": int(pr["number"]),
        "title": str(pr["title"]),
        "author": str(pr["author"]),
        "author_class": _enum(pr["author_class"], AUTHOR_CLASSES),
        "author_merged": None if pr["author_merged"] is None else int(pr["author_merged"]),
        "state": str(pr["state"]),
        "draft": bool(pr["draft"]),
        "size": int(pr["size"]),
        "size_test": None if pr["size_test"] is None else int(pr["size_test"]),
        "size_generated": None if pr["size_generated"] is None else int(pr["size_generated"]),
        "ready_at": str(pr["ready_at"]),
        "updated_at": str(pr["updated_at"]),
        "reviewers": [],
        "phase": None,
        "classified": False,
    }
    output = json.loads(run["output"]) if run is not None and entry is not None else None
    hidden = output is None or output["injection"]["verdict"] is not False
    if view["draft"] or not hidden:
        view["reviewers"] = [
            {
                "login": str(r["login"]),
                "status": r["status"] and str(r["status"]),
                "new_commits": bool(r["new_commits"]),
            }
            for r in (review["reviewers"] if review else ())
        ]
    if view["draft"] or hidden:
        return view
    free, paths = _config_labels(cfg, view["repo"])
    tags = {t.get("label") for t in output.get("tags", []) if isinstance(t, dict)}
    found = json.loads(run["labels"] or "{}")
    by_path = [x for x in found.get("by_path", []) if x not in found.get("dropped", [])]
    view.update(
        {
            "classified": True,
            "phase": review and str(review["phase"]),
            "review": public_review(pr, run, output["findings"]),
            "text": public_text(output) if run["described"] else None,
            "labels": sorted({x for x in by_path if x in paths} | {x for x in tags if x in free}),
            "label_table": public_labels(pr, run, cfg),
        }
    )
    return view | priority_view(entry)


def public_labels(pr: sqlite3.Row, run: sqlite3.Row, cfg: Config) -> dict:
    """The public part of `run_labels`: the labels of the config and those on GitHub.

    The rows have the confidences and the reasons only if the run is `described`.
    """
    repo = cfg.repo(pr["repo"])
    known = {x.label for x in (*repo.tags, *repo.path_labels)}
    told = run["described"]
    return {
        "labels": [
            {
                "label": str(x["label"]),
                "origin": str(x["origin"]),
                "status": [str(word) for word in x["status"]],
                "dropped": bool(x["dropped"]),
                "confidence": _enum(x.get("confidence"), CONFIDENCE) if told else None,
                "reason": str(x["reason"]) if told and x["reason"] else None,
            }
            for x in run_labels(run, json.loads(pr["labels"]))["labels"]
            if x["label"] in known or x["human"] is not None
        ]
    }


def priority_view(entry: dict) -> dict:
    """The fixed values of a priority entry, in a new dict."""
    inputs = entry["inputs"]
    merged = inputs["author_merged"]
    return {
        "type": _enum(inputs["type"], TYPES),
        "impact": _enum(inputs["impact"], IMPACTS),
        "category": CATEGORIES[entry["category"]],
        "weight": float(entry["weight"]),
        "factors": {k: float(entry["factors"][k]) for k in FACTORS},
        "inputs": {
            "author_class": _enum(inputs["author_class"], AUTHOR_CLASSES),
            "author_merged": None if merged is None else int(merged),
            "size": int(inputs["size"]),
            "rank": int(inputs["rank"]),
            "days": float(inputs["days"]),
        },
    }


def weigh(db, cfg: Config, pr, run: sqlite3.Row | None, settings: dict, now: datetime):
    """The priority entry of a PR with its classification `run`, or None if `run` is None."""
    if run is None:
        return None
    return assigner.priority(pr, run, settings, now, assigner.rank(db, pr), cfg)


# The name of each category of a priority entry.
CATEGORIES = {
    "maintainer": "maintainer",
    "webgpu_bug": "WebGPU bug",
    "native_bug": "native bug",
    "webgpu_enhancement": "WebGPU enhancement",
    "native_enhancement": "native enhancement",
}


def plural(n, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def tiles(factors: dict, inputs: dict, settings: dict) -> list[dict]:
    """The factors of a weight as tiles: name, value, the input that made it, and a bar.

    `inputs` holds the inputs of a priority entry. `bar` is the value divided by the top of the
    factor's range, and `one` the place of 1 on it; `pull` is `down` below 1, `up` above 1, else
    `none`.
    """
    contributor = inputs["author_class"] not in ("maintainer", "bot")
    always = f"{inputs['author_class']}: always 1"
    merged = inputs["author_merged"]
    texts = {
        "size": plural(inputs["size"], "source line"),
        "author": plural(merged or 0, "merged PR") if contributor else always,
        "concurrency": f"rank {inputs['rank']} of the author's open PRs" if contributor else always,
        "wait": f"{inputs['days']:.1f} days since ready",
    }
    tops = {
        "size": 1,
        "author": 1,
        "concurrency": 1,
        "wait": max(settings.get("wait_cap", 1), 1),
    }
    out = []
    for name in FACTORS:
        value = float(factors[name])
        top = tops[name]
        out.append(
            {
                "name": name,
                "value": value,
                "input": texts[name],
                "bar": max(0.0, min(1.0, value / top)),
                "one": min(1.0, 1 / top),
                "pull": "down" if value < 1 else "up" if value > 1 else "none",
            }
        )
    return out


def find_pr(db, repo: str, number: int) -> sqlite3.Row | None:
    return db.execute("SELECT * FROM pr WHERE repo = ? AND number = ?", (repo, number)).fetchone()


def index(db, cfg: Config, settings: dict, now: datetime) -> tuple[list[dict], list[dict]]:
    """The public view of each open PR of the config, in two groups.

    The first group holds each PR that `public_pr` classifies, by category in the order of
    `CATEGORIES`, then highest weight first. The second group holds each other open PR, newest
    `ready_at` first.
    """
    # With `GROUP BY`, SQLite takes each bare column from the row that has `max(run.id)`.
    runs = db.execute(
        "SELECT run.repo, run.number, max(run.id) AS id, run.head_sha,"
        f" {store.JUDGED}, {store.PUBLIC}"
        f" FROM run JOIN pr USING (repo, number) {store.DISMISSAL}"
        " WHERE run.status = 'ok' AND pr.state = 'open'"
        " GROUP BY run.repo, run.number"
    )
    by_pr = {(r["repo"], r["number"]): r for r in runs}
    classified, others = [], []
    for pr in sorted(store.open_prs(db, cfg), key=lambda p: p["ready_at"], reverse=True):
        run = by_pr.get((pr["repo"], pr["number"]))
        entry = weigh(db, cfg, pr, run, settings, now)
        view = public_pr(pr, run, entry, cfg, review(db, cfg, pr))
        (classified if view["classified"] else others).append(view)
    order = list(CATEGORIES.values())
    classified.sort(key=lambda v: (order.index(v["category"]), -v["weight"]))
    return classified, others


def freshness(db, cfg: Config, now: datetime) -> list[dict]:
    """The time of the last PR facts refresh of each repository of the config, or None.

    `stale` is true if it is None or older than 3 poll intervals.
    """
    at = {r["repo"]: r["at"] for r in db.execute("SELECT repo, at FROM refresh")}
    limit = timedelta(minutes=3 * cfg.poll_minutes)
    return [
        {
            "repo": r.slug,
            "at": at.get(r.slug),
            "stale": r.slug not in at or now - store.parse(at[r.slug]) > limit,
        }
        for r in cfg.repos
    ]


def dismissals(db, run: int | None = None, pr: tuple[str, int] | None = None) -> list[dict]:
    """The dismissed injection verdicts, newest first: all, or those of a run or of a PR."""
    rows = db.execute(
        "SELECT d.*, run.repo, run.number, pr.title,"
        " json_extract(run.output, '$.injection.quote') AS quote"
        " FROM dismissal d JOIN run ON run.id = d.run_id JOIN pr USING (repo, number)"
        " WHERE ? IN (run.id, 0) AND ? IN (run.repo, '') AND ? IN (run.number, 0)"
        " ORDER BY d.at DESC, d.run_id DESC LIMIT ?",
        (run or 0, *(pr or ("", 0)), LIMIT),
    )
    return [dict(r) for r in rows]


def not_classified(db, cfg: Config, pr, now: datetime) -> dict:
    """Why an open PR of the second group of `index` has no public classification.

    `text` is the reason, and `run` the run that it names, if any.
    """
    runs = store.runs(db, pr["repo"], pr["number"])
    if running := [r for r in runs if r["status"] == "running"]:
        return {"text": "running", "run": dict(running[-1])}
    if pr["draft"]:
        return {"text": "draft", "run": None}
    if run := store.classification(db, pr["repo"], pr["number"]):
        return {"text": "injection verdict", "run": dict(run)}
    if not runs:
        return {"text": "waiting for a first run", "run": None}
    trigger, reason = store.run_state(pr, runs, cfg, now)
    text = "waiting for a retry" if trigger == "retry" else reason
    return {"text": text, "run": dict(runs[-1])}


def pr_private(db, cfg: Config, pr, run, entry: dict | None, now: datetime) -> dict:
    """The maintainer part of the PR page.

    `run` is the classification, and `entry` the result of `weigh`. `said`, `review`, `labels` and
    `entry` take the place of the public values, also for a PR whose public view has none.
    """
    repo, number = pr["repo"], pr["number"]
    runs = store.runs(db, repo, number)
    trigger, reason = store.run_state(pr, runs, cfg, now)
    request = db.execute(
        "SELECT * FROM request WHERE repo = ? AND number = ?", (repo, number)
    ).fetchone()
    assignments = db.execute(
        "SELECT * FROM assignment WHERE repo = ? AND number = ? ORDER BY id", (repo, number)
    ).fetchall()
    by_id = {a["id"]: a for a in assignments}
    ids = [str(x) for x in by_id]
    audit_rows = db.execute(
        "SELECT * FROM audit WHERE kind = 'assignment' AND subject IN"
        f" ({', '.join('?' * len(ids))}) ORDER BY id",
        ids,
    ).fetchall()
    said = model_said(db, cfg, run)
    held = any(a["state"] != "ended" for a in assignments)
    return {
        "said": said,
        "review": said and public_review(pr, run, said["findings"]),
        "labels": run_labels(run, json.loads(pr["labels"])),
        "trigger": trigger,
        "run_reason": reason,
        "request": request and dict(request),
        "running": any(r["status"] == "running" for r in runs),
        "pool_reason": assigner.pool_reason(db, cfg, repo, number, now),
        "entry": entry and priority_view(entry),
        "assignments": [
            dict(a)
            | {
                "waits": waits(a, getattr(cfg.reviewer(a["reviewer"]), "write", True)),
            }
            | (review_status(pr, a, by_id.get(a["partner_id"])) if a["state"] != "ended" else {})
            for a in assignments
        ],
        "blocked": blocked(assignments),
        "dismissed": dismissals(db, pr=(repo, number)),
        "can_assign": pr["state"] == "open" and not pr["draft"] and not held,
        "audit": [dict(a) for a in audit_rows],
        "runs": [dict(r) | {"seconds": seconds(r)} for r in reversed(runs)],
    }


def waits(a, write: bool) -> bool:
    """True if `a`, an assignment of a reviewer with write access `write`, waits for a
    co-reviewer.
    """
    return (
        not write
        and a["state"] != "ended"
        and a["source"] in ("dispatch", "manual")
        and not a["partner_id"]
    )


def blocked(assignments) -> list[dict]:
    """The reviewers that are blocked from a PR, by the `given_back` assignments of the PR: the
    login and the time of the newest one.
    """
    out = {}
    for a in assignments:
        if a["end_reason"] == "given_back":
            out[a["reviewer"].lower()] = {"login": a["reviewer"], "at": a["ended_at"]}
    return list(out.values())


# The marks of `run.labels` that the label table shows, with their status words.
MARKS = {
    "new": "new",
    "virtual": "virtual",
    "skipped": "skipped",
    "dropped": "dropped by model",
}


def run_labels(run, github: list[dict] = ()) -> dict:
    """The label table of a run or a PR.

    First each label of the `ok` run `run`, if not None, with its origin, the model's reason of a
    free tag or of a dropped path label, and the marks of `run.labels`. Then each other label of
    `github`, the labels of the PR on GitHub, with the origin `human` or `not_human`. A label of
    `github` has its `human` flag; each other label has `human` None. `status` is the words of the
    marks and of `on GitHub`.
    """
    found = json.loads(run["labels"] or "{}") if run else {}
    output = json.loads(run["output"]) if run else {}
    tags = {t.get("label"): t for t in output.get("tags", []) if isinstance(t, dict)}
    reasons = {label: t.get("reason") for label, t in tags.items()}
    # A drop that an injection verdict withholds is not in `dropped`, and shows no reason.
    reasons |= {
        d.get("label"): d.get("reason")
        for d in output.get("drop", [])
        if isinstance(d, dict) and d.get("label") in found.get("dropped", [])
    }
    # Matched as `label_key` matches: case and spaces ignored.
    on = {label_key(x["name"]): x for x in github}
    ran = origins(found.get("by_path", []), found.get("by_model", []))
    flag = {True: ["on GitHub (human)"], False: ["on GitHub (not human)"], None: []}
    items = [
        item
        | {
            "reason": reasons.get(item["label"]),
            "confidence": tags.get(item["label"], {}).get("confidence"),
            "human": on.get(label_key(item["label"]), {}).get("human"),
        }
        | {m: item["label"] in found.get(m, []) for m in MARKS}
        for item in ran
    ]
    for item in items:
        item["status"] = [word for m, word in MARKS.items() if item[m]] + flag[item["human"]]
    items += [
        {"label": x["name"], "origin": "human" if x["human"] else "not_human", "reason": None}
        | {"human": x["human"]}
        | dict.fromkeys(MARKS, False)
        | {"status": ["on GitHub"]}
        for key, x in on.items()
        if key not in {label_key(i["label"]) for i in ran}
    ]
    return {
        "run_id": run["id"] if run else None,
        "labels": items,
        "withheld": found.get("withheld") is True,
    }


def run_page(db, cfg: Config, run_id: int) -> dict | None:
    """The run page: the run, its input sections, output, usage and attempts, or None."""
    run = db.execute("SELECT * FROM run WHERE id = ?", (run_id,)).fetchone()
    if run is None:
        return None
    attempts = []
    for a in db.execute("SELECT * FROM attempt WHERE run_id = ? ORDER BY n", (run_id,)):
        attempt = dict(a)
        for key in ("errors", "transcript", "tool_calls", "usage"):
            attempt[key] = json.loads(a[key] or "null")
        attempt["usage"] = attempt["usage"] or {}
        attempt["tokens"] = {
            name: attempt["usage"][key] for key, name in TOKENS.items() if key in attempt["usage"]
        }
        attempt["turns"], attempt["unmatched"] = transcript_turns(
            attempt["transcript"], attempt["tool_calls"], lambda r, n: pr_href(db, cfg, r, n)
        )
        attempts.append(attempt)
    dismissed = dismissals(db, run=run_id)
    judged = dict(run) | ({"labels": dismissed[0]["labels"]} if dismissed else {})
    sections = input_sections(run["input"] or "")
    files = {s["path"]: s["id"] for s in sections if s.get("path")}
    key = (run["repo"], run["number"], run_id)
    before = db.execute(
        "SELECT max(id) FROM run WHERE repo = ? AND number = ? AND id < ?", key
    ).fetchone()[0]
    after = db.execute(
        "SELECT min(id) FROM run WHERE repo = ? AND number = ? AND id > ?", key
    ).fetchone()[0]
    return {
        "run": dict(run),
        "attempts": attempts,
        "sections": sections,
        "said": model_said(db, cfg, run, files),
        "labels": run_labels(judged) if run["output"] else None,
        "dismissed": dismissed,
        "usage": usage(attempts),
        "seconds": seconds(run),
        "before": before,
        "after": after,
    }


def seconds(run) -> float | None:
    """The seconds from the start to the end of a run, or None if it has not ended."""
    try:
        start, end = store.parse(run["started_at"]), store.parse(run["finished_at"])
    except (TypeError, ValueError):
        return None
    return (end - start).total_seconds()


# The header line of an input section: the line, the kind, and the metadata JSON if any.
SECTION = re.compile(r"^(===== triage:([a-z-]+)(?: (.*))? =====)(?:\n|\Z)", re.M)


def input_sections(text: str) -> list[dict]:
    """The sections of a user message (see DESIGN.md, "Input").

    Each has an `id` for a link, the `kind`, a short `title`, the `header` line, the `text` and,
    for a file, the `path`. Text before the first header is a section of kind `start`. The `end`
    section goes. `document.defuse` makes sure that only a real header starts with the marker.
    """
    parts = SECTION.split(text)
    # After the text before the first header, each header gives four parts: the line, the kind,
    # the metadata and the text up to the next header.
    found = [("", "start", None, parts[0])]
    found += zip(parts[1::4], parts[2::4], parts[3::4], parts[4::4], strict=True)
    out = []
    for header, kind, meta, body in found:
        if kind == "end" or (kind == "start" and not body):
            continue
        try:
            meta = json.loads(meta or "{}")
        except ValueError:
            meta = {}
        meta = meta if isinstance(meta, dict) else {}
        path = meta.get("path")
        out.append(
            {
                "id": f"in-{len(out) + 1}",
                "kind": kind,
                "title": _section_title(kind, meta),
                "header": header,
                "text": body,
                "path": path if kind == "file" and isinstance(path, str) else None,
                "short": _short(body),
            }
        )
    return out


def _section_title(kind: str, meta: dict) -> str:
    """A short name of a section from its metadata: the path of a file or thread, the author of
    a comment or review.
    """
    if "path" in meta:
        line = meta.get("line")
        return f"{meta['path']}:{line}" if isinstance(line, int) else str(meta["path"])
    if "author" in meta:
        state = f", {meta['state'].lower()}" if isinstance(meta.get("state"), str) else ""
        return f"{meta['author']}{state}"
    return ""


# The `usage` keys of an attempt, with the name that the page shows. The output has the thinking.
TOKENS = {
    "input_tokens": "input",
    "output_tokens": "output",
    "thinking_tokens": "thinking",
    "cache_creation_input_tokens": "cache write",
    "cache_read_input_tokens": "cache read",
}


def all_input(tokens: dict) -> int:
    """All input tokens of `tokens`, by the names of `TOKENS`: also the cache writes and reads."""
    return tokens["input"] + tokens["cache write"] + tokens["cache read"]


def usage(attempts: list[dict]) -> dict:
    """The tokens of `TOKENS` summed over the attempts, `read_in`: all input tokens, `cached`: the
    part of them that the cache gave or None, the CLI seconds and the tool calls.
    """
    tokens = {name: sum(a["usage"].get(key, 0) for a in attempts) for key, name in TOKENS.items()}
    read_in = all_input(tokens)
    times = [a["duration_ms"] for a in attempts if a["duration_ms"] is not None]
    return {
        "tokens": tokens,
        "read_in": read_in,
        "cached": tokens["cache read"] / read_in if read_in else None,
        "seconds": sum(times) / 1000 if times else None,
        "tool_calls": sum(len(a["tool_calls"]) for a in attempts),
    }


def pr_href(db, cfg: Config, repo, number) -> str | None:
    """The link of an issue or PR that model or tool output names, or None.

    Only a repository of the config with a positive integer number gets a link: its PR page if the
    `pr` table has the row, else the issue on GitHub, which goes to the PR if it is one. The URL
    holds only the slug of the config and the integer, so no model text goes into it.
    """
    # Not `cfg.repo`, which raises: an unknown repository gets no link.
    slug = next((r.slug for r in cfg.repos if r.slug == repo), None)
    if slug is None or type(number) is not int or number < 1:
        return None
    if find_pr(db, slug, number) is None:
        return f"https://github.com/{slug}/issues/{number}"
    return f"/pr/{slug}/{number}"


# The colour of each verdict that is true. A false verdict has none.
TRUE_TONES = {"injection": "bad", "security": "bad", "serious_fix": "warn", "trivial": "ok"}


def verdicts(output: dict) -> list[dict]:
    """The classification and the verdicts of an output, as rows of the verdict table."""
    kind = output.get("type") or {}
    rows = [("type", str(kind.get("value")), "info", kind.get("confidence"), kind.get("reason"))]
    if isinstance(output.get("authorship"), dict):
        a = output["authorship"]
        name = AUTHORSHIP.get(a.get("value"), "Not stated")
        rows.insert(0, ("authorship", name, "info", a.get("confidence"), a.get("reason")))
    if isinstance(output.get("webgpu"), dict):
        w = output["webgpu"]
        impact = "webgpu" if w.get("verdict") else "native"
        rows.append(("impact", impact, "info", w.get("confidence"), w.get("reason")))
    for name in ("injection", "security", "serious_fix", "trivial"):
        v = output.get(name) or {}
        true = v.get("verdict") is True
        reason = v.get("quote") if name == "injection" else v.get("reason")
        tone = TRUE_TONES[name] if true else ""
        value = "yes" if true else "no"
        rows.append((name.replace("_", " "), value, tone, v.get("confidence"), reason))
    keys = ("name", "value", "tone", "confidence", "reason")
    return [dict(zip(keys, row, strict=True)) for row in rows]


def flags(output: dict) -> list[dict]:
    """The verdicts of an output that are true, as badges."""
    reach = (output.get("security") or {}).get("reach")
    names = {"security": f"Security ({reach})"} if reach in ("web", "native") else {}
    return [
        {
            "name": names.get(v["name"], v["name"].capitalize()),
            "tone": v["tone"],
            "confidence": v["confidence"],
            "reason": v["reason"],
        }
        for v in verdicts(output)
        if v["tone"] and v["tone"] != "info"
    ]


def linked(db, cfg: Config, items: list[dict]) -> list[dict]:
    """The `related` items of an output, each with its link, and its state if it is a PR of the
    `pr` table that is not open."""
    out = []
    for r in items:
        href = pr_href(db, cfg, r.get("repo"), r.get("number"))
        pr = find_pr(db, r["repo"], r["number"]) if href else None
        state = pr["state"] if pr and pr["state"] != "open" else None
        out.append(r | {"href": href, "state": state})
    return out


def model_said(db, cfg: Config, run, files: dict[str, str] | None = None) -> dict | None:
    """The output of an `ok` run for a page, or None.

    `files` maps a file path to the id of its input section, for a link from a finding.
    """
    if run is None or not run["output"]:
        return None
    output = json.loads(run["output"])
    files = files or {}
    findings = [
        f | {"anchor": files.get(f.get("path"))}
        for f in output.get("findings", [])
        if isinstance(f, dict)
    ]
    return {
        "run_id": run["id"],
        "summary": output.get("summary"),
        "verdicts": verdicts(output),
        "flags": flags(output),
        "findings": findings,
        "related": linked(db, cfg, output.get("related", [])),
    }


# The prefix of the tool names of the MCP server in the transcript.
MCP_PREFIX = re.compile(r"mcp__[A-Za-z0-9_-]+?__")
# A tool result or an input section longer than this, in lines or characters, starts closed.
SHORT_LINES, SHORT_CHARS = 12, 1500


def transcript_turns(
    transcript: list[dict], calls: list[dict], href
) -> tuple[list[dict], list[dict]]:
    """The transcript of an attempt as turns, and the MCP tool calls that match no tool use.

    Each `tool_use` gets its `tool_result` by id and the first unmatched MCP call of the same
    tool whose arguments hold its input, which must be a JSON object: `args`, the input as
    `(key, JSON text)` pairs, and `call` with `chars`, `items` and `error`. A result with no tool
    use is a turn of its own. `href` gives the link of an item, or None. If the entries have `at`,
    `seconds` of a tool turn is the time to its result, and of each other turn the time since the
    entry before it.
    """
    results = {e.get("id"): e for e in transcript if e.get("kind") == "tool_result"}
    uses = {e.get("id") for e in transcript if e.get("kind") == "tool_use"}
    free = list(calls)
    turns = []
    last = 0
    for e in transcript:
        kind = e.get("kind")
        since, last = _seconds(last, e.get("at")), e.get("at")
        if kind == "tool_result":
            if e.get("id") not in uses:
                turns.append({"kind": "result", "result": _result(e)})
            continue
        if kind != "tool_use":
            turns.append(e | {"seconds": since})
            continue
        tool = MCP_PREFIX.sub("", e.get("tool", ""), count=1)
        try:
            args = json.loads(e.get("input", ""))
        except ValueError:
            args = None
        call = next((c for c in free if _matches(c, tool, args)), None)
        if call is not None:
            free.remove(call)
            call = _call(call, href)
        pairs = None
        if isinstance(args, dict) and tool != "StructuredOutput":
            pairs = [(k, v if isinstance(v, str) else json.dumps(v)) for k, v in args.items()]
        turns.append(
            e
            | {
                "kind": "tool",
                "tool": tool,
                "args": pairs,
                "result": _result(results.get(e.get("id"))),
                "call": call,
                "seconds": _seconds(e.get("at"), results.get(e.get("id"), {}).get("at")),
            }
        )
    return turns, [_call(c, href) for c in free]


def _seconds(start: float | None, end: float | None) -> float | None:
    return None if start is None or end is None else end - start


def _matches(call: dict, tool: str, args) -> bool:
    """True if `call` is of `tool` and its arguments hold each pair of the object `args`."""
    given = call.get("args")
    if call.get("tool") != tool or not isinstance(args, dict) or not isinstance(given, dict):
        return False
    return all(given.get(k) == v for k, v in args.items())


def _call(call: dict, href) -> dict:
    """An MCP call with a link for each item that has one."""
    items = [
        i | {"href": href(i.get("repo"), i.get("number"))}
        for i in call.get("items") or []
        if isinstance(i, dict)
    ]
    return call | {"items": items}


def _short(text: str) -> bool:
    """True if `text` has at most `SHORT_LINES` lines and `SHORT_CHARS` characters."""
    return text.count("\n") < SHORT_LINES and len(text) <= SHORT_CHARS


def _result(entry: dict | None) -> dict | None:
    if entry is None:
        return None
    text = entry.get("text", "")
    lines = text.count("\n") + 1 if text else 0
    return entry | {"lines": lines, "short": _short(text)}


def queue(db, login: str) -> list[dict]:
    """The assignments of a reviewer that are not ended, with the title, the author and its class,
    the size and the draft flag of each PR, its `review_status`, the reviewer of its partner, and
    the summary, the flags and the number of findings of its newest `ok` run, and `outdated`: the PR
    has another head than that run.
    """
    partners = {r["id"]: r for r in db.execute("SELECT * FROM assignment WHERE state != 'ended'")}
    items = []
    for a in assigner.queue(db, login):
        pr = find_pr(db, a["repo"], a["number"])
        run = store.classification(db, a["repo"], a["number"])
        output = json.loads(run["output"]) if run else {}
        partner = partners.get(a["partner_id"])
        items.append(
            dict(a)
            | {
                "title": pr["title"] if pr else "",
                "author": pr["author"] if pr else "",
                "author_class": pr["author_class"] if pr else "",
                "size": pr["size"] if pr else None,
                "size_test": pr["size_test"] if pr else None,
                "size_generated": pr["size_generated"] if pr else None,
                "draft": bool(pr["draft"]) if pr else False,
                "partner": partner and partner["reviewer"],
                "summary": output.get("summary", ""),
                "flags": flags(output),
                "findings": len(output.get("findings", [])),
                "outdated": bool(run and pr and run["head_sha"] != pr["head_sha"]),
            }
            | (review_status(pr, a, partner) if pr else {"phase": PHASES[a["state"] == "reviewed"]})
        )
    return items


def queue_groups(items: list[dict]) -> dict[str, list[dict]]:
    """The items of a `queue` by phase, and the drafts. In "Waiting for author", the PRs with new
    commits go first."""
    groups = {name: [] for name in (*PHASES, "Draft")}
    for a in items:
        groups["Draft" if a["draft"] else a["phase"]].append(a)
    groups["Waiting for author"].sort(key=lambda a: not a["new_commits"])
    return groups


def next_dispatch(db, reviewer: dict, hour: int, now: datetime) -> dict | None:
    """The next scheduled dispatch of a reviewer, as `assigner.scheduled_dispatches` makes it, or
    None if the reviewer is paused or has no day in its schedule.

    `due` is true if `assigner.due_day` gives a day: the daemon makes it after the due runs. Else
    `at` is the local time of the dispatch and `hours` the hours until then.
    """
    days = assigner.SCHEDULES[reviewer["schedule"]]
    if reviewer["paused"] or not days:
        return None
    if assigner.due_day(db, reviewer, hour, now):
        return {"due": True}
    zone = ZoneInfo(reviewer["timezone"])
    local = now.astimezone(zone)
    query = "SELECT max(local_date) FROM dispatch WHERE kind = 'scheduled' AND reviewer = ?"
    done = db.execute(query, (reviewer["login"],)).fetchone()[0] or ""
    day = local.date()
    if local.hour >= hour:
        day += timedelta(days=1)
    # A change of the time zone can put a done day after today.
    while day.weekday() not in days or day.isoformat() <= done:
        day += timedelta(days=1)
    at = datetime.combine(day, time(hour), zone)
    return {"due": False, "at": at, "hours": (at - now).total_seconds() / 3600}


def board(db, reviewer: dict, now: datetime, hour: int) -> dict:
    """A reviewer with its `queue_groups`, and the first group as slots: the assignments up to the
    limit, the free slots and the assignments over the limit. The other groups use no slot. Also
    its last dispatch and its next scheduled dispatch. `waits` marks an assignment that waits for a
    co-reviewer.
    """
    items = queue(db, reviewer["login"])
    for a in items:
        a["waits"] = waits(a, reviewer["write"])
    groups = queue_groups(items)
    active = groups[PHASES[0]]
    limit = reviewer["queue_limit"]
    last = db.execute(
        "SELECT id, at, kind, picks FROM dispatch WHERE reviewer = ? ORDER BY id DESC LIMIT 1",
        (reviewer["login"],),
    ).fetchone()
    return reviewer | {
        "groups": groups,
        "filled": active[:limit],
        "empty": max(0, limit - len(active)),
        "over": active[limit:],
        "last_dispatch": last and dict(last) | {"picks": len(json.loads(last["picks"]))},
        "next_dispatch": next_dispatch(db, reviewer, hour, now),
        "local": now.astimezone(ZoneInfo(reviewer["timezone"])),
    }


def boards(db, cfg: Config, now: datetime) -> list[dict]:
    """The `board` of each reviewer of the config."""
    hour = int(assigner.settings(db)["dispatch_hour"])
    return [board(db, r, now, hour) for r in assigner.reviewers(db, cfg)]


def system(db, cfg: Config, now: datetime) -> dict:
    """The pool size, the open PRs that wait for a run by trigger, the count of the due runs, also
    the requested ones, and the `running` runs.
    """
    waiting = dict.fromkeys(("first", "retry", "head"), 0)
    requests = store.requests(db)
    due = 0
    for pr in store.open_prs(db, cfg):
        found = store.runs(db, pr["repo"], pr["number"])
        trigger, _ = store.run_state(pr, found, cfg, now)
        asked = (pr["repo"], pr["number"]) in requests
        due += bool(trigger or (asked and not any(r["status"] == "running" for r in found)))
        if trigger in waiting:
            waiting[trigger] += 1
    running = db.execute(
        "SELECT id, repo, number, trigger, started_at FROM run WHERE status = 'running' ORDER BY id"
    ).fetchall()
    return {
        "pool": len(assigner.pool(db, cfg, now)),
        "waiting": waiting,
        "due": due,
        "running": [dict(r) for r in running],
    }


# The time after `daemon.due` at which the daemon is overdue.
DAEMON_GRACE = timedelta(minutes=2)


def daemon_status(db, now: datetime) -> dict:
    """The `daemon` row with its `status`: "Sleeping", "Working", "Overdue", "Stopped", or "Not
    started" with no row. `next` is the start of the next loop, or None if it is not known.
    """
    row = db.execute("SELECT * FROM daemon").fetchone()
    if row is None:
        return {"status": "Not started", "next": None, "failed": [], "docs_at": None}
    out = dict(row) | {"failed": json.loads(row["failed"]), "next": None}
    if row["due"] is None:
        return out | {"status": "Stopped"}
    if now > store.parse(row["due"]) + DAEMON_GRACE:
        return out | {"status": "Overdue"}
    if row["step"] == "sleep":
        return out | {"status": "Sleeping", "next": row["due"]}
    return out | {"status": "Working"}


def daemon_jobs(db, cfg: Config, status: dict, system: dict, boards: list[dict], now) -> list[dict]:
    """The jobs of the daemon: the step, the last time and the next time of each.

    `status` is of `daemon_status`, and `system` of `system`. A job that is due waits for the next
    loop. The runs wait for the reset of a usage limit that holds them, and the dispatches wait for
    the first runs. Only a daemon that is "Sleeping" or "Working" has next times.
    """
    loop = status["next"]
    read = [f["at"] for f in freshness(db, cfg, now)]
    run = db.execute("SELECT max(finished_at) AS at FROM run").fetchone()
    dispatch = db.execute("SELECT max(at) AS at FROM dispatch WHERE kind = 'scheduled'").fetchone()
    coming = [b["next_dispatch"] for b in boards if b["next_dispatch"]]
    later = [store.ts(d["at"]) for d in coming if not d["due"]]
    docs = status["docs_at"]
    docs_next = docs and store.ts(store.parse(docs) + timedelta(hours=cfg.docs_hours))
    usage = subscription(db, now)
    held = bool(usage and usage["held"])
    runs_next = usage["until"] if held else loop
    if any(d["due"] for d in coming):
        dispatch_next = runs_next if system["waiting"]["first"] else loop
    else:
        dispatch_next = min(later, default=None)
    jobs = [
        {"step": "PRs", "last": None if None in read else min(read), "next": loop},
        {
            "step": "runs",
            "last": run["at"],
            "next": runs_next if system["due"] else None,
            "due": system["due"],
            "held": held,
        },
        {
            "step": "dispatches",
            "last": dispatch["at"],
            "next": dispatch_next,
        },
        {"step": "docs", "last": docs, "next": max(docs_next, loop or docs_next) if docs else loop},
    ]
    if status["status"] not in ("Sleeping", "Working"):
        for job in jobs:
            job["next"] = None
    return jobs


def storage(cfg: Config) -> dict[str, int]:
    """The bytes of the database, the Git mirrors and the docs in `var`, and of its free disk."""

    def size(path: Path) -> int:
        total = 0
        for folder, _, names in os.walk(path):
            for name in names:
                # The daemon can delete a file during the walk.
                with contextlib.suppress(FileNotFoundError):
                    total += os.lstat(os.path.join(folder, name)).st_size
        return total

    return {
        # Also the WAL files of SQLite.
        "database": sum(p.stat().st_size for p in cfg.var.glob("triage.sqlite*")),
        "git": size(cfg.var / "git"),
        "docs": size(cfg.var / "docs"),
        "free": shutil.disk_usage(cfg.var).free,
    }


def subscription(db, now: datetime) -> dict | None:
    """The `usage` row of the Claude subscription (see `triage_overseer.usage.parse`), or None.

    `read_at` is the time of the read. `stale` is `store.usage_stale`. `held` is
    `store.usage_holds`, and `until` is the last reset time of `held`, or None if one is unknown.
    A window with no label gets the label "Unnamed window".
    """
    row = db.execute("SELECT read_at, data FROM usage").fetchone()
    if row is None:
        return None
    held = store.usage_holds(db, now)
    resets = [w["resets_at"] for w in held or []]
    data = json.loads(row["data"])

    def named(windows):
        return windows and [w | {"label": w["label"] or "Unnamed window"} for w in windows]

    return data | {
        "windows": named(data["windows"]),
        "held": named(held),
        "read_at": row["read_at"],
        "stale": store.usage_stale(row["read_at"], now),
        "until": None if None in resets else max(resets, default=None),
    }


def runs(db) -> list[dict]:
    """The newest `LIMIT` runs with the title of the PR, the seconds, and the tokens of `TOKENS`
    summed over the attempts, as `tokens_in` (all input) and `tokens_out`.
    """
    sums = ", ".join(f"sum(json_extract(a.usage, '$.{key}')) AS {key}" for key in TOKENS)
    rows = db.execute(
        "SELECT run.id, run.repo, run.number, run.status, run.trigger, run.model, run.effort,"
        f" run.started_at, run.finished_at, run.cost_usd, run.error, pr.title, {sums}"
        " FROM run LEFT JOIN pr USING (repo, number) LEFT JOIN attempt a ON a.run_id = run.id"
        " GROUP BY run.id ORDER BY run.id DESC LIMIT ?",
        (LIMIT,),
    )
    out = []
    for r in rows:
        tokens = {name: r[key] or 0 for key, name in TOKENS.items()}
        read_in = all_input(tokens)
        out.append(
            dict(r) | {"seconds": seconds(r), "tokens_in": read_in, "tokens_out": tokens["output"]}
        )
    return out


def audit_columns(rows: list[dict]) -> list[str]:
    """The columns of `old`, `new` and `reason` that are not empty in at least one audit row."""
    return [key for key in ("old", "new", "reason") if any(r[key] for r in rows)]


def audit(db) -> list[dict]:
    """The newest audit rows. An assignment row also has the `repo`, `number` and `reviewer` of
    its assignment, or None for each.
    """
    rows = db.execute(
        "SELECT audit.*, a.repo, a.number, a.reviewer FROM audit LEFT JOIN assignment a"
        " ON audit.kind = 'assignment' AND audit.subject = CAST(a.id AS TEXT)"
        " ORDER BY audit.id DESC LIMIT ?",
        (LIMIT,),
    )
    return [dict(r) for r in rows]


def dispatches(db) -> list[dict]:
    rows = db.execute(
        "SELECT id, reviewer, actor, at, kind, local_date, wanted, picks FROM dispatch"
        " ORDER BY id DESC LIMIT ?",
        (LIMIT,),
    )
    return [dict(r) | {"picks": json.loads(r["picks"])} for r in rows]


def dispatch_page(db, dispatch_id: int) -> dict | None:
    """A dispatch with its pool and picks, and whether `replay` gives the stored picks."""
    row = db.execute("SELECT * FROM dispatch WHERE id = ?", (dispatch_id,)).fetchone()
    if row is None:
        return None
    out = dict(row)
    for key in ("settings", "write_free", "pool", "excluded", "picks"):
        out[key] = json.loads(row[key])
    out["replays"] = assigner.replay(row) == out["picks"]
    # The pool of an older dispatch has no category.
    for e in out["pool"]:
        e["category"] = CATEGORIES.get(e.get("category"), "")
    out["pool"].sort(key=lambda e: (e["category"] != "maintainer", e["category"], -e["key"]))
    return out


def security(db, cfg: Config) -> list[dict]:
    """Open PRs whose classification has a security verdict, with the reason and the reach. The
    ones that web content can reach go first."""
    out = []
    for pr in store.open_prs(db, cfg):
        run = store.classification(db, pr["repo"], pr["number"])
        if run is None:
            continue
        found = json.loads(run["output"])["security"]
        if found["verdict"]:
            item = {"run_id": run["id"], "reason": found["reason"], "reach": found.get("reach")}
            out.append(_item(pr) | item)
    return sorted(out, key=lambda i: i["reach"] != "web")


def disagreements(db, cfg: Config, now: datetime) -> list[dict]:
    """Open PRs where a human field tag label and the classification do not agree."""
    settings = assigner.settings(db)
    out = []
    for pr in store.open_prs(db, cfg):
        run = store.classification(db, pr["repo"], pr["number"])
        entry = weigh(db, cfg, pr, run, settings, now)
        if entry is None or not entry["inputs"]["disagrees"]:
            continue
        output = json.loads(run["output"])
        webgpu = output.get("webgpu")
        model = {
            "model_type": output["type"]["value"],
            "model_impact": ("webgpu" if webgpu["verdict"] else "native") if webgpu else "",
        }
        out.append(_item(pr) | {"run_id": run["id"], "inputs": entry["inputs"]} | model)
    return out


def _item(pr) -> dict:
    return {"repo": pr["repo"], "number": pr["number"], "title": pr["title"]}
