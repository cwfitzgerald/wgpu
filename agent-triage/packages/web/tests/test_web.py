"""Tests of the web UI with a real SQLite file, hand-made rows and a fake GitHub."""

import base64
import json
import re
from datetime import UTC, datetime
from urllib.parse import parse_qs, urlparse

import httpx
import pytest
from starlette.testclient import TestClient

import triage_assigner as assigner
from triage_core import store
from triage_core.config import Config, PathLabel, Repo, Reviewer, Tag, Web
from triage_web import app as web
from triage_web import auth, views

REPO = "o/r"
ENV = {"TRIAGE_SESSION_SECRET": "s" * 40, "TRIAGE_OAUTH_CLIENT_SECRET": "client-secret"}
TOKEN = "gho_user_token_value"
# Each model text and private field of the seed holds this marker.
MARK = "ZQXMARK"
DEFAULTS = {
    "queue_limit": 3,
    "dispatch_hour": 3,
    "expire_days": 0,
    "share_webgpu_bug": 2,
    "share_native_bug": 2,
    "share_webgpu_enhancement": 1,
    "share_native_enhancement": 1,
    "size_half": 400,
    "size_floor": 0,
    "author_floor": 0.5,
    "author_half": 3,
    "concurrency_half": 2,
    "wait_days": 14,
    "wait_cap": 3,
    "max_session_percent": 80,
    "max_weekly_percent": 90,
    "max_concurrent_runs": 5,
}


@pytest.fixture(autouse=True)
def now(monkeypatch) -> datetime:
    """Fix the time that the app and the assigner read through `store.now`."""
    fixed = datetime(2026, 12, 17, 12, tzinfo=UTC)
    monkeypatch.setattr(store, "now", lambda: fixed)
    return fixed


class FakeGitHub:
    """The two OAuth calls. `login` is the login that `GET /user` gives, with its ID of `ids`."""

    def __init__(self):
        self.login = "alice"
        self.ids = {"alice": 1, "bob": 2, "dan": 3}
        self.calls = []
        self.fail = False

    def __call__(self, method, url, *, headers, data=None):
        self.calls.append((method, url, headers, data))
        if self.fail:
            raise httpx.ConnectError("down")
        if url == auth.TOKEN_URL:
            return {"access_token": TOKEN, "token_type": "bearer", "scope": ""}
        assert url == auth.USER_URL
        assert headers["Authorization"] == f"Bearer {TOKEN}"
        return {"login": self.login, "id": self.ids.get(self.login.lower(), 99)}


@pytest.fixture
def cfg(tmp_path) -> Config:
    """Write reviewers `alice` and `Bob`, and `dan` with no write access."""
    tags = [
        Tag("crash", "A crash."),
        Tag("docs", "Docs."),
        Tag("type: bug", "A fix.", field="type.bug"),
        Tag("type: enhancement", "Not a fix.", field="type.enhancement"),
        Tag("impact: webgpu impls", "WebGPU.", field="webgpu.true", virtual=True),
        Tag("impact: native", "Native.", field="webgpu.false", virtual=True),
    ]
    return Config(
        root=tmp_path,
        repos=[Repo(REPO, tags=tags, path_labels=[PathLabel("area: core", ["core/**"])])],
        readable=[REPO],
        defaults=dict(DEFAULTS),
        web=Web("https://triage.test", "client-id"),
        reviewers=[
            Reviewer("alice", 1, timezone="UTC"),
            Reviewer("Bob", 2, timezone="Asia/Tokyo"),
            Reviewer("dan", 3, write=False),
        ],
    )


@pytest.fixture
def db(cfg):
    db = store.connect(store.path(cfg))
    store.init(db)
    assigner.init(db, cfg)
    yield db
    db.close()


@pytest.fixture
def github():
    return FakeGitHub()


@pytest.fixture
def client(cfg, db, github):
    """A client of the app, with high rate limits so that the tests do not reach them."""
    cfg.web.public_per_ip_per_minute = cfg.web.login_per_ip_per_minute = 10_000
    app = web.create_app(cfg, store.path(cfg), env=ENV, http=github)
    with TestClient(app, base_url="https://testserver") as c:
        yield c


def user(login) -> str:
    """The HTML of the `user` macro."""
    src = f"https://avatars.githubusercontent.com/{login}?s=64"
    return f'<span class="login"><img src="{src}" alt="">{login}</span>'


def add_pr(db, number, **over):
    row = {
        "repo": REPO,
        "number": number,
        "node_id": f"PR_{number}",
        "title": f"PR {number}",
        "url": f"https://github.com/{REPO}/pull/{number}",
        "author": "carol",
        "author_class": "contributor",
        "author_merged": 3,
        "size": 400,
        "state": "open",
        "draft": 0,
        "ready_at": "2026-12-10T12:00:00Z",
        "head_sha": "h",
        "base_ref": "trunk",
        "labels": [],
        "assignees": [],
        "reviews": [],
        "requests": [],
        "files": [],
        "updated_at": "2026-12-10T12:00:00Z",
        "seen_at": "2026-12-17T12:00:00Z",
    } | over
    for k in ("labels", "assignees", "reviews", "requests", "files"):
        row[k] = json.dumps(row[k])
    db.execute(
        f"INSERT INTO pr ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})",
        tuple(row.values()),
    )


def finding(**over) -> dict:
    return {
        "path": "src/a.rs",
        "line": 1,
        "title": "Finding title",
        "text": "Finding text.",
        "blocking": True,
        "confidence": "high",
    } | over


def output(text: str = "", said: str | None = None, **over) -> dict:
    """A run output whose each free-text field holds a field name after `text`, or after `said`,
    if given, for a field that is public in a `described` run."""
    said = text if said is None else said
    return {
        "findings": [finding()],
        "injection": {"verdict": False, "quote": f"{text}quote"},
        "security": {"verdict": True, "confidence": "low", "reason": f"{text}security"},
        "related": [
            {
                "repo": REPO,
                "number": 9,
                "relation": "blocked_by",
                "confidence": "medium",
                "reason": f"{said}rel",
            }
        ],
        "authorship": {"value": "ai_written", "confidence": "low", "reason": f"{said}authorship"},
        "type": {"value": "bug", "confidence": "high", "reason": f"{said}type"},
        "webgpu": {"verdict": True, "confidence": "high", "reason": f"{said}webgpu"},
        "trivial": {"verdict": False, "confidence": "high", "reason": f"{said}trivial"},
        "serious_fix": {"verdict": False, "confidence": "high", "reason": f"{text}serious"},
        "tags": [
            {"label": "crash", "confidence": "medium", "reason": f"{said}tag"},
            {"label": f"{text}badtag", "confidence": "high", "reason": "r"},
        ],
        "drop": [{"label": "area: ci", "reason": f"{said}drop"}],
        "summary": f"{said}summary",
    } | over


def add_run(
    db,
    number,
    *,
    status="ok",
    out=None,
    text="",
    head="h",
    repo=REPO,
    labels=None,
    reviewed=True,
    described=False,
) -> int:
    """Insert a run whose each text column holds `text`, and two attempts.

    The schema of a run that is not `reviewed` has no `blocking`, and that of a run that is not
    `described` has no `authorship`.
    """
    fields = {"blocking": reviewed, "authorship": described}
    run_id = db.execute(
        "INSERT INTO run (repo, number, head_sha, base_sha, trigger, status, started_at,"
        " finished_at, model, effort, prompt_sha, system_prompt, input, schema, trees, docs,"
        " output, cuts, labels, cost_usd, error)"
        " VALUES (?, ?, ?, 'b', 'first', ?, '2026-12-16T00:00:00Z', '2026-12-16T00:05:00Z',"
        " 'model', 'medium', 'abc', ?, ?, ?, ?, ?, ?, ?, ?, 0.5, ?)",
        (
            repo,
            number,
            head,
            status,
            f"{text}system prompt",
            json.dumps({"body": f"{text}input"}),
            json.dumps({"title": f"{text}schema"} | {k: 1 for k, v in fields.items() if v}),
            json.dumps({"base": f"{text}tree"}),
            json.dumps({"doc": f"{text}docver"}),
            json.dumps(out if out is not None else output(text)) if status == "ok" else None,
            json.dumps([f"{text}cut"]),
            json.dumps(labels or {"by_model": [f"{text}label"], "new": []}),
            f"{text}error" if status == "failed" else None,
        ),
    ).lastrowid
    for n in (1, 2):
        db.execute(
            "INSERT INTO attempt (run_id, n, raw_output, errors, transcript, tool_calls, usage,"
            " cost_usd, duration_ms) VALUES (?, ?, ?, ?, ?, ?, ?, 0.25, 1000)",
            (
                run_id,
                n,
                json.dumps({"summary": f"{text}raw"}),
                json.dumps([f"{text}schema error"]),
                json.dumps(
                    [
                        {"kind": "text", "text": f"{text}note"},
                        {
                            "kind": "tool_use",
                            "id": "1",
                            "tool": "read_file",
                            "input": f"{text}toolinput",
                        },
                        {"kind": "tool_result", "id": "1", "text": f"{text}result", "error": True},
                    ]
                ),
                json.dumps(
                    [
                        {
                            "tool": "read_file",
                            "args": {"path": f"{text}arg"},
                            "chars": 10,
                            "items": [],
                            "error": f"{text}toolerror",
                        },
                        {"tool": "list_dir", "args": {}, "chars": 3, "items": []},
                    ]
                ),
                json.dumps({"input_tokens": 5}),
            ),
        )
    return run_id


def log_in(client, github, login="alice"):
    """Run the OAuth flow with the fake GitHub, and return the authorize URL query."""
    github.login = login
    r = client.get("/login", follow_redirects=False)
    assert r.status_code == 303
    query = parse_qs(urlparse(r.headers["location"]).query)
    r = client.get(
        "/auth/callback", params={"code": "c", "state": query["state"][0]}, follow_redirects=False
    )
    assert r.status_code == 303, r.text
    return query


def csrf(client) -> str:
    """The CSRF token of the session, from the `<meta>` of a page."""
    return re.search(r'<meta name="csrf" content="([^"]+)">', client.get("/").text).group(1)


def post(client, path: str, body: dict | None = None, token: str | None = None):
    """A POST as `static/app.js` sends it: a JSON body and the CSRF token in a header."""
    token = csrf(client) if token is None else token
    return client.post(path, json=body or {}, headers={"X-CSRF-Token": token})


def session(client) -> dict:
    """The data of the session cookie, which is signed but not encrypted."""
    value = client.cookies["session"]
    data = value.split(".")[0]
    return json.loads(base64.b64decode(data + "=" * (-len(data) % 4)))


def test_the_routes_for_all():
    assert {(m, p) for m, p, _, who in web.ROUTES if who == web.ALL} == {
        ("GET", "/"),
        ("GET", "/pr/{owner}/{name}/{number:int}"),
        ("GET", "/login"),
        ("GET", "/auth/callback"),
        ("POST", "/logout"),
        ("POST", "/public-view/stop"),
    }


def paths():
    """A path for each route, with the ids of the seed."""
    out = []
    for method, path, _, who in web.ROUTES:
        path = (
            path.replace("{owner}/{name}/{number:int}", f"{REPO}/1")
            .replace("{id:int}", "1")
            .replace("{login}", "bob")
        )
        out.append((method, path, who))
    return out


def seed_private(db):
    """Rows with a marker in each text.

    PR 1 has a failed and an ok run that drops a path label, PR 2 an injection, PR 3 three failed
    runs. Also a dispatch, an assignment and an audit row.
    """
    add_pr(db, 1)
    add_run(db, 1, status="failed", text=MARK)
    labels = {"by_path": ["area: ci"], "by_model": ["crash"], "dropped": ["area: ci"], "new": []}
    add_run(db, 1, out=output(MARK, "The "), text=MARK, labels=labels, described=True)
    add_pr(db, 2)
    out = output(MARK, injection={"verdict": True, "quote": f"{MARK}injection"})
    add_run(db, 2, out=out, text=MARK, described=True)
    add_pr(db, 3)
    for _ in range(3):
        add_run(db, 3, status="failed", text=MARK)
    db.execute(
        "INSERT INTO dispatch (reviewer, actor, at, kind, seed, wanted, settings, write_free, pool,"
        " excluded, picks, skips) VALUES ('alice', 'alice', '2026-12-17T00:00:00Z', 'fill', 1, 1,"
        " '{}', '{}', '[]', ?, '[]', ?)",
        (
            json.dumps([{"repo": REPO, "number": 2, "reason": f"{MARK}excluded"}]),
            json.dumps([{"repo": REPO, "number": 1, "reason": f"{MARK}skip"}]),
        ),
    )
    db.execute(
        "INSERT INTO assignment (repo, number, reviewer, source, dispatch_id, state, created_at,"
        " active_since) VALUES (?, 1, 'Bob', 'dispatch', 1, 'active',"
        " '2026-12-16T00:00:00Z', '2026-12-16T00:00:00Z')",
        (REPO,),
    )
    db.execute(
        "INSERT INTO audit (at, actor, kind, subject, reason)"
        " VALUES ('x', 'alice', 'assignment', '1', ?)",
        (f"{MARK}audit",),
    )
    add_usage(db, plan=f"{MARK}plan")


def add_usage(db, read_at="2026-12-17T11:50:00Z", **over):
    """Insert the `usage` row: a session and a weekly window, and a cost."""
    window = {"resets_at": "2026-12-20T08:50:00Z", "pace_stage": None, "pace_summary": None}
    data = {
        "plan": "Claude Enterprise",
        "updated_at": read_at,
        "windows": [
            window
            | {"key": "primary", "label": "Session", "used_percent": 7, "window_minutes": 300},
            window
            | {
                "key": "secondary",
                "label": "Weekly",
                "used_percent": 74.5,
                "window_minutes": 10080,
            },
        ],
        "cost": {"used": 12.5, "limit": 500, "currency": "USD", "period": "Monthly cap"},
    } | over
    db.execute(
        "INSERT OR REPLACE INTO usage (id, read_at, data) VALUES (1, ?, ?)",
        (read_at, json.dumps(data)),
    )


def test_public_pages_hold_only_the_public_view(client, github, db, cfg):
    cfg.repos[0].path_labels.append(PathLabel("area: ci", ["ci/**"]))
    seed_private(db)
    public = ["/", f"/pr/{REPO}/1", f"/pr/{REPO}/2", f"/pr/{REPO}/3", "/static/style.css"]
    every = public + ["/login", "/auth/callback?code=x&state=y", "/nope"]
    every += [p for m, p, _ in paths() if m == "GET"]

    def check():
        token = csrf(client) if client.cookies.get("session") else ""
        for m, path, _ in paths():
            if m == "POST" and path != "/logout":
                body = post(client, path, token=token).text
                assert MARK not in body, path
        for path in every:
            body = client.get(path, follow_redirects=False).text
            assert MARK not in body, path
            assert "assignment of" not in body, path
            # The PR page names the reviewer, and no other public page does.
            assert ("Bob" in body) == (path == f"/pr/{REPO}/1"), path

    check()
    log_in(client, github, "mallory")
    check()
    # The public view shows the fixed values and the free tags of the config only.
    body = client.get(f"/pr/{REPO}/1").text
    assert "crash" in body and "webgpu bug · AI-written</p>" in body
    for field in ("summary", "rel", "authorship", "type", "webgpu", "trivial", "tag", "drop"):
        assert f"The {field}" in body, field
    assert f'<li><b>{user("Bob")}</b> <span class="badge warn">Review requested</span></li>' in body
    assert "Finding title" in body and "Finding text." in body
    assert "<h2>Priority" not in client.get(f"/pr/{REPO}/2").text
    # The same pages hold the private text for a maintainer.
    log_in(client, github, "alice")
    page = client.get(f"/pr/{REPO}/1").text
    assert f"{MARK}security" in page and "The drop" in page


def test_public_pr_is_an_allowlist(db, cfg):
    add_pr(db, 1)
    # Path labels come from the config; a path label that is not in it, and model text, stay out.
    labels = {
        "by_path": ["area: core", "crash", f"{MARK}path"],
        "by_model": ["crash", f"{MARK}label", "type: bug"],
        "new": [],
    }
    add_run(db, 1, text=MARK, labels=labels)
    pr = db.execute("SELECT * FROM pr").fetchone()
    run = store.classification(db, REPO, 1)
    entry = views.weigh(db, cfg, pr, run, assigner.settings(db), store.now())
    who = {"login": "Bob", "status": "Approved", "new_commits": False}
    view = views.public_pr(
        pr, run, entry, cfg, {"reviewers": [who | {"weight": MARK}], "phase": "Approved", "x": MARK}
    )
    assert MARK not in json.dumps(view)
    assert view["reviewers"] == [who] and view["phase"] == "Approved"
    assert view["labels"] == ["area: core", "crash"]
    cfg.repos[0].path_labels.append(PathLabel("crash", ["x/**"]))
    view = views.public_pr(pr, run, entry, cfg)
    assert view["labels"] == ["area: core", "crash"]
    # A path label that the model dropped is not public.
    db.execute("UPDATE run SET labels = ?", (json.dumps(labels | {"dropped": ["area: core"]}),))
    run = store.classification(db, REPO, 1)
    assert views.public_pr(pr, run, entry, cfg)["labels"] == ["crash"]
    assert set(view) == {
        "repo",
        "number",
        "title",
        "author",
        "author_class",
        "author_merged",
        "state",
        "draft",
        "size",
        "size_test",
        "size_generated",
        "ready_at",
        "updated_at",
        "reviewers",
        "phase",
        "classified",
        "type",
        "impact",
        "category",
        "labels",
        "label_table",
        "weight",
        "factors",
        "inputs",
        "review",
        "text",
    }
    assert set(view["review"]) == {"verdict", "confidence", "head", "outdated", "findings"}
    # The other texts are public only if the prompt of the run told the model so.
    assert view["text"] is None
    assert [x["label"] for x in view["label_table"]["labels"]] == [
        "area: core",
        "crash",
        "type: bug",
    ]
    assert not any(x["reason"] for x in view["label_table"]["labels"])
    out = output(MARK, "The ", drop=[{"label": "area: core", "reason": "The drop"}])
    told = views.public_pr(pr, dict(run) | {"described": 1, "output": json.dumps(out)}, entry, cfg)
    reasons = {x["label"]: x["reason"] for x in told["label_table"]["labels"]}
    assert reasons == {"area: core": "The drop", "crash": "The tag", "type: bug": None}
    text = told["text"]
    assert MARK not in json.dumps(text)
    assert set(text) == {"summary", "authorship", "verdicts", "related"}
    assert [v["name"] for v in text["verdicts"]] == ["authorship", "type", "impact", "trivial"]
    extra = finding(note=MARK)
    assert views.public_review(pr, run, [extra])["findings"] == [finding()]
    # An injection verdict and a draft leave no review.
    out = output(injection={"verdict": True, "quote": "q"})
    injected = dict(run) | {"output": json.dumps(out)}
    for hidden in (
        views.public_pr(pr, injected, entry, cfg),
        views.public_pr(dict(pr) | {"draft": 1}, run, entry, cfg),
    ):
        assert not {"review", "text", "labels", "label_table"} & set(hidden)


def bars(level):
    """The start of the mark of a confidence."""
    name = f"{level.capitalize()} confidence"
    return f'<span class="confidence {level}" role="img" aria-label="{name}">'


def test_public_review(client, db):
    def shown(number, findings, **over):
        add_pr(db, number)
        add_run(db, number, out=output(findings=findings), **over)
        body = client.get(f"/pr/{REPO}/{number}").text
        found = re.search(r"<summary>Automated review (.*?)</details>", body, re.S)
        return found and found[1]

    minor = finding(title="Small <b>", blocking=False)
    review = shown(1, [finding(), minor])
    assert f'<span class="badge bad">Changes needed</span> {bars("high")}' in review
    assert "</svg></span> <code>h</code>" in review
    assert ">2 findings<" in review and review.count(">Blocking<") == 1
    assert "Small &lt;b&gt;" in review
    assert "<code>src/a.rs:1</code> Finding text." in review
    review = shown(2, [minor])
    assert '<span class="badge warn">Minor problems</span>' in review and "Blocking" not in review
    review = shown(3, [], head="old")
    assert '<span class="badge">No findings</span> <span class="badge">Outdated</span>' in review
    assert "<ul" not in review
    assert ">Blocking<" in shown(4, [finding(title="")])
    # An older run has no review, also with no finding.
    assert shown(5, [{"path": None, "line": None, "text": "Old."}], reviewed=False) is None
    assert shown(6, [], reviewed=False) is None
    add_pr(db, 7, draft=1)
    add_run(db, 7)
    assert "Automated review" not in client.get(f"/pr/{REPO}/7").text


def test_each_confidence_shows(client, github, db):
    sure, likely = finding(), finding(title="Other", confidence="medium")
    old = {k: v for k, v in finding().items() if k != "confidence"}
    minor = sure | {"blocking": False}
    for n, findings in enumerate([[sure, likely], [likely, minor], [old], []], 1):
        add_pr(db, n)
        labels = {"by_model": ["crash"], "new": []}
        add_run(db, n, out=output(findings=findings), labels=labels, described=n != 3)
    one, two, three, four = (client.get(f"/pr/{REPO}/{n}").text for n in (1, 2, 3, 4))
    assert f"Changes needed</span> {bars('high')}" in one
    assert f"Changes needed</span> {bars('medium')}" in two
    assert f"Blocking</span> {bars('medium')}" in one
    assert f'<span class="value">AI-written</span>\n<span> {bars("low")}' in one
    # The verdict, 2 findings, the related item, 4 verdicts and the tag.
    assert one.count('class="confidence ') == 9
    # An older run has no confidence, and "No findings" has none.
    assert "Changes needed</span> <code>" in three and 'class="confidence ' not in three
    assert "No findings</span> <code>" in four
    log_in(client, github)
    assert f"Security</span> {bars('low')}" in client.get(f"/pr/{REPO}/1").text


def test_related_items_show_the_state_of_a_closed_pr(client, db):
    add_pr(db, 1)
    add_run(db, 1, described=True)
    item = f'<span class="muted">blocked by</span> <a class="pr-ref" href="{{}}">{REPO}#9</a>'
    body = client.get(f"/pr/{REPO}/1").text
    assert item.format(f"https://github.com/{REPO}/issues/9") + ' <span class="confidence ' in body
    add_pr(db, 9, state="merged")
    body = client.get(f"/pr/{REPO}/1").text
    assert item.format(f"/pr/{REPO}/9") + ' <span class="badge">merged</span>' in body


def test_label_origins_on_the_maintainer_page(client, github, db):
    human = [
        {"name": "type: bug", "by": "x", "human": True},
        {"name": "ci", "by": "b", "human": False},
        {"name": "Area: CI", "by": "x", "human": True},
    ]
    add_pr(db, 1, labels=human)
    labels = {
        "by_path": ["area: ci", "area: core"],
        "by_model": ["crash", "type: bug"],
        "dropped": ["area: ci"],
        "skipped": ["type: bug"],
        "virtual": [],
        "new": ["area: core", "crash"],
    }
    add_run(db, 1, text=MARK, labels=labels)
    public = client.get(f"/pr/{REPO}/1").text
    assert '<span class="chip">area: core</span><span class="chip">crash</span>' in public
    # The prompt of this run said that the reasons are private.
    assert f"{MARK}tag" not in public and f"{MARK}drop" not in public
    index = client.get("/").text
    assert "area: core" in index and "area: ci" not in index
    log_in(client, github)
    page = client.get(f"/pr/{REPO}/1").text
    table = re.search(r'<table class="cards labels".*?</table>', page, re.S)[0]
    rows = re.findall(r'<td role="cell" class="head">(.*?)</tr>', table, re.S)
    cells = ["|".join(filter(None, (t.strip() for t in re.split("<[^>]+>", r)))) for r in rows]
    # The run labels, then each other label on GitHub. Each status is fixed words. A dropped
    # label stays on GitHub.
    assert cells == [
        f"area: ci|path|dropped by model, on GitHub (human)|{MARK}drop",
        "area: core|path|new",
        f"crash|model|new|{MARK}tag",
        "type: bug|model|skipped, on GitHub (human)",
        "ci|not human|on GitHub",
    ]
    assert '<span class="chip dropped">area: ci</span>' in table
    assert table.count("chip dropped") == 1


def test_label_table_without_a_run():
    got = views.run_labels(None, [{"name": "bug", "by": "x", "human": True}])
    row = {
        "label": "bug",
        "origin": "human",
        "reason": None,
        "human": True,
        "status": ["on GitHub"],
    }
    assert got == {
        "run_id": None,
        "labels": [row | dict.fromkeys(views.MARKS, False)],
        "withheld": False,
    }


def test_label_chips_have_the_color_of_github(client, github, db):
    add_pr(db, 1)
    labels = {"by_path": ["area: core"], "by_model": ["crash"], "new": []}
    run_id = add_run(db, 1, labels=labels)
    # Names compare with case and runs of spaces ignored.
    db.execute(
        "INSERT INTO label VALUES (?, 'Area:  Core', 'd4c5f9'), ('o/s', 'crash', '000000')", (REPO,)
    )
    core = '<span class="chip" data-color="d4c5f9">area: core</span>'
    # A label of another repository gives no color.
    crash = '<span class="chip">crash</span>'
    for url in ("/", f"/pr/{REPO}/1"):
        page = client.get(url).text
        assert core in page and crash in page, url
    log_in(client, github)
    for url in (f"/pr/{REPO}/1", f"/run/{run_id}"):
        assert '<span class="chip" data-color="d4c5f9">' in client.get(url).text, url


def test_native_repository_pages(client, github, cfg, db):
    tags = [t for t in cfg.repos[0].tags if not (t.field or "").startswith("webgpu.")]
    cfg.repos.append(Repo("o/n", tags=tags, impact="native"))
    human = [{"name": "type: enhancement", "by": "x", "human": True}]
    add_pr(db, 1, repo="o/n", labels=human)
    out = output()
    del out["webgpu"]
    add_run(db, 1, out=out, repo="o/n")
    pr = views.find_pr(db, "o/n", 1)
    run = store.classification(db, "o/n", 1)
    entry = views.weigh(db, cfg, pr, run, assigner.settings(db), store.now())
    view = views.public_pr(pr, run, entry, cfg)
    assert (view["impact"], view["category"]) == ("native", "native enhancement")
    assert "native enhancement</p>" in client.get("/pr/o/n/1").text
    assert "o/n#1" in client.get("/").text
    log_in(client, github)
    page = client.get("/disagreements").text
    assert 'native <span class="muted">(config)</span>' in page
    assert 'data-label="Model impact"></td>' in page and "None" not in page


def test_a_repository_not_in_the_config_is_not_listed(client, github, cfg, db):
    human = [{"name": "type: enhancement", "by": "x", "human": True}]
    add_pr(db, 1, repo="o/gone", labels=human)
    add_run(db, 1, repo="o/gone")
    add_pr(db, 2, repo="o/gone")
    add_run(db, 2, repo="o/gone", out=output(injection={"verdict": True, "quote": "q"}))
    assert assigner.pool(db, cfg, store.now()) == []
    log_in(client, github)
    for path in ["/", "/security", "/disagreements", "/needs-look"]:
        assert "o/gone" not in client.get(path).text, path
    assert client.get("/pr/o/gone/1").status_code == 404


def test_environment_sets_the_base_url_and_the_client_id(cfg, db, github):
    env = ENV | {"TRIAGE_BASE_URL": "http://127.0.0.1:8000", "TRIAGE_OAUTH_CLIENT_ID": "local"}
    app = web.create_app(cfg, store.path(cfg), env=env, http=github)
    with TestClient(app, base_url="https://testserver") as client:
        query = log_in(client, github)
        # The cookie is `Secure` only for an https base URL.
        cookie = client.get("/login", follow_redirects=False).headers["set-cookie"].lower()
        assert "httponly" in cookie and "secure" not in cookie
    callback = "http://127.0.0.1:8000/auth/callback"
    assert query["client_id"] == ["local"] and query["redirect_uri"] == [callback]
    data = github.calls[0][3]
    assert (data["client_id"], data["redirect_uri"]) == ("local", callback)


def test_model_text_is_escaped(client, github, db):
    evil = '<script>alert(1)</script><a href="javascript:alert(2)">x</a>\u202e'
    add_pr(db, 1, title="<img src=x onerror=alert(3)>", url="javascript:alert(4)")
    findings = [finding(path=evil, title=evil, text=evil)]
    out = output(evil, tags=[{"label": "crash", "reason": evil}], findings=findings)
    run_id = add_run(db, 1, out=out, text=evil)
    for login in ("mallory", "alice"):
        log_in(client, github, login)
        for path in ["/", f"/pr/{REPO}/1", f"/run/{run_id}", "/security", "/needs-look"]:
            body = client.get(path).text
            assert "<script>" not in body and "<img src=x" not in body, path
            assert 'href="javascript' not in body, path
            assert "\u202e" not in body, path
    body = client.get(f"/run/{run_id}").text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in body
    assert "\\u{202e}" in body
    assert f'href="https://github.com/{REPO}/pull/1"' in client.get(f"/pr/{REPO}/1").text


def test_headers(client, github, db):
    add_pr(db, 1)
    add_run(db, 1)
    responses = [
        client.get("/"),
        client.get("/static/style.css"),
        client.get("/nope"),
        client.get("/queue"),
        client.post("/logout"),
        client.put("/"),
        client.get("/login", follow_redirects=False),
    ]
    log_in(client, github)
    responses.append(client.get("/queue"))
    for r in responses:
        assert r.headers["content-security-policy"] == (
            "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'"
            " https://avatars.githubusercontent.com; connect-src 'self'; form-action 'self';"
            " base-uri 'none'; frame-ancestors 'none'"
        ), r.url
        assert r.headers["x-content-type-options"] == "nosniff"
        assert r.headers["referrer-policy"] == "same-origin"
    assert responses[-1].headers["cache-control"] == "no-store"
    assert client.get("/static/style.css").headers["cache-control"] == "no-cache"
    scripts = re.findall(r"<script.*?</script>", responses[-1].text)
    assert scripts == ['<script src="/static/app.js" defer></script>']
    cookie = client.get("/login", follow_redirects=False).headers["set-cookie"].lower()
    assert "httponly" in cookie and "secure" in cookie and "samesite=lax" in cookie


def test_post_without_csrf_fails(client, github, db):
    add_pr(db, 1)
    add_run(db, 1)
    log_in(client, github)
    token = csrf(client)
    header = {"X-CSRF-Token": token}
    assert client.post("/queue/fill", json={}).status_code == 403
    assert post(client, "/queue/fill", token="wrong").status_code == 403
    # Only a JSON object of text values, of at most 16 KiB, passes.
    assert client.post("/queue/fill", data={"csrf": token}, headers=header).status_code == 403
    text = header | {"Content-Type": "text/plain"}
    assert client.post("/queue/fill", content=b"{}", headers=text).status_code == 403
    for body in ([], {"size_half": 5}, {"size_half": "5", "x": "1" * 16_384}):
        assert client.post("/settings", json=body, headers=header).status_code == 403, body
    assert client.post("/logout", json={}).status_code == 403
    # A deep body is refused, also with the token, and the server does not fail.
    deep = {"Content-Type": "application/json"}
    assert client.post("/logout", content=b"[" * 16_000, headers=deep).status_code == 403
    assert client.post("/settings", content=b"[" * 16_000, headers=deep | header).status_code == 403
    assert db.execute("SELECT count(*) FROM dispatch").fetchone()[0] == 0
    assert assigner.settings(db)["size_half"] == 400
    r = post(client, "/logout", token=token)
    assert r.status_code == 200 and r.json() == {"ok": True}
    assert "Log in with GitHub" in client.get("/").text


@pytest.mark.parametrize("method,path", [(m, p) for m, p, who in paths() if who == "maintainer"])
def test_maintainer_routes_refuse_others(client, github, db, method, path):
    seed_private(db)
    assert client.request(method, path).status_code == 404

    def send():
        return post(client, path) if method == "POST" else client.get(path)

    log_in(client, github, "mallory")
    assert send().status_code == 404
    log_in(client, github, "ALICE")
    assert send().status_code != 404


def test_removed_maintainer_loses_access(client, github, cfg, db):
    log_in(client, github)
    assert client.get("/queue").status_code == 200
    cfg.reviewers = [r for r in cfg.reviewers if r.login != "alice"]
    assert client.get("/queue").status_code == 404
    assert 'href="/queue"' not in client.get("/").text


def test_a_maintainer_is_an_account_id(client, github, db):
    github.ids = {"mallory": 7, "alice": 99, "alice-new": 1, "none": None}
    # Another user took the login of a maintainer.
    log_in(client, github, "alice")
    assert client.get("/queue").status_code == 404
    # The maintainer renamed the account, and acts as the login of the config.
    log_in(client, github, "alice-new")
    assert client.get("/queue").status_code == 200
    assert "<h1>" + user("alice") in client.get("/me").text
    r = client.get("/login", follow_redirects=False)
    state = parse_qs(urlparse(r.headers["location"]).query)["state"][0]
    github.login = "none"
    r = client.get("/auth/callback", params={"code": "c", "state": state})
    assert r.status_code == 400 and "account ID" in r.text


def test_a_session_with_no_id_ends():
    session = {"login": "alice", "since": int(auth.time.time())}
    assert auth.session_user(session, 12) == (None, None) and session == {}


def test_oauth_flow(client, github):
    query = log_in(client, github)
    assert query["client_id"] == ["client-id"]
    assert query["redirect_uri"] == ["https://triage.test/auth/callback"]
    assert query["code_challenge_method"] == ["S256"]
    assert "scope" not in query
    (_, url, _, data), (_, user_url, _, _) = github.calls
    assert url == auth.TOKEN_URL and user_url == auth.USER_URL
    assert data["client_secret"] == "client-secret"
    assert auth.challenge(data["code_verifier"]) == query["code_challenge"][0]
    assert data["redirect_uri"] == "https://triage.test/auth/callback"
    # The session holds these only, never the user token.
    assert set(session(client)) == {"login", "id", "since", "csrf"}
    assert TOKEN not in client.cookies["session"]
    assert TOKEN not in json.dumps(session(client))
    assert "alice" in client.get("/").text


def test_login_page_keeps_the_login(client, github):
    log_in(client, github)
    assert client.get("/login", follow_redirects=False).status_code == 303
    assert client.get("/queue").status_code == 200


def test_session_lifetime_is_absolute(client, github, cfg, monkeypatch):
    log_in(client, github)
    since = session(client)["since"]
    hours = cfg.web.session_hours
    clock = type("Clock", (), {})()
    monkeypatch.setattr(auth, "time", clock)
    # Each request signs the cookie again, but the login time stays.
    clock.time = lambda: since + hours * 3600 - 1
    assert client.get("/queue").status_code == 200
    clock.time = lambda: since + hours * 3600
    assert client.get("/queue").status_code == 404
    assert "Log in with GitHub" in client.get("/").text


def test_oauth_refusals(client, github):
    # No login started.
    assert client.get("/auth/callback", params={"code": "c", "state": "s"}).status_code == 400
    r = client.get("/login", follow_redirects=False)
    state = parse_qs(urlparse(r.headers["location"]).query)["state"][0]
    # A state that does not match ends the login; the state is not usable again.
    assert client.get("/auth/callback", params={"code": "c", "state": "x"}).status_code == 400
    assert client.get("/auth/callback", params={"code": "c", "state": state}).status_code == 400
    assert github.calls == []
    for login, fail in [("<b>x</b>", False), ("alice", True)]:
        github.login, github.fail = login, fail
        r = client.get("/login", follow_redirects=False)
        state = parse_qs(urlparse(r.headers["location"]).query)["state"][0]
        r = client.get("/auth/callback", params={"code": "c", "state": state})
        assert r.status_code == 400
        assert "<b>" not in r.text
    assert "Log in with GitHub" in client.get("/").text


def test_client_key():
    assert web.client_key("1.2.3.4") == "1.2.3.4"
    assert web.client_key("testclient") == "testclient"
    assert web.client_key("2001:db8::1") == web.client_key("2001:db8::ffff:1:2:3")
    assert web.client_key("2001:db8::1") == "2001:db8::/64"
    assert web.client_key("2001:db8:0:1::1") != web.client_key("2001:db8::1")
    assert web.client_key("::ffff:1.2.3.4") != web.client_key("::ffff:1.2.3.5")


def test_rate_limits(cfg, db, github):
    cfg.web.public_per_ip_per_minute = 3
    cfg.web.login_per_ip_per_minute = 2
    app = web.create_app(cfg, store.path(cfg), env=ENV, http=github)
    with TestClient(app, base_url="https://testserver") as client:
        assert [client.get("/").status_code for _ in range(4)] == [200, 200, 200, 429]
        log_in(client, github)
        assert client.get("/login").status_code == 429
        # A maintainer has no limit on pages.
        assert all(client.get("/").status_code == 200 for _ in range(5))


def test_settings_validation(client, github, db):
    log_in(client, github)
    token = csrf(client)
    bad = [
        ("size_half", "abc", "must be a number"),
        ("size_half", "-1", "must be a number"),
        ("size_half", "0", "Lines for halfway must be above 0"),
        ("dispatch_hour", "24", "Dispatch hour must be an integer 0 to 23"),
        ("expire_days", "1.5", "Days to take back must be an integer 0 to 3650"),
        ("max_session_percent", "0", "Session limit (%) must be an integer 1 to 100"),
        ("max_weekly_percent", "101", "Weekly limit (%) must be an integer 1 to 100"),
        ("bogus", "1", "unknown setting bogus"),
    ]
    before = assigner.settings(db)
    rows = db.execute("SELECT count(*) FROM audit").fetchone()[0]
    for key, value, message in bad:
        # A good value in the same save is not saved either.
        r = post(client, "/settings", {"wait_cap": "2", key: value}, token)
        assert r.status_code == 422 and message in r.json()["errors"][key], (key, value)
    assert assigner.settings(db) == before
    assert db.execute("SELECT count(*) FROM audit").fetchone()[0] == rows
    body = {"share_native_bug": "0", "size_half": "400", "wait_cap": "2.5"}
    r = post(client, "/settings", body, token)
    assert r.json() == {"ok": True, "changed": ["share_native_bug", "wait_cap"]}
    s = assigner.settings(db)
    assert (s["share_native_bug"], s["size_half"], s["wait_cap"]) == (0, 400, 2.5)
    audit = db.execute("SELECT subject FROM audit WHERE actor = 'alice' ORDER BY id").fetchall()
    assert [a["subject"] for a in audit] == ["share_native_bug", "wait_cap"]
    assert '<span class="fields">2</span>' in client.get("/audit").text
    page = client.get("/settings").text
    assert 'name="dispatch_hour" type="number" value="3" min="0" max="23" step="1"' in page
    assert 'name="wait_cap" type="number" value="2.5" min="0" step="any"' in page
    assert 'name="author_floor" type="number" value="0.5" min="0" max="1" step="any"' in page
    assert 'name="max_weekly_percent" type="number" value="90" min="1" max="100" step="1"' in page
    assert '<label for="s-share_native_enhancement">Native enhancement</label>' in page


def test_one_field_saves(client, github, db, cfg):
    log_in(client, github, "bob")
    token = csrf(client)
    script = client.get("/static/app.js")
    assert script.status_code == 200 and "javascript" in script.headers["content-type"]

    def save(path, body):
        r = post(client, path, body, token)
        assert r.headers["content-type"] == "application/json", r.text
        return r.status_code, r.json()

    def audit():
        return db.execute("SELECT subject, old, new FROM audit ORDER BY id").fetchall()

    rows = len(audit())
    assert save("/settings", {"size_half": "300"}) == (200, {"ok": True, "changed": ["size_half"]})
    assert [tuple(a) for a in audit()[rows:]] == [("size_half", "400.0", "300.0")]
    assert save("/settings", {"size_half": "300"}) == (200, {"ok": True, "changed": []})
    error = {"errors": {"size_half": "Lines for halfway must be above 0"}}
    assert save("/settings", {"size_half": "0"}) == (422, error)
    assert save("/settings", {"size_half": "x"})[0] == 422
    assert assigner.settings(db)["size_half"] == 300 and len(audit()) == rows + 1

    # `/me` saves one field and keeps the others, also `paused`.
    assigner.set_reviewer(
        db, cfg, "Bob", queue_limit=3, timezone="Asia/Tokyo", paused=True, actor="test"
    )
    rows = len(audit())
    assert save("/me", {"queue_limit": "5"}) == (200, {"ok": True})
    assert save("/me", {"queue_limit": "5"}) == (200, {"ok": True})
    error = {"errors": {"timezone": "Mars/Base is not an IANA time zone"}}
    assert save("/me", {"timezone": "Mars/Base"}) == (422, error)
    error = {"errors": {"queue_limit": "Queue limit must be an integer 0 to 50"}}
    assert save("/me", {"queue_limit": "51"}) == (422, error)
    row = db.execute("SELECT * FROM reviewer WHERE login = 'Bob'").fetchone()
    assert (row["queue_limit"], row["timezone"], row["paused"]) == (5, "Asia/Tokyo", 1)
    assert [a["subject"] for a in audit()[rows:]] == ["Bob"]
    for paused in (0, 1):
        assert save("/me", {"paused": str(paused)}) == (200, {"ok": True})
        assert db.execute("SELECT paused FROM reviewer WHERE login = 'Bob'").fetchone()[0] == paused


def test_audit_values():
    assert web.fields('{"queue_limit": 3.0, "timezone": "UTC", "paused": false}') == (
        "queue_limit: 3\ntimezone: UTC\npaused: false"
    )
    assert web.fields("400.0") == "400" and web.fields("0.5") == "0.5" and web.fields("x") == "x"
    rows = [{"old": None, "new": "1", "reason": None}, {"old": "2", "new": "3", "reason": ""}]
    assert views.audit_columns(rows) == ["old", "new"]


def test_setting_groups_hold_each_setting_once(db):
    keys = [key for keys in views.SETTING_GROUPS.values() for key in keys]
    assert sorted(keys) == sorted(assigner.settings(db))
    assert set(keys) <= set(views.LABELS)


def test_me_validation(client, github, db, cfg):
    log_in(client, github, "bob")
    token = csrf(client)
    bad = [
        ({"queue_limit": "51", "timezone": "UTC"}, "Queue limit must be an integer 0 to 50"),
        ({"queue_limit": "x", "timezone": "UTC"}, "The value must be a number"),
        ({"queue_limit": "1e1", "timezone": "UTC"}, "The value must be a number"),
        ({"queue_limit": "3.5", "timezone": "UTC"}, "Queue limit must be an integer"),
        ({"queue_limit": "3", "timezone": "Mars/Base"}, "Mars/Base is not an IANA time zone"),
        ({"queue_limit": "3", "timezone": "UTC", "paused": "yes"}, "Paused must be 0 or 1"),
    ]
    for body, message in bad:
        r = post(client, "/me", body, token)
        assert r.status_code == 422 and message in "\n".join(r.json()["errors"].values()), body
    body = {
        "queue_limit": "7",
        "timezone": "Europe/Berlin",
        "schedule": "weekly",
        "paused": "1",
    }
    assert post(client, "/me", body, token).json() == {"ok": True}
    row = db.execute("SELECT * FROM reviewer WHERE login = 'Bob'").fetchone()
    assert {k: str(row[k]) for k in body} == body
    page = client.get("/me").text
    assert '<option value="Europe/Berlin" selected>' in page
    assert '<option value="weekly" selected>' in page
    assert '<optgroup label="Europe">' in page
    assert 'name="queue_limit" type="number" value="7" min="0" max="50" step="1"' in page
    assert 'name="paused" value="1" checked' in page
    # Each other reviewer stays as it was.
    alice = db.execute("SELECT * FROM reviewer WHERE login = 'alice'").fetchone()
    assert (alice["queue_limit"], alice["paused"]) == (3, 0)


def test_dispatch_buttons_dispatch_for_the_session_login(client, github, db, monkeypatch):
    for n in range(1, 6):
        add_pr(db, n)
        add_run(db, n)
    log_in(client, github, "ALICE")
    token = csrf(client)

    def picks(dispatch_id: int) -> list:
        return json.loads(
            db.execute("SELECT picks FROM dispatch WHERE id = ?", (dispatch_id,)).fetchone()[0]
        )

    r = post(client, "/queue/one-more", {"reviewer": "Bob"}, token)
    assert r.json() == {"ok": True, "dispatch": 1, "picks": picks(1)} and len(picks(1)) == 1
    r = post(client, "/queue/fill", {"reviewer": "Bob"}, token)
    assert r.json() == {"ok": True, "dispatch": 2, "picks": picks(2)}
    rows = db.execute("SELECT reviewer, actor, kind, wanted FROM dispatch ORDER BY id").fetchall()
    assert [tuple(r) for r in rows] == [
        ("alice", "alice", "one_more", 1),
        ("alice", "alice", "fill", 2),
    ]
    page = client.get("/dispatches/2").text
    assert "gives the stored picks" in page
    assert f"<div>{user('alice')}: 2</div>" in page
    assert "size_half: 400\n" in page
    queue = client.get("/queue").text
    picked = picks(1) + picks(2)
    assert len(picked) == 3
    for p in picked:
        assert f'href="https://github.com/{p["repo"]}/pull/{p["number"]}"' in queue
        assert f'aria-label="Details of {p["repo"]}#{p["number"]}"' in queue
    assert queue.count('<p class="said">summary</p>') == 3
    assert queue.count(">1 finding</a>") == 3 and queue.count(">Security</span>") == 3
    log_in(client, github, "dan")
    post(client, "/queue/one-more")
    assert picks(3)[0]["co_reviewer"] == "Bob"

    def fail(*args):
        raise ValueError("no PR")

    monkeypatch.setattr(web.assigner, "dispatch", fail)
    r = post(client, "/queue/one-more")
    assert r.status_code == 422 and r.json() == {"errors": {"dispatch": "no PR"}}


def test_fill_for_a_reviewer(client, github, db, cfg):
    for n in range(1, 4):
        add_pr(db, n)
        add_run(db, n)
    log_in(client, github, "alice")
    token = csrf(client)
    page = client.get("/queues").text
    assert 'data-dispatch="/queues/Bob/fill">Fill (' in page
    r = post(client, "/queues/bob/fill", {}, token)
    assert r.status_code == 200 and r.json()["dispatch"] == 1
    row = db.execute("SELECT reviewer, actor, kind FROM dispatch").fetchone()
    assert tuple(row) == ("Bob", "alice", "fill")
    r = post(client, "/queues/nobody/fill", {}, token)
    assert r.status_code == 422 and "not a reviewer" in r.json()["errors"]["dispatch"]
    assigner.set_reviewer(db, cfg, "Bob", paused=True, actor="test")
    r = post(client, "/queues/Bob/fill", {}, token)
    assert r.status_code == 422 and r.json() == {"errors": {"dispatch": "Bob is paused"}}
    assert 'data-dispatch="/queues/Bob/fill"' not in client.get("/queues").text


def test_fill_all(client, github, db, cfg):
    for n in range(1, 6):
        add_pr(db, n)
        add_run(db, n)
    assigner.set_reviewer(db, cfg, "Bob", paused=True, actor="test")
    # The sync runs first: it ends the assignment of a login that is not a reviewer.
    gone = add_assignment(db, 1, "gone")
    log_in(client, github, "alice")
    assert 'data-dispatch="/queues/fill-all"' in client.get("/queues").text
    r = post(client, "/queues/fill-all", {}, csrf(client))
    row = db.execute("SELECT state, end_reason FROM assignment WHERE id = ?", (gone,)).fetchone()
    assert tuple(row) == ("ended", "removed")
    got = r.json()["dispatches"]
    rows = db.execute("SELECT id, reviewer, actor, kind FROM dispatch").fetchall()
    assert {d["reviewer"] for d in got} == {r["reviewer"] for r in rows} == {"alice", "dan"}
    assert {(r["actor"], r["kind"]) for r in rows} == {("alice", "fill")}
    assert all(
        d["picks"]
        == json.loads(
            db.execute("SELECT picks FROM dispatch WHERE id = ?", (d["dispatch"],)).fetchone()[0]
        )
        for d in got
    )


def test_clear_all(client, github, db, cfg):
    add_pr(db, 1)
    a = add_assignment(db, 1, "bob")
    log_in(client, github, "alice")
    page = client.get("/queues").text
    assert 'data-act="/queues/clear-all" data-confirm=' in page
    assert post(client, "/queues/clear-all", {}, csrf(client)).json()["cleared"] == 1
    row = db.execute("SELECT state, end_reason FROM assignment WHERE id = ?", (a,)).fetchone()
    assert tuple(row) == ("ended", "returned")


def test_reviewer_fields_of_someone_else(client, github, db, cfg):
    log_in(client, github, "alice")
    token = csrf(client)
    page = client.get("/queues").text
    assert 'name="Bob.queue_limit"' in page and 'name="Bob.paused"' in page
    row = "SELECT * FROM reviewer WHERE login = 'Bob'"
    before = dict(db.execute(row).fetchone())
    changes = {"queue_limit": "7", "timezone": "UTC", "schedule": "weekly", "paused": "1"}
    for field, value in changes.items():
        assert post(client, "/queues/reviewers", {f"Bob.{field}": value}, token).status_code == 200
    page = client.get("/queues").text.split('name="Bob.timezone"')[1].split("</tr>")[0]
    assert '<optgroup label="Europe">' in page
    assert re.findall(r'value="([^"]+)" selected', page) == ["UTC", "weekly"]
    assert 'name="Bob.paused" type="checkbox" value="1" checked' in page
    bob = dict(db.execute(row).fetchone())
    new = {"queue_limit": 7, "timezone": "UTC", "schedule": "weekly", "paused": 1}
    assert bob == before | new
    audit = db.execute(
        "SELECT actor, subject FROM audit WHERE kind = 'reviewer' AND actor != 'config'"
    ).fetchall()
    assert [tuple(r) for r in audit] == [("alice", "Bob")] * 4
    for key, value, message in [
        ("bob.queue_limit", "2.5", "Queue limit must be an integer"),
        ("bob.queue_limit", "51", "integer 0 to 50"),
        ("bob.queue_limit", "x", "must be a number"),
        ("bob.timezone", "Mars/Base", "Mars/Base is not an IANA time zone"),
        ("bob.schedule", "hourly", "Refill must be one of daily"),
        ("bob.paused", "yes", "Paused must be 0 or 1"),
        ("bob.theme", "dark", "theme is not a field"),
        ("bob", "3", "bob is not a field"),
        ("eve.queue_limit", "3", "eve is not a reviewer"),
    ]:
        r = post(client, "/queues/reviewers", {key: value}, token)
        assert r.status_code == 422 and message in r.json()["errors"][key], key
    assert dict(db.execute(row).fetchone()) == bob


def test_refresh(client, github, db, cfg, now, monkeypatch):
    add_pr(db, 1)
    add_assignment(db, 1, "alice")
    log_in(client, github, "alice")
    token = csrf(client)
    pages = ("/queue", f"/pr/{REPO}/1")
    assert not any("/refresh" in client.get(path).text for path in pages)
    assert post(client, "/refresh", token=token).status_code == 422

    hub = client.app.app.state.github = object()
    failures = [
        web.facts.Outage("x"),
        web.github.RateLimited("x"),
        web.github_app.AppError("x"),
        httpx.ConnectError("x"),
    ]

    def refresh(db, cfg, client, at):
        assert client is hub and at == now
        if failures:
            raise failures.pop()
        with store.write(db):
            db.execute("UPDATE pr SET state = 'merged'")

    monkeypatch.setattr(web.facts, "refresh", refresh)
    assert all('data-act="/refresh"' in client.get(path).text for path in pages)
    while failures:
        r = post(client, "/refresh", token=token)
        assert r.status_code == 422 and "GitHub could not be read" in r.text
    assert post(client, "/refresh", token=token).json() == {"ok": True}
    # The sync ends the assignment of the merged PR.
    assert db.execute("SELECT state FROM assignment").fetchone()[0] == "ended"


def test_huge_ids_give_404(client, github):
    log_in(client, github)
    big = "9" * 19
    for path in [f"/pr/{REPO}/{big}", f"/run/{big}", f"/dispatches/{big}"]:
        assert client.get(path).status_code == 404, path
    assert client.get(f"/pr/{REPO}/{'9' * 18}").status_code == 404


def test_no_slash_redirect(client):
    r = client.get("/queue/", headers={"Host": "evil.example"}, follow_redirects=False)
    assert r.status_code == 404 and "location" not in r.headers


def test_index_groups(client, github, db, cfg):
    # A classified draft and each PR with no public classification go to the second group, newest
    # first over all repositories.
    cfg.repos.append(Repo("o/other"))
    add_pr(db, 1, title="LIGHT", size=5000)
    add_run(db, 1)
    add_pr(db, 2, title="HEAVY")
    add_run(db, 2)
    add_pr(db, 3, draft=1, title="DRAFTPR", ready_at="2026-12-15T00:00:00Z")
    add_run(db, 3)
    add_pr(db, 4, title="FAILEDPR", ready_at="2026-12-11T00:00:00Z")
    add_run(db, 4, status="failed", text="first line\n")
    add_pr(db, 5, title="NEWPR", ready_at="2026-12-12T00:00:00Z")
    out = output(injection={"verdict": True, "quote": "q"})
    add_pr(db, 6, title="INJECTEDPR")
    add_run(db, 6, out=out)
    add_pr(db, 1, repo="o/other", title="OTHERPR", ready_at="2026-12-13T00:00:00Z")
    add_pr(db, 7, state="closed", title="CLOSEDPR")
    add_pr(db, 8, title="ENHANCEMENT", size=0)
    add_run(db, 8, out=output(type={"value": "enhancement", "confidence": "high", "reason": "r"}))
    body = client.get("/").text
    top, bottom = body.split("<h2>Not classified</h2>")
    # By category, then by weight: 8 has the highest weight.
    assert re.findall(r"HEAVY|LIGHT|ENHANCEMENT", top) == ["HEAVY", "LIGHT", "ENHANCEMENT"]
    # Each category with a PR has its own table, with its share and count.
    groups = re.findall(
        r'<h2>([^<]+)</h2>\n<div><b>([^<]+)</b> <span class="muted">([^<]+)</span>', top
    )
    assert groups == [("WebGPU bug", "33%", "2 PRs"), ("WebGPU enhancement", "17%", "1 PR")]
    assert top.count("<tbody") == 2
    titles = re.findall(r"[A-Z]+PR\b", bottom)
    assert titles == ["DRAFTPR", "OTHERPR", "NEWPR", "FAILEDPR", "INJECTEDPR"]
    assert "(draft)" in bottom and "CLOSEDPR" not in body
    assert bottom.count('data-label="State" class="nowrap">Not classified</td>') == 5
    assert "run " not in bottom and "first line" not in bottom
    # A maintainer sees the reason and the run.
    log_in(client, github)
    bottom = client.get("/").text.split("<h2>Not classified</h2>")[1]
    for text in [
        "injection verdict",
        "waiting for a first run",
        "waiting for a retry",
        'href="/run/4"',
        'href="/run/5"',
        "first line",
        "draft</td>",
    ]:
        assert text in bottom, text
    assert "Not classified</td>" not in bottom


@pytest.mark.parametrize("findings", [[finding()], []])
def test_security_flag_is_invisible_on_public_pages(client, db, findings):
    for number, author in [(101, "carol"), (202, "erin")]:
        add_pr(db, number, author=author, title="Same title")
    for number, verdict in [(101, True), (202, False)]:
        security = {"verdict": verdict, "confidence": "high", "reason": f"{verdict}."}
        out = output(findings=findings, security=security)
        add_run(db, number, out=out, described=True)

    def normal(body: str) -> str:
        for old in ("101", "202"):
            body = body.replace(old, "N")
        return body.replace("carol", "A").replace("erin", "A")

    one, two = (client.get(f"/pr/{REPO}/{n}").text for n in (101, 202))
    assert "Same title" in one and ("Finding title" in one) == bool(findings) and one != two
    assert normal(one) == normal(two)
    rows = re.findall(r"<tr role=\"row\"[^>]*>\n<td.*?</tr>", client.get("/").text, re.S)
    assert len(rows) == 2 and rows[0] != rows[1]
    assert normal(rows[0]) == normal(rows[1])


def test_freshness(client, db, cfg):
    cfg.repos.append(Repo("o/other"))
    body = client.get("/").text
    assert '<span>o/r: not read yet <span class="stale">(stale)</span></span>' in body
    # 3 poll intervals of 10 minutes: 30 minutes is fresh, 31 is stale.
    db.execute("INSERT INTO refresh (repo, at) VALUES ('o/r', '2026-12-17T11:30:00Z')")
    db.execute("INSERT INTO refresh (repo, at) VALUES ('o/other', '2026-12-17T11:29:00Z')")
    body = client.get("/").text
    time = '<time class="ago" datetime="2026-12-17T11:30:00Z" title="2026-12-17 11:30 UTC">'
    assert f"<span>o/r: read {time}30 min ago</time></span>" in body
    assert '31 min ago</time> <span class="stale">(stale)</span></span>' in body
    assert body.count("(stale)") == 1


def test_reason_is_invisible_on_public_pages(client, github, db):
    """PRs of the second group that differ only in private state give the same public pages."""
    numbers = [101, 202, 303, 404, 505]
    for n in numbers:
        add_pr(db, n, title="Same title")
    add_run(db, 202, status="failed", text=MARK)
    add_run(db, 303, out=output(MARK, injection={"verdict": True, "quote": "q"}), text=MARK)
    add_run(db, 404, status="running", text=MARK)
    db.execute("INSERT INTO request VALUES (?, 505, 'alice', '2026-12-17T00:00:00Z')", (REPO,))
    # A dispatch gave PR 303 before its injection verdict.
    add_assignment(db, 303, "Bob")

    def normal(body: str) -> str:
        for n in numbers:
            body = body.replace(str(n), "N")
        return body

    def check():
        pages = {normal(client.get(f"/pr/{REPO}/{n}").text) for n in numbers}
        assert len(pages) == 1 and MARK not in pages.pop()
        body = client.get("/").text
        rows = re.findall(r"<tr role=\"row\">\n<td.*?</tr>", body, re.S)
        assert len(rows) == 5 and len({normal(r) for r in rows}) == 1
        assert MARK not in body

    check()
    log_in(client, github, "mallory")
    check()


def test_drafts_are_not_classified_on_public_pages(client, db):
    """A classified draft gives the same public pages as a draft with no run."""
    for n in (101, 202):
        add_pr(db, n, draft=1, title="Same title")
    add_run(db, 101)
    one, two = (client.get(f"/pr/{REPO}/{n}").text for n in (101, 202))
    assert one.replace("101", "N") == two.replace("202", "N")
    assert "<h2>Priority" not in one
    body = client.get("/").text
    assert body.count('data-label="State" class="nowrap">Not classified</td>') == 2


def test_maintainer_pages(client, github, db):
    seed_private(db)
    add_pr(db, 4, labels=[{"name": "type: enhancement", "by": "x", "human": True}])
    add_run(db, 4)
    log_in(client, github)
    page = client.get(f"/pr/{REPO}/1").text
    for text in ["Triage now", user("Bob"), f"{MARK}audit"]:
        assert text in page, text
    page = client.get("/run/2").text
    for field in [
        "system prompt",
        "input",
        "schema",
        "raw",
        "note",
        "toolinput",
        "result",
        "toolerror",
    ]:
        assert f"{MARK}{field}" in page, field
    assert "· 5 input</p>" in page
    assert f"{MARK}injection" in client.get("/needs-look").text
    assert "PR 3" in client.get("/needs-look").text
    assert f"{MARK}security" in client.get("/security").text
    assert f"{REPO}#4" in client.get("/disagreements").text
    assert "Bob" in client.get("/queues").text
    assert client.get("/dispatches").status_code == 200
    assert f"{MARK}excluded" in client.get("/dispatches/1").text
    assert client.get("/run/99").status_code == 404
    assert client.get(f"/pr/{REPO}/99").status_code == 404
    # The nav has each page as a plain item, with no menu.
    nav = re.search(r"<nav[^>]*>(.*?)</nav>", client.get("/").text, re.S).group(1)
    assert re.findall(r'<a href="([^"]+)"', nav) == [
        *["/", "/queue", "/queues", "/security", "/needs-look", "/status"],
        *["/runs", "/disagreements", "/dispatches", "/audit", "/settings"],
    ]
    assert "<details" not in nav


def test_curves(db):
    s = assigner.settings(db) | {"author_floor": 0.5, "author_half": 3, "wait_days": 100}
    for title in ("Size", "Author", "Concurrency", "Wait"):
        points = views.curve(title, s)["points"]
        assert (points[0]["x"], points[-1]["x"]) == (5, 95)
        assert all(25 <= p["y"] <= 110 for p in points)
    author = {p["at"]: p["value"] for p in views.curve("Author", s)["points"] if p["label"]}
    assert author == pytest.approx({0: 0.5, 1: 0.625, 2: 0.7, 3: 0.75, 5: 0.8125, 10: 23 / 26})
    # The top of the chart is the highest value, or 1.
    wait = views.curve("Wait", s | {"wait_cap": 4})
    assert wait["one"] == pytest.approx(110 - 85 / 4) and wait["points"][-1]["y"] == 25
    assert views.curve("Wait", s | {"wait_cap": 0.5})["one"] == 25
    assert views.curve("Shares", s) is None


def test_shares(client, github, db):
    s = assigner.settings(db)
    keys = views.SETTING_GROUPS["Shares"]
    got = views.shares(s | dict(zip(keys, (2, 1, 0, 1), strict=True)))
    assert [(x["name"], x["x"], x["percent"]) for x in got] == [
        ("WebGPU bug", 0, 50),
        ("native bug", 50, 25),
        ("WebGPU enhancement", 75, 0),
        ("native enhancement", 75, 25),
    ]
    assert [x["percent"] for x in views.shares(s | dict.fromkeys(keys, 0))] == [0] * 4
    small = views.shares(s | dict(zip(keys, (300, 1, 1, 0), strict=True)))
    macros = web.templates().get_template("macros.html.jinja").module
    bars = macros.share_bars(small)
    assert "native bug <b>&lt;1%</b>" in bars and "native enhancement <b>0%</b>" in bars
    log_in(client, github)
    values = dict(zip(keys, ("3", "1", "0", "0"), strict=True))
    values |= {"size_floor": "0.5", "size_half": "400", "author_floor": "0.5", "author_half": "3"}
    values |= {"concurrency_half": "2", "wait_cap": "1.5", "wait_days": "180"}
    assert post(client, "/settings", values).json()["ok"]
    page = client.get("/settings").text
    names = ["state", "Shares", "Size", "Author", "Concurrency", "Wait"]
    assert re.findall(r'data-live="([^"]+)"', page) == names
    for formula in (
        "weight = size × author × concurrency × wait",
        "0.5 + 0.5 / (1 + lines / 400)",
        "0.5 + 0.5 × merged / (merged + 3)",
        "1 / (1 + (rank − 1) / 2)",
        "min(1.5, 1 + days / 180)",
    ):
        assert f"<code>{formula}</code>" in page
    # A visitor sees no curve; test_index_groups has the shares on `/`.
    post(client, "/logout")
    visitor = client.get("/").text
    bar = '<rect class="share_native_bug" x="75.0%" width="25.0%" height="100%" rx="4">'
    assert bar in page and "native bug <b>25%</b>" in page
    assert "Log in with GitHub" in visitor and 'class="curve"' not in visitor


def test_theme(client, github, db):
    def scheme(path):
        return re.search(r'<meta name="color-scheme" content="([^"]*)">', client.get(path).text)[1]

    add_pr(db, 1)
    assert scheme("/") == "light dark"
    log_in(client, github)
    token = csrf(client)
    for theme, content in (("dark", "dark"), ("light", "light"), ("system", "light dark")):
        assert post(client, "/me", {"theme": theme}, token).json() == {"ok": True}
        assert f'<option value="{theme}" selected>' in client.get("/me").text
        for path in ("/", "/me", f"/pr/{REPO}/1", f"/pr/{REPO}/99"):
            assert scheme(path) == content, path
    r = post(client, "/me", {"theme": "blue"}, token)
    assert (r.status_code, r.json()["errors"]) == (
        422,
        {"theme": "Theme must be system, light or dark"},
    )


@pytest.mark.parametrize("dev", [False, True])
def test_public_view(cfg, client, github, db, dev):
    seed_private(db)
    pages = ["/", f"/pr/{REPO}/1"]
    main = re.compile("<main.*</main>", re.S)
    visitor = [main.search(client.get(path).text)[0] for path in pages]
    if dev:
        client = dev_client(cfg)
    else:
        log_in(client, github)
    assert "Exit public view" not in client.get("/").text
    # The button is only on the pages that a visitor can open.
    assert "/public-view/start" in client.get("/").text
    assert "/public-view/start" not in client.get("/queue").text
    assert post(client, "/public-view/start").json() == {"ok": True}
    assert [main.search(client.get(path).text)[0] for path in pages] == visitor
    page = client.get("/").text
    assert "Exit public view" in page and "alice" not in page.split("<main")[0]
    assert "Log in with GitHub" not in page and '"/queue"' not in page
    assert client.get("/queue").status_code == 404
    assert post(client, "/queue/fill").status_code == 404
    assert post(client, "/public-view/stop").json() == {"ok": True}
    assert client.get("/queue").status_code == 200


@pytest.mark.parametrize(
    "env,message",
    [
        ({"TRIAGE_OAUTH_CLIENT_SECRET": "x"}, "TRIAGE_SESSION_SECRET"),
        (ENV | {"TRIAGE_SESSION_SECRET": "s" * 31}, "TRIAGE_SESSION_SECRET"),
        ({"TRIAGE_SESSION_SECRET": "s" * 32}, "TRIAGE_OAUTH_CLIENT_SECRET"),
        (ENV | {"TRIAGE_OAUTH_CLIENT_SECRET": ""}, "TRIAGE_OAUTH_CLIENT_SECRET"),
    ],
)
def test_startup_refusals(cfg, env, message):
    with pytest.raises(SystemExit, match=message):
        web.create_app(cfg, store.path(cfg), env=env)


def dev_client(cfg, login="alice") -> TestClient:
    """A client of the app with dev login, from a LAN peer, with no secret set."""
    cfg.web.public_per_ip_per_minute = 10_000
    app = web.create_app(cfg, store.path(cfg), env={}, dev_login=login)
    return TestClient(app, base_url="http://192.168.1.20:8000", client=("192.168.1.30", 50000))


def test_dev_login(cfg, db):
    seed_private(db)
    with dev_client(cfg, "ALICE") as client:
        # Not `Secure`: browsers drop a `Secure` cookie over http.
        cookie = client.get("/").headers["set-cookie"].lower()
        assert "httponly" in cookie and "secure" not in cookie
        for method, path, who in paths():
            if who == "maintainer" and method == "GET" and path not in ("/run/1", "/dispatches/1"):
                assert client.get(path).status_code == 200, path
        assert client.get("/run/1").status_code == 200
        assert f"{MARK}excluded" in client.get("/dispatches/1").text
        assert "Log out" not in client.get("/queue").text
        assert client.get("/login").status_code == 404
        assert client.get("/auth/callback").status_code == 404
        # Dev login does not remove the CSRF check.
        assert client.post("/settings", json={"size_half": "5"}).status_code == 403
        assert assigner.settings(db)["size_half"] == 400


def test_dev_login_startup_refusals(cfg):
    with pytest.raises(SystemExit, match="--dev-login"):
        web.create_app(cfg, store.path(cfg), env={}, dev_login="mallory")


def add_assignment(db, number, reviewer, source="dispatch", state="active") -> int:
    return db.execute(
        "INSERT INTO assignment (repo, number, reviewer, source, state, created_at, active_since)"
        " VALUES (?, ?, ?, ?, ?, '2026-12-16T00:00:00Z', '2026-12-16T00:00:00Z')",
        (REPO, number, reviewer, source, state),
    ).lastrowid


def test_pr_page_names_the_partner(client, github, db):
    add_pr(db, 1)
    first, second = add_assignment(db, 1, "alice"), add_assignment(db, 1, "Bob", "co")
    db.execute("UPDATE assignment SET partner_id = ? WHERE id = ?", (second, first))
    db.execute("UPDATE assignment SET partner_id = ? WHERE id = ?", (first, second))
    log_in(client, github)
    page = client.get(f"/pr/{REPO}/1").text
    assert "<h2>Reviewers</h2>" in page and user("alice") in page and user("Bob") in page
    assert f"· with {user('Bob')}</span>" in client.get("/queue").text


def test_queue_slots(client, github, db):
    for n in range(1, 8):
        add_pr(db, n)
    add_run(db, 1)
    db.execute("UPDATE run SET status = 'running', output = NULL")
    for n, source in [(1, "dispatch"), (2, "co"), (3, "human"), (4, "dispatch")]:
        add_assignment(db, n, "alice", source)
    add_assignment(db, 5, "alice")
    add_assignment(db, 6, "alice", state="reviewed")
    add_assignment(db, 7, "Bob", state="reviewed")
    log_in(client, github)
    page = client.get("/queues").text
    alice, bob, dan = re.split(r'<div class="board[ "]', page)[1:]
    # The limit is 3: three slots, then the limit mark and two over it.
    slots = re.findall(r'class="slot( over)?" href="/pr/o/r/(\d)"', alice)
    assert slots == [("", "1"), ("", "2"), ("", "3"), (" over", "4"), (" over", "5")]
    assert 'class="limit"' in alice and 'class="slot free"' not in alice
    assert f'aria-label="{REPO}#5 PR 5, over the limit"' in alice
    assert "Waiting for author:" in alice and "#6" in alice
    assert bob.count('class="slot free"') == 3 and "#7" in bob and 'class="limit"' not in bob
    assert "no write access" in dan and "no write access" not in alice
    # The system state: 6 PRs wait for a first run, 1 run is running, the pool is empty.
    stats = re.findall(r"<b>(\d+)</b><span>([^<]+)</span>", client.get("/status").text)
    assert stats == [
        ("0", "PRs in the pool"),
        ("6", "wait for a first run"),
        ("0", "wait for a retry"),
        ("0", "wait for a run of a new head"),
        ("1", "runs in progress"),
    ]
    page = client.get("/queue").text
    groups = re.findall(r'<h2>([^<]+) <span class="count">(\d+)</span></h2>', page)
    assert groups == [("Review requested", "5"), ("Waiting for author", "1")]
    # A draft uses no slot.
    db.execute("UPDATE pr SET draft = 1 WHERE number = 1")
    alice = re.split(r'<div class="board[ "]', client.get("/queues").text)[1]
    assert alice.count('href="/pr/o/r/') == 6 and "Draft:" in alice
    assert '<h2>Draft <span class="count">1</span></h2>' in client.get("/queue").text


def test_review_status(db):
    def status(state="reviewed", reviews=(), **over):
        db.execute("DELETE FROM pr")
        rows = [{"by": "Alice", "at": "2026-12-16T00:00:00Z"} | r for r in reviews]
        add_pr(db, 1, reviews=rows, **over)
        pr = views.find_pr(db, REPO, 1)
        a = {"reviewer": "alice", "state": state, "source": "dispatch"}
        got = views.review_status(pr, a)
        return got["status"], got["new_commits"]

    approved, comment = {"state": "APPROVED", "head": "h"}, {"state": "COMMENTED", "head": "h"}
    changes = {"state": "CHANGES_REQUESTED", "head": "old"}
    assert status("active") == ("Review requested", False)
    assert status("active", [changes]) == ("Review requested", False)
    assert status(reviews=[approved], draft=1) == ("Approved", False)
    assert status(reviews=[approved]) == ("Approved", False)
    assert status(reviews=[changes]) == ("Changes requested", True)
    # A comment does not replace a request for changes, but it is a review of the new commits.
    assert status(reviews=[changes, comment]) == ("Changes requested", False)
    assert status(reviews=[comment | {"by": "Bob"}, comment]) == ("Commented", False)
    assert status() == (None, False)
    # A row of an older poll has no head.
    assert status(reviews=[{"state": "APPROVED"}]) == ("Approved", False)


def test_next_dispatch(db, cfg, now):
    alice = assigner.reviewer(db, cfg, "alice")
    # `now` is 12:00 UTC; alice is in UTC with dispatch_hour 3: today's dispatch is due.
    assert views.next_dispatch(db, alice, 3, now) == {"due": True}
    # `now` is a Thursday: a dispatch for Monday is late, and one for Wednesday is not.
    weekly = alice | {"schedule": "weekly"}
    assert views.next_dispatch(db, weekly, 3, now) == {"due": True}
    yesterday = now.replace(day=16)
    assigner.dispatch(db, cfg, "alice", "scheduled", "daemon", yesterday, seed=1)
    got = views.next_dispatch(db, weekly, 3, now)
    assert (got["due"], got["at"].day) == (False, 21)
    later = views.next_dispatch(db, alice, 13, now)
    assert (later["at"].hour, later["hours"]) == (13, 1)
    assigner.dispatch(db, cfg, "alice", "scheduled", "daemon", now, seed=1)
    tomorrow = views.next_dispatch(db, alice, 3, now)
    assert (tomorrow["at"].day, tomorrow["hours"]) == (18, 15)
    assert views.next_dispatch(db, alice | {"paused": True}, 3, now) is None
    for schedule, day in (("weekdays", 18), ("twice a week", 21), ("weekly", 21)):
        assert views.next_dispatch(db, alice | {"schedule": schedule}, 3, now)["at"].day == day
    assert views.next_dispatch(db, alice | {"schedule": "never"}, 3, now) is None
    # 12:00 UTC is 21:00 in Tokyo: the next dispatch at 3 is 6 hours later, local time.
    tokyo = views.next_dispatch(db, alice | {"timezone": "Asia/Tokyo"}, 3, now)
    assert (tokyo["at"].day, tokyo["at"].hour, tokyo["hours"]) == (18, 3, 6)
    # The 17th is done, and it is still the 16th for a zone that the reviewer goes back to.
    samoa = views.next_dispatch(
        db, alice | {"timezone": "Pacific/Pago_Pago"}, 3, now.replace(hour=1)
    )
    assert (samoa["due"], samoa["at"].day) == (False, 18)


def test_board_with_limit_0(db, cfg, now):
    add_pr(db, 1)
    add_assignment(db, 1, "alice")
    alice = assigner.reviewer(db, cfg, "alice") | {"queue_limit": 0}
    b = views.board(db, alice, now, 3)
    assert (len(b["filled"]), b["empty"], len(b["over"])) == (0, 0, 1)


def test_priority_tiles(client, db, cfg):
    # 400 lines, 3 merged PRs, rank 1, ready 7 days ago, a webgpu bug from the model.
    add_pr(db, 1)
    add_run(db, 1)
    pr = views.find_pr(db, REPO, 1)
    run = store.classification(db, REPO, 1)
    entry = views.weigh(db, cfg, pr, run, assigner.settings(db), store.now())
    tiles = views.tiles(entry["factors"], entry["inputs"], assigner.settings(db))
    got = {t["name"]: (t["value"], t["input"], t["pull"], t["bar"]) for t in tiles}
    assert got == {
        "size": (0.5, "400 source lines", "down", 0.5),
        "author": (0.75, "3 merged PRs", "down", 0.75),
        "concurrency": (1, "rank 1 of the author's open PRs", "none", 1),
        "wait": (1.5, "7.0 days since ready", "up", 0.5),
    }
    view = views.public_pr(pr, run, entry, cfg)
    assert views.tiles(view["factors"], view["inputs"], assigner.settings(db)) == tiles
    page = client.get(f"/pr/{REPO}/1").text
    assert page.count('<div class="tile ') == 5 and "400 source lines" in page
    assert '<rect class="fill down" width="50.0" height="10"/>' in page
    rounded = '<span title="0.5625">0.56</span>'
    assert f'<div class="value">{rounded}</div>' in page
    assert f'data-sort="0.5625">{rounded}</td>' in client.get("/").text


def test_short():
    values = {0.06508: "0.065", 0.5: "0.5", 1: "1", 1.234: "1.2", 9.96: "10", 123.4: "123"}
    assert {v: web.short(v) for v in values} == values


def test_error_pages(client, github):
    for r in [client.get("/nope"), client.put("/"), client.get("/queue")]:
        assert r.headers["content-type"].startswith("text/html"), r.url
        assert '<link rel="stylesheet" href="/static/style.css">' in r.text
    assert "Not found." in client.get("/nope").text
    log_in(client, github)
    # A page that is not found shows the login of the session.
    for path in ("/dispatches/9", "/nope"):
        r = client.get(path)
        assert r.status_code == 404 and "alice" in r.text, path
        assert r.headers["cache-control"] == "no-store"


def test_times(client, github, db, cfg):
    seed_private(db)
    when = web.templates().from_string("{{ t | when }}|{{ t | when('Asia/Tokyo', short=True) }}")
    assert when.render(zone="UTC", t="2026-12-17T00:00:00Z") == (
        '<time datetime="2026-12-17T00:00:00Z">2026-12-17 00:00 UTC</time>|Thu 09:00 JST'
    )
    assert when.render(zone="UTC", t="<b>x") == "&lt;b&gt;x|&lt;b&gt;x"
    log_in(client, github, "alice")
    assert "2026-12-17 00:00 UTC" in client.get("/dispatches").text
    log_in(client, github, "bob")
    assert "2026-12-17 09:00 JST" in client.get("/dispatches").text
    # A row of /queues shows the clock and the next dispatch in the zone of its reviewer.
    assigner.set_settings(db, {"dispatch_hour": 23}, "test")
    yesterday = datetime(2026, 12, 16, 14, tzinfo=UTC)
    assigner.dispatch(db, cfg, "Bob", "scheduled", "daemon", yesterday)
    alice, bob, _ = re.split(r'<div class="board[ "]', client.get("/queues").text)[1:]
    assert 'title="UTC">Thu 12:00 UTC<' in alice and "2026-12-17 09:00 JST" in alice
    assert 'title="Asia/Tokyo">Thu 21:00 JST<' in bob and "Next: Thu 23:00 JST, in 2 h." in bob


def test_filter_boxes(client, github, db):
    seed_private(db)
    add_pr(db, 4, labels=[{"name": "type: enhancement", "by": "x", "human": True}])
    add_run(db, 4)
    log_in(client, github)
    pages = {
        "/": 1,
        "/runs": 1,
        "/audit": 1,
        "/dispatches": 1,
        "/dispatches/1": 1,
        "/needs-look": 1,
        "/security": 1,
    }
    pages |= {"/disagreements": 1, "/me": 0, "/status": 0, "/queues": 0, "/settings": 0}
    for path, count in pages.items():
        assert client.get(path).text.count(" data-filter=") == count, path
    # The weight sorts by its number; `/me` has the time zone button of the script.
    cells = re.findall(r"<td [^>]*>", client.get("/").text)
    assert any('data-label="Weight"' in c and re.search(r'data-sort="[0-9.]+"', c) for c in cells)
    zone = re.search(r"<button [^>]*\bdata-zone\b[^>]*>", client.get("/me").text)
    assert zone and " hidden" in zone[0]


def test_live_regions_are_on_maintainer_pages_only(client, github, db):
    seed_private(db)
    public = ["/", f"/pr/{REPO}/1", f"/pr/{REPO}/2"]
    for login in (None, "mallory"):
        if login:
            log_in(client, github, login)
        for path in public:
            assert "data-live" not in client.get(path).text, (login, path)
    log_in(client, github)
    live = {
        "/status": ["system", "daemon", "subscription", "storage"],
        "/queues": ["boards"],
        "/queue": ["read", "count", "free", "next", "assignments"],
    }
    live[f"/pr/{REPO}/1"] = ["read", "run-state", "runs"]
    for path, names in live.items():
        assert re.findall(r'data-live="([^"]+)"', client.get(path).text) == ["state", *names], path


def test_the_audit_page_shows_each_field_of_a_reviewer(client, github, db):
    log_in(client, github)
    assert post(client, "/me", {"paused": "1"}).json() == {"ok": True}
    assert "paused: true\ntheme: system\nschedule: daily</span></td>" in client.get("/audit").text


def test_each_page_has_the_time_of_its_data(client, github, db):
    seed_private(db)
    log_in(client, github)
    updated = '<span id="updated"></span>'
    for path in (f"/pr/{REPO}/1", "/queue", "/queues", "/status", "/settings", "/audit"):
        assert client.get(path).text.count(updated) == 1, path
    page = client.get("/").text
    assert updated not in page and page.index('<p class="fresh">') < page.index("<h1>")
    for path in ("/me", "/nope"):
        assert 'class="fresh"' not in client.get(path).text, path
    # A PR page has the last read of its repository, also for a visitor.
    db.execute(
        "INSERT OR REPLACE INTO refresh (repo, at) VALUES (?, '2026-12-17T11:57:00Z')", (REPO,)
    )
    assert "3 min ago</time>" in client.get(f"/pr/{REPO}/1").text
    post(client, "/logout")
    page = client.get(f"/pr/{REPO}/1").text
    assert f"<span>{REPO}: read " in page and "3 min ago</time>" in page and updated not in page


def test_input_sections():
    text = (
        "===== triage:facts =====\n"
        '{"a": 1}\n'
        "===== triage:body =====\n"
        "Body ===== triage:body ===== in a line\n"
        '===== triage:review {"at": "t", "author": "eve", "state": "APPROVED"} =====\n'
        '===== triage:thread {"path": "a.rs", "line": 3} =====\n'
        '===== triage:file {"path": "src/x.rs", "class": "source"} =====\n'
        "+x\n"
        "===== triage:end =====\n"
    )
    got = [
        (s["id"], s["kind"], s["title"], s["text"], s["path"]) for s in views.input_sections(text)
    ]
    assert got == [
        ("in-1", "facts", "", '{"a": 1}\n', None),
        ("in-2", "body", "", "Body ===== triage:body ===== in a line\n", None),
        ("in-3", "review", "eve, approved", "", None),
        ("in-4", "thread", "a.rs:3", "", None),
        ("in-5", "file", "src/x.rs", "+x\n", "src/x.rs"),
    ]
    assert views.input_sections("===== triage:file {bad =====\nx\n")[0]["title"] == ""
    assert [s["kind"] for s in views.input_sections("no header\n")] == ["start"]
    assert views.input_sections("") == []
    # Only a "\n" starts a line.
    text = "===== triage:body =====\nx\r===== triage:facts =====\n"
    assert [s["text"] for s in views.input_sections(text)] == ["x\r===== triage:facts =====\n"]


def test_usage():
    attempts = [
        {
            "usage": {
                "input_tokens": 10,
                "cache_read_input_tokens": 30,
                "output_tokens": 5,
                "thinking_tokens": 4,
            },
            "cost_usd": 0.5,
            "duration_ms": 1500,
            "tool_calls": [{}, {}],
        },
        {"usage": {"cache_creation_input_tokens": 60}, "cost_usd": None, "duration_ms": None},
    ]
    attempts[1]["tool_calls"] = []
    got = views.usage(attempts)
    tokens = {"input": 10, "output": 5, "thinking": 4, "cache write": 60, "cache read": 30}
    assert got["tokens"] == tokens
    assert (got["read_in"], got["cached"], got["seconds"], got["tool_calls"]) == (100, 0.3, 1.5, 2)
    assert views.usage([])["cached"] is None


def test_days_and_age(now):
    minute, hour = 1 / 1440, 1 / 24
    values = [None, 29 / 86400, 31 / 86400, 59.4 * minute, 59.7 * minute, 0.5, 47.4 * hour, 1.99]
    got = [web.days(v) for v in values + [2, 10.4]]
    assert got == [
        "",
        "less than 1 min",
        "1 min",
        "59 min",
        "1 h",
        "12 h",
        "47 h",
        "2 days",
        "2 days",
        "10 days",
    ]
    assert web.age("2026-12-16T12:00:00Z") == "24 h" and web.age(None) == ""
    # A time after now, such as from clock skew, gives 0.
    assert web.age("2026-12-18T12:00:00Z") == "less than 1 min"
    assert web.age("2026-12-17T11:56:00Z") == "4 min" and web.age("2026-12-17T11:00:00Z") == "1 h"


def test_index_shows_the_phase_and_the_reviewers_to_maintainers(client, github, db):
    add_pr(db, 1, reviews=[{"by": "Bob", "at": "2026-12-16T00:00:00Z", "state": "COMMENTED"}])
    add_run(db, 1)
    add_assignment(db, 1, "Bob", state="reviewed")
    page = client.get("/").text
    phase = '<span class="badge">Waiting for author</span>'
    assert re.search(r'data-label="Review">(.*?)</td>', page)[1] == f"<div>{phase}</div>"
    assert "Bob" not in page
    page = client.get(f"/pr/{REPO}/1").text
    assert (
        f"{phase}</p>" in page and f'{user("Bob")}</b> <span class="badge">Commented</span>' in page
    )
    log_in(client, github)
    assert f"{phase}</p>" in client.get(f"/pr/{REPO}/1").text
    cell = re.search(r'data-label="Review">(.*?)</td>', client.get("/").text)[1]
    assert cell == (
        '<div><span class="badge">Waiting for author</span></div>'
        f'<div>{user("Bob")} <span class="badge">Commented</span></div>'
    )
    assert '<tr role="row" data-state="Waiting for author">' in client.get("/").text


def test_review_of_a_pair(db, cfg):
    def show(dan, bob, reviews=()):
        db.execute("DELETE FROM pr")
        db.execute("DELETE FROM assignment")
        times = ("2026-12-16T00:00:00Z", "2026-12-16T01:00:00Z")
        rows = [
            {"by": by, "state": x, "head": head, "at": at}
            for (by, x, head), at in zip(reviews, times, strict=False)
        ]
        add_pr(db, 1, reviews=rows)
        main, co = add_assignment(db, 1, "dan", state=dan), add_assignment(db, 1, "Bob", "co", bob)
        db.execute("UPDATE assignment SET partner_id = ? WHERE id = ?", (co, main))
        db.execute("UPDATE assignment SET partner_id = ? WHERE id = ?", (main, co))
        got = views.review(db, cfg, views.find_pr(db, REPO, 1))
        a = got["reviewers"][0]
        return a["status"], a["new_commits"], a["phase"], got["phase"]

    requested, author, approved = views.PHASES
    changes, ok = ("Bob", "CHANGES_REQUESTED", "old"), ("Bob", "APPROVED", "h")
    dan_ok = ("dan", "APPROVED", "h")
    assert show("active", "active") == (requested, False, requested, requested)
    assert show("reviewed", "active", [dan_ok]) == ("Approved", False, approved, requested)
    # The review of Bob clears dan, who has no review.
    assert show("reviewed", "reviewed", [changes]) == (None, True, author, author)
    assert show("reviewed", "reviewed", [ok]) == (None, False, approved, approved)
    # The review of Bob decides.
    assert show("reviewed", "reviewed", [dan_ok, changes]) == ("Approved", False, author, author)


def test_the_co_reviewer_approves_for_the_pair(client, github, db):
    review = {"by": "Bob", "at": "2026-12-16T01:00:00Z", "state": "APPROVED", "head": "h"}
    add_pr(db, 1, reviews=[review])
    add_run(db, 1)
    main = add_assignment(db, 1, "alice", state="reviewed")
    co = add_assignment(db, 1, "Bob", "co", "reviewed")
    db.execute("UPDATE assignment SET partner_id = ? WHERE id = ?", (co, main))
    db.execute("UPDATE assignment SET partner_id = ? WHERE id = ?", (main, co))
    log_in(client, github)
    assert '<h2>Approved <span class="count">1</span></h2>' in client.get("/queue").text
    page = client.get("/").text
    assert 'data-state="Approved"' in page
    cell = re.search(r'data-label="Review">(.*?)</td>', page)[1]
    assert cell == (
        f"<div>{user('alice')} </div>"
        f'<div>{user("Bob")} <span class="badge ok">Approved</span></div>'
    )


def test_queue_groups_put_new_commits_first():
    item = {"draft": False, "phase": "Waiting for author"}
    items = [item | {"id": n, "new_commits": n == 2} for n in (1, 2, 3)]
    assert [a["id"] for a in views.queue_groups(items)["Waiting for author"]] == [2, 1, 3]


def test_review_with_no_pair(db, cfg):
    by_alice = {"by": "alice", "at": "2026-12-16T00:00:00Z", "state": "CHANGES_REQUESTED"}
    add_pr(db, 1)
    add_pr(db, 2, reviews=[by_alice])
    add_pr(db, 3, reviews=[by_alice | {"by": "dan", "state": "APPROVED"}])
    add_assignment(db, 3, "dan", state="reviewed")
    got = [views.review(db, cfg, views.find_pr(db, REPO, n))["phase"] for n in (1, 2, 3)]
    # An approval with no write access waits for a co-reviewer.
    assert got == ["No reviewer", "Waiting for author", "Review requested"]


def test_duration():
    got = [web.duration(v) for v in (None, 1.23, 59.96, 61, 3599.6)]
    assert got == ["", "1.2 s", "1 min 0 s", "1 min 1 s", "1 h 0 min"]


def test_transcript_turns_pairs_uses_results_and_calls():
    transcript = [
        {"kind": "thinking", "text": "plan"},
        # A cut input pairs with no call.
        {
            "kind": "tool_use",
            "id": "d",
            "tool": "mcp__harness__grep",
            "input": '{"pat',
            "cut": True,
        },
        {"kind": "tool_use", "id": "a", "tool": "mcp__harness__grep", "input": '{"pattern": "x"}'},
        {"kind": "tool_use", "id": "b", "tool": "mcp__harness__grep", "input": '{"pattern": "y"}'},
        {"kind": "tool_result", "id": "b", "text": "y\n" * 20, "error": False},
        {"kind": "tool_result", "id": "a", "text": "boom", "error": True},
        {"kind": "tool_result", "id": "z", "text": "lost", "error": False},
        {"kind": "tool_use", "id": "c", "tool": "StructuredOutput", "input": '{"summary": "s"}'},
        {"kind": "cut"},
    ]
    calls = [
        {"tool": "grep", "args": {"pattern": "y", "context": 0}, "chars": 40, "items": []},
        {"tool": "grep", "args": {"pattern": "x", "context": 0}, "chars": 0, "error": "boom"},
        {
            "tool": "search_github",
            "args": {"query": "q"},
            "chars": 9,
            "items": [{"repo": REPO, "number": 5}, {"repo": "x/y", "number": 6}],
        },
    ]
    href = lambda repo, number: f"/pr/{repo}/{number}" if repo == REPO else None  # noqa: E731
    turns, free = views.transcript_turns(transcript, calls, href)
    kinds = ["thinking", "tool", "tool", "tool", "result", "tool", "cut"]
    assert [t["kind"] for t in turns] == kinds
    d, a, b = turns[1:4]
    assert (d["args"], d["call"]) == (None, None)
    assert (a["tool"], a["args"], a["call"]["error"]) == ("grep", [("pattern", "x")], "boom")
    assert (a["result"]["text"], a["result"]["error"], a["result"]["short"]) == ("boom", True, True)
    assert (b["call"]["chars"], b["result"]["lines"], b["result"]["short"]) == (40, 21, False)
    assert turns[4]["result"]["text"] == "lost"
    assert (turns[5]["tool"], turns[5]["args"], turns[5]["result"]) == (
        "StructuredOutput",
        None,
        None,
    )
    assert [i["href"] for i in free[0]["items"]] == [f"/pr/{REPO}/5", None]


def test_transcript_turns_times():
    transcript = [
        {"kind": "thinking", "text": "plan", "at": 20.5},
        {"kind": "tool_use", "id": "a", "tool": "mcp__harness__grep", "input": "{}", "at": 21},
        {"kind": "tool_use", "id": "b", "tool": "mcp__harness__grep", "input": "{}", "at": 21},
        {"kind": "tool_result", "id": "a", "text": "x", "error": False, "at": 21.5},
        {"kind": "text", "text": "done", "at": 81.5},
    ]
    turns, _ = views.transcript_turns(transcript, [], lambda repo, number: None)
    assert [t["seconds"] for t in turns] == [20.5, 0.5, None, 60]
    # Entries with no times.
    old = [{k: v for k, v in e.items() if k != "at"} for e in transcript]
    turns, _ = views.transcript_turns(old, [], lambda repo, number: None)
    assert {t["seconds"] for t in turns} == {None}


def test_model_output_links_only_config_repos(db, cfg):
    add_pr(db, 1)
    add_pr(db, 9)
    out = output(
        related=[
            {"repo": REPO, "number": 9, "relation": "fixes", "reason": "r"},
            {"repo": REPO, "number": 8, "relation": "related", "reason": "r"},
            {"repo": "o/s", "number": 9, "relation": "related", "reason": "r"},
            {"repo": REPO, "number": "9", "relation": "related", "reason": "r"},
            {"repo": REPO, "number": 0, "relation": "related", "reason": "r"},
        ],
        findings=[{"path": "src/x.rs", "line": 2, "text": "t"}],
    )
    run = db.execute("SELECT * FROM run WHERE id = ?", (add_run(db, 1, out=out),)).fetchone()
    said = views.model_said(db, cfg, run, {"src/x.rs": "in-4"})
    hrefs = [f"/pr/{REPO}/9", f"https://github.com/{REPO}/issues/8", None, None, None]
    assert [r["href"] for r in said["related"]] == hrefs
    assert said["findings"][0]["anchor"] == "in-4"
    names = {v["name"]: (v["value"], v["tone"]) for v in said["verdicts"]}
    assert names == {
        "authorship": ("AI-written", "info"),
        "type": ("bug", "info"),
        "impact": ("webgpu", "info"),
        "injection": ("no", ""),
        "security": ("yes", "bad"),
        "serious fix": ("no", ""),
        "trivial": ("no", ""),
    }


def test_run_page(client, github, db):
    evil = "<script>alert(1)</script>‮"
    add_pr(db, 1)
    first = add_run(db, 1, status="failed")
    run_id = add_run(db, 1)
    last = add_run(db, 1)
    message = (
        "===== triage:body =====\n"
        f"{evil}\n"
        '===== triage:file {"path": "' + evil[:-1] + '"} =====\n'
        "+x\n"
    )
    db.execute("UPDATE run SET input = ? WHERE id = ?", (message, run_id))
    transcript = [
        {
            "kind": "tool_use",
            "id": "a",
            "tool": "mcp__harness__grep",
            "input": json.dumps({"p": evil}),
        },
        {"kind": "tool_result", "id": "a", "text": evil, "error": True},
        {"kind": "text", "text": evil, "cut": True},
        {"kind": "cut"},
    ]
    db.execute(
        "UPDATE attempt SET transcript = ?, errors = '[]' WHERE run_id = ? AND n = 2",
        (json.dumps(transcript), run_id),
    )
    log_in(client, github)
    page = client.get(f"/run/{run_id}").text
    assert "<script>alert" not in page and "‮" not in page
    assert page.count("&lt;script&gt;alert(1)&lt;/script&gt;\\u{202e}") >= 4
    assert f'href="/run/{first}"' in page and f'href="/run/{last}"' in page
    assert 'href="#in-1"' in page and 'id="in-2"' in page and 'data-find="the input"' in page
    # A file keeps its lines; other sections wrap.
    assert '<pre id="in-2-text" class="code">' in page and '<pre id="in-1-text">' in page
    assert '<p class="header">===== triage:body =====</p>' in page
    assert '<span class="badge bad">error</span>' in page and "reached its size limit" in page
    assert (
        '<span class="badge bad">failed</span>' in page
        and '<span class="badge ok">ok</span>' in page
    )


def test_runs_page(client, github, db):
    seed_private(db)
    db.execute("UPDATE run SET error = ? WHERE id = 1", (f"{MARK}first line\nsecond line",))
    db.execute("UPDATE run SET status = 'running', finished_at = NULL WHERE id = 6")
    assert client.get("/runs").status_code == 404
    log_in(client, github, "mallory")
    assert client.get("/runs").status_code == 404
    log_in(client, github)
    page = client.get("/runs").text
    rows = re.findall(
        r'<tr role="row" data-state="(\w+)">\n<td role="cell" class="head">(.*?)</td>', page
    )
    # Newest first, each with its state and a link to its page.
    got = [(state, re.sub("<[^>]+>", "", link)) for state, link in rows]
    states = ["running", "failed", "failed", "ok", "ok", "failed"]
    assert got == [(state, f"run {6 - i}") for i, state in enumerate(states)]
    assert f"<summary>{MARK}first line</summary>" in page and "second line" in page
    assert f'href="/pr/{REPO}/1">{REPO}#1</a> <a class="pr-title"' in page
    assert "10 in<br>0 out" in page and "model, medium" in page


def test_maintainer_pr_page(client, github, db):
    seed_private(db)
    log_in(client, github)
    page = client.get(f"/pr/{REPO}/1").text
    heads = [h.strip() for h in re.findall(r"<h2>([^<]+)<", page)]
    assert heads == ["Reviewer", "Priority", "Runs"]
    parts = (
        r'<h2>(\w+)|<details class="block"(?: id="findings")?( open)?>\s*<summary>([A-Za-z ]+)'
        r'|<p class="(meta|summary)"'
    )
    mine = re.findall(parts, page)
    post(client, "/logout")
    public = re.findall(parts, client.get(f"/pr/{REPO}/1").text)
    # The public page has the same parts in the same order, less those of the maintainers.
    assert public == [x for x in mine if x[0] != "Runs" and not x[2].startswith("History")]
    assert 'id="findings"' in page
    assert [x[2].strip() for x in public if x[1]] == ["Automated review", "Related"]
    assert '<p class="summary">The summary</p>' in page
    assert "Finding title" in page and f"{MARK}error" in page
    assert 'href="/run/1"' in page and 'href="/run/2"' in page
    # The runs are rows that link to the run pages, with no output JSON.
    assert '"summary":' not in page and f"{MARK}raw" not in page


def test_assignment_changes(client, github, db):
    for n in (1, 2):
        add_pr(db, n)
        add_run(db, n)
    a = add_assignment(db, 1, "alice")
    human = add_assignment(db, 2, "Bob", "human")
    log_in(client, github, "Bob")
    token = csrf(client)
    queue = client.get("/queue").text
    assert "Assigned on GitHub" in queue and "data-act" not in queue
    db.execute("UPDATE assignment SET state = 'reviewed' WHERE id = ?", (a,))
    page = client.get(f"/pr/{REPO}/1").text
    assert f'data-act="/assignment/{a}/give-back"' in page and "/1/assign" not in page
    # app.js sends the select of the `.act` box of a button: the give back box has none.
    [box] = re.findall(r'<div class="act">(?:(?!</div>).)*give-back.*?</div>', page, re.S)
    assert "<select" not in box
    page = client.get(f"/pr/{REPO}/2").text
    assert "Assigned on GitHub" in page
    # Any maintainer may move any assignment; the audit row has the acting login.
    r = post(client, f"/assignment/{a}/move", {"reviewer": "bob"}, token)
    assert r.status_code == 200 and r.json() == {"ok": True}
    assert f"Reassign {REPO}#1 to" in client.get("/queue").text
    post(client, f"/assignment/{a}/move", {"reviewer": "dan"}, token)
    rows = db.execute("SELECT reviewer, source FROM assignment ORDER BY id").fetchall()
    assert [tuple(x) for x in rows] == [("dan", "dispatch"), ("Bob", "human"), ("alice", "co")]
    r = post(client, f"/assignment/{a}/give-back", {}, token)
    assert r.json() == {"ok": True}
    actors = db.execute("SELECT DISTINCT actor FROM audit WHERE kind = 'assignment'").fetchall()
    assert [x[0] for x in actors] == ["Bob"]
    audit = client.get("/audit").text
    assert (
        f'href="/pr/{REPO}/1">{REPO}#1</a> · {user("dan")} <span class="muted">(assignment {a})'
        in audit
    )
    # The PR has no open assignment: the page offers "Assign to", with the login first chosen.
    page = client.get(f"/pr/{REPO}/1").text
    assert f'data-act="/pr/{REPO}/1/assign"' in page and "<option selected>Bob</option>" in page
    r = post(client, f"/pr/{REPO}/1/assign", {"reviewer": "alice"}, token)
    new = r.json()["assignment"]
    assert db.execute("SELECT source FROM assignment WHERE id = ?", (new,)).fetchone()[0] == (
        "manual"
    )
    # Refusals are a 422 with the message.
    for path, body, message in [
        (f"/assignment/{human}/give-back", {}, "comes from a GitHub assignee"),
        (f"/assignment/{a}/move", {"reviewer": "Bob"}, f"assignment {a} is ended"),
        (f"/assignment/{new}/move", {"reviewer": "eve"}, "eve is not a reviewer"),
        ("/assignment/99/give-back", {}, "no assignment 99"),
        (f"/pr/{REPO}/1/assign", {"reviewer": "Bob"}, "active assignment of alice"),
    ]:
        r = post(client, path, body, token)
        assert r.status_code == 422 and message in r.json()["errors"]["assignment"], path
    # No CSRF token, no change.
    assert post(client, f"/assignment/{new}/give-back", {}, "wrong").status_code == 403
    assert db.execute("SELECT state FROM assignment WHERE id = ?", (new,)).fetchone()[0] == (
        "active"
    )


def test_maintainers_see_the_verdict_and_an_outdated_run(client, github, db):
    add_pr(db, 1, author="alice")
    add_run(db, 1, out=output(findings=[finding()]), head="old")
    log_in(client, github)
    page = client.get(f"/pr/{REPO}/1").text
    assert f'<span class="badge bad">Changes needed</span> {bars("high")}' in page
    assert '</svg></span> <span class="badge">Outdated</span> <code>old</code>' in page
    # The author of the PR is not in the list of reviewers.
    [options] = re.findall(r'<select aria-label="Reviewer">(.*?)</select>', page)
    assert "alice" not in options and "Bob" in options
    add_assignment(db, 1, "Bob")
    log_in(client, github, "Bob")
    assert '1 finding</a> <span class="badge">Outdated</span>' in client.get("/queue").text


def test_run_request(client, github, db):
    add_pr(db, 1, draft=1)
    add_pr(db, 2)
    add_run(db, 2)
    add_pr(db, 3)
    add_run(db, 3, status="running")
    add_pr(db, 4, state="closed")
    path = f"/pr/{REPO}/1/triage"
    assert post(client, path, token="").status_code == 404
    log_in(client, github, "Bob")
    token = csrf(client)
    page = client.get(f"/pr/{REPO}/1").text
    assert f'data-act="{path}"' in page and "Triage now" in page
    assert post(client, path, {}, "wrong").status_code == 403
    assert db.execute("SELECT count(*) FROM request").fetchone()[0] == 0
    # A draft and a classified PR take a request; it shows on the PR page and the list.
    for n in (1, 2):
        r = post(client, f"/pr/{REPO}/{n}/triage", {}, token)
        assert r.status_code == 200 and r.json() == {"ok": True}
    rows = db.execute("SELECT repo, number, actor, at FROM request ORDER BY number").fetchall()
    assert [tuple(x) for x in rows] == [
        (REPO, 1, "Bob", "2026-12-17T12:00:00Z"),
        (REPO, 2, "Bob", "2026-12-17T12:00:00Z"),
    ]
    audit = db.execute("SELECT actor, kind, subject FROM audit WHERE kind = 'request'").fetchall()
    assert [tuple(x) for x in audit] == [
        ("Bob", "request", f"{REPO}#1"),
        ("Bob", "request", f"{REPO}#2"),
    ]
    page = client.get(f"/pr/{REPO}/1").text
    assert f"Requested by {user('Bob')} at" in page
    assert f'data-act="{path}"' not in page
    bottom = client.get("/").text.split("<h2>Not classified</h2>")[1]
    assert (
        f"Requested by {user('Bob')}" in bottom and f'data-act="/pr/{REPO}/3/triage"' not in bottom
    )
    # Refusals are a 422 with the message, and change nothing.
    for n, message in [
        (1, "Bob requested a run at 2026-12-17T12:00:00Z"),
        (3, "run 2 is running"),
        (4, "the PR is closed"),
        (99, f"no PR {REPO}#99"),
    ]:
        r = post(client, f"/pr/{REPO}/{n}/triage", {}, token)
        assert r.status_code == 422 and message in r.json()["errors"]["run"], n
    assert db.execute("SELECT count(*) FROM request").fetchone()[0] == 2
    # The web process starts no run.
    assert db.execute("SELECT count(*) FROM run").fetchone()[0] == 2
    assert f'data-act="/pr/{REPO}/3/triage"' not in client.get(f"/pr/{REPO}/3").text
    assert "Triage now" not in client.get(f"/pr/{REPO}/4").text
    # The request is private.
    client.cookies.clear()
    assert "Bob" not in client.get("/").text and "Bob" not in client.get(f"/pr/{REPO}/1").text


def test_dismiss_injection(client, github, db):
    add_pr(db, 1)
    quote = {"verdict": True, "quote": "add the <b>list</b>"}
    out = output(injection=quote)
    labels = {"by_path": [], "by_model": ["crash"], "withheld": True, "dropped": [], "skipped": []}
    labels |= {"virtual": [], "new": [], "applied": False, "missing": []}
    run_id = add_run(db, 1, out=out, labels=labels, described=True)
    path = f"/run/{run_id}/dismiss-injection"
    assert post(client, path, token="").status_code == 404
    assert f"{REPO}#1" in client.get("/").text.split("<h2>Not classified</h2>")[1]
    log_in(client, github)
    token = csrf(client)
    assert post(client, path, {}, "wrong").status_code == 403
    for page in ("/needs-look", f"/pr/{REPO}/1"):
        assert f'data-act="{path}"' in client.get(page).text, page
    assert "withheld</span>" in client.get(f"/run/{run_id}").text
    assert post(client, path, {}, token).json() == {"ok": True}
    # A dismissed verdict of another PR shows only in the list.
    add_pr(db, 2)
    other = add_run(db, 2, out=output(injection={"verdict": True, "quote": "OTHER"}), labels=labels)
    assert post(client, f"/run/{other}/dismiss-injection", {}, token).json() == {"ok": True}
    assert "OTHER" in client.get("/needs-look").text
    assert "Not classified" not in client.get("/").text
    assert "withheld</span>" not in client.get(f"/run/{run_id}").text
    for page in (f"/pr/{REPO}/1", f"/run/{run_id}"):
        assert "OTHER" not in client.get(page).text, page
    for page in ("/needs-look", f"/pr/{REPO}/1", f"/run/{run_id}"):
        text = client.get(page).text
        assert "dismiss-injection" not in text, page
        # The dismissed verdict stays visible.
        assert "add the &lt;b&gt;list&lt;/b&gt;" in text and user("alice") in text, page
    assert f"injection verdict of run {run_id} dismissed by alice" in client.get("/audit").text
    r = post(client, path, {}, token)
    assert r.status_code == 422 and "has no injection verdict" in r.text
    # The PR is public again, with no trace of the verdict.
    client.cookies.clear()
    page = client.get(f"/pr/{REPO}/1").text
    assert "summary" in page and "njection" not in page and "add the" not in page


def test_lines_by_class(client, github, db):
    # A PR with no facts read since the columns came has only the source lines.
    add_pr(db, 1, size=7, size_test=20, size_generated=300)
    add_pr(db, 2, size=8)
    for n in (1, 2):
        add_run(db, n)
    assert "7 source, 20 test, 300 generated lines" in client.get(f"/pr/{REPO}/1").text
    assert "· 8 source lines" in client.get(f"/pr/{REPO}/2").text
    cells = re.findall(
        r'data-label="(Source|Test|Generated)" class="num">(\d*)<', client.get("/").text
    )
    assert sorted(cells) == sorted(
        [("Source", "7"), ("Test", "20"), ("Generated", "300")]
        + [("Source", "8"), ("Test", ""), ("Generated", "")]
    )


def test_label_table_matches_github_labels_as_label_key():
    run = {"id": 1, "labels": json.dumps({"by_path": ["area: Core"]}), "output": "{}"}
    got = views.run_labels(run, [{"name": "area:  core", "by": "x", "human": True}])
    [row] = got["labels"]
    assert row["label"] == "area: Core" and row["human"] is True


def test_status_shows_the_storage(client, github, db, cfg):
    for path, size in [("git/a.git/objects/x", 3_000_000), ("docs/wgsl/y", 5_000)]:
        file = cfg.var / path
        file.parent.mkdir(parents=True)
        file.write_bytes(b"x" * size)
    log_in(client, github)
    page = client.get("/status").text
    assert "<b>3.0 MB</b><span>Git mirrors</span>" in page
    assert "<b>5.0 kB</b><span>docs</span>" in page
    assert views.storage(cfg)["database"] >= store.path(cfg).stat().st_size > 0


def test_only_users_have_an_avatar(client, github, db):
    log_in(client, github)
    page = client.get("/audit").text
    assert user("alice") in page and 'data-label="Actor">config<' in page
    macro = client.app.app.state.templates.get_template("macros.html.jinja").module.user
    assert 'src="https://avatars.githubusercontent.com/a%22%3Eb?s=64"' in macro('a">b')
    assert macro(None) == "" and macro("renovate", "bot") == "renovate"


def test_claude_subscription(client, github, db):
    log_in(client, github)
    body = client.get("/status").text
    assert "Not available: <code>poll</code> and the daemon read it with the CodexBar CLI" in body
    assert 'href="/status#subscription"' not in body
    window = {"label": "<b>Fable</b>", "used_percent": 39, "window_minutes": 10080}
    window |= {"resets_at": None, "pace_stage": "behind", "pace_summary": "Lasts until reset"}
    add_usage(db)
    db.execute(
        "UPDATE usage SET data = json_set(data, '$.windows[2]', json(?))", (json.dumps(window),)
    )
    body = client.get("/status").text
    assert "Claude Enterprise · read <time" in body and "10 min ago</time>" in body
    assert "stale" not in body
    assert "<b>74.5%</b><span>Weekly (7 days)</span>" in body
    assert "<span>Session (5 h)</span>" in body
    assert '<rect class="fill" width="74.5" height="10"/>' in body
    assert 'Resets <time datetime="2026-12-20T08:50:00Z">' in body
    assert "&lt;b&gt;Fable&lt;/b&gt;" in body and "<span>Lasts until reset</span>" in body
    assert "Extra use: 12.5 of 500 USD (Monthly cap)" in body
    header = '<a class="usage" href="/status#subscription" title="Claude subscription">'
    assert header + "Session 7% · Weekly 74.5%</a>" in client.get("/runs").text
    add_usage(db, read_at="2026-12-17T11:00:00Z")
    body = client.get("/status").text
    assert '1 h ago</time> <span class="badge warn">stale</span>' in body
    assert "Weekly 74.5% (stale)</a>" in body
    assert "Limiter off: the usage reading is stale." in body
    log_in(client, github, "mallory")
    assert "Session 7%" not in client.get("/").text


def add_daemon(db, at, step="sleep", due=None, failed="[]"):
    db.execute(
        "INSERT OR REPLACE INTO daemon (id, started_at, at, step, due, failed, docs_at)"
        " VALUES (1, '2026-12-17T08:00:00Z', ?, ?, ?, ?, '2026-12-17T08:00:00Z')",
        (at, step, due, failed),
    )


def test_daemon_status(client, github, db):
    log_in(client, github)
    warning = '<a class="usage held" href="/status#daemon">Daemon {}</a>'
    assert warning.format("not started") in client.get("/").text
    # The time is 12:00. A check-in is overdue 2 minutes after it was due.
    for row, status in [
        (("2026-12-17T11:55:00Z", "sleep", "2026-12-17T12:05:00Z"), "Sleeping"),
        (("2026-12-17T11:50:00Z", "runs", "2026-12-17T12:50:00Z"), "Working"),
        (("2026-12-17T11:48:00Z", "sleep", "2026-12-17T11:58:00Z"), "Sleeping"),
        (("2026-12-17T11:47:59Z", "sleep", "2026-12-17T11:57:59Z"), "Overdue"),
        (("2026-12-17T11:00:00Z", "stopped", None), "Stopped"),
    ]:
        add_daemon(db, *row)
        assert views.daemon_status(db, store.now())["status"] == status, row
        shown = warning.format(status.lower()) in client.get("/").text
        assert shown == (status in ("Overdue", "Stopped")), row
    post(client, "/logout")
    assert "aemon" not in client.get("/").text


def test_daemon_jobs(client, github, db, cfg):
    log_in(client, github)
    # The row of a repository that is not in the config does not count.
    for repo, at in (
        (cfg.repos[0].slug, "11:54:00"),
        ("o/x", "01:00:00"),
    ):
        db.execute("INSERT INTO refresh (repo, at) VALUES (?, ?)", (repo, f"2026-12-17T{at}Z"))
    add_pr(db, 1)

    def jobs():
        now = store.now()
        status, system = views.daemon_status(db, now), views.system(db, cfg, now)
        found = views.daemon_jobs(db, cfg, status, system, views.boards(db, cfg, now), now)
        return {j["step"]: (j["last"], j["next"]) for j in found}

    loop = "2026-12-17T12:05:00Z"
    add_daemon(db, "2026-12-17T11:55:00Z", due=loop, failed='["runs"]')
    # The scheduled dispatches of today are due, and the docs are due 24 hours after the last time.
    assert jobs() == {
        "PRs": ("2026-12-17T11:54:00Z", loop),
        "runs": (None, loop),
        "dispatches": (None, loop),
        "docs": ("2026-12-17T08:00:00Z", "2026-12-18T08:00:00Z"),
    }
    page = client.get("/status").text
    assert 'Daemon <span class="badge ok">Sleeping</span>' in page
    assert 'Model runs <span class="badge bad">failed</span>' in page
    assert ">in 5 min</time>" in page and "1 due" in page
    # The next loop has no time while the daemon works.
    add_daemon(db, "2026-12-17T11:55:00Z", "runs", "2026-12-17T12:55:00Z")
    assert jobs()["PRs"][1] is None and jobs()["runs"][1] is None
    assert '<span class="badge info">now</span>' in client.get("/status").text
    # A limit holds the runs until its reset.
    add_daemon(db, "2026-12-17T11:55:00Z", due=loop)
    window = {"key": "primary", "label": "Session", "used_percent": 99, "window_minutes": 300}
    window |= {"resets_at": "2026-12-17T15:00:00Z", "pace_stage": None, "pace_summary": None}
    add_usage(db, windows=[window])
    assert jobs()["runs"][1] == jobs()["dispatches"][1] == "2026-12-17T15:00:00Z"
    # The dispatches wait for the first runs only.
    add_run(db, 1)
    assert jobs()["runs"][1] is None and jobs()["dispatches"][1] == loop
    # A daemon that does not run has no next times.
    for row in (
        ("2026-12-17T09:00:00Z", "stopped"),
        ("2026-12-17T09:00:00Z", "runs", "2026-12-17T10:00:00Z"),
    ):
        add_daemon(db, *row)
        assert [at for _, at in jobs().values()] == [None] * 4


def test_due_runs(client, github, db, cfg):
    def counts():
        system = views.system(db, cfg, store.now())
        return system["waiting"]["first"], system["due"]

    add_pr(db, 1)
    add_pr(db, 2)
    add_run(db, 2)
    assert counts() == (1, 1)
    # A request counts once, and not while its run goes.
    for n in (1, 2):
        db.execute("INSERT INTO request VALUES (?, ?, 'alice', '2026-12-17T11:00:00Z')", (REPO, n))
    assert counts() == (1, 2)
    db.execute("UPDATE run SET status = 'running' WHERE number = 2")
    assert counts() == (1, 1)


def test_usage_limits_show_why_runs_are_held(client, github, db):
    log_in(client, github)
    assert "Limiter off: no usage reading." in client.get("/status").text
    add_usage(db)
    body = client.get("/status").text
    assert "Runs held" not in body and "Limiter off" not in body
    assigner.set_settings(db, {"max_session_percent": 7}, "alice")
    window = {"key": None, "label": "Fable only", "used_percent": 100, "resets_at": None}
    db.execute(
        "UPDATE usage SET data = json_set(data, '$.windows[2]', json(?))", (json.dumps(window),)
    )
    body = client.get("/status").text
    held = (
        '<p><span class="badge bad">Runs held</span> Session is at 7%, at or over its limit of 7%;'
    )
    assert held + ' it resets <time datetime="2026-12-20T08:50:00Z">' in body
    assert "Fable only is at" not in body
    header = '<a class="usage held" href="/status#subscription" title="Claude subscription">'
    until = '<time datetime="2026-12-20T08:50:00Z">2026-12-20 08:50 UTC</time>'
    assert header + f"Session 7% · Weekly 74.5% · runs held until {until}</a>" in body
    # A window with no label has a fixed name.
    db.execute("UPDATE usage SET data = json_set(data, '$.windows[1].label', json('null'))")
    assert "Session 7% · Unnamed window 74.5%" in client.get("/status").text
    # A past reset time does not hold the runs.
    db.execute(
        "UPDATE usage SET data = json_set(data, '$.windows[0].resets_at', ?)",
        (store.ts(datetime(2026, 12, 17, 11, tzinfo=UTC)),),
    )
    assert "Runs held" not in client.get("/status").text


def test_board_marks_an_assignment_that_waits(client, github, db):
    for n in (1, 2):
        add_pr(db, n)
    add_assignment(db, 1, "dan")
    add_assignment(db, 2, "alice")
    log_in(client, github, "alice")
    page = client.get("/queues").text
    assert page.count('class="slot waits"') == 1 and ", no co-reviewer yet" in page
    assert "no co-reviewer yet" in client.get(f"/pr/{REPO}/1").text
    assert "no co-reviewer yet" not in client.get(f"/pr/{REPO}/2").text


def test_give_to_someone_else_and_clear_the_block(client, github, db):
    add_pr(db, 1)
    add_run(db, 1)
    a = add_assignment(db, 1, "alice")
    log_in(client, github, "Bob")
    token = csrf(client)
    page = client.get(f"/pr/{REPO}/1").text
    assert f'data-act="/assignment/{a}/give-to-someone-else"' in page
    assert post(client, f"/assignment/{a}/give-to-someone-else", {}, token).json() == {"ok": True}
    page = client.get(f"/pr/{REPO}/1").text
    assert f'{user("alice")}</b> <span class="badge bad">Blocked</span>' in page
    assert f'data-act="/pr/{REPO}/1/unblock/alice"' in page
    assert post(client, f"/pr/{REPO}/1/unblock/alice", {}, token).json() == {"ok": True}
    assert "Blocked</span>" not in client.get(f"/pr/{REPO}/1").text
    r = post(client, f"/pr/{REPO}/1/unblock/alice", {}, token)
    assert r.status_code == 422 and "alice is not blocked" in r.text
