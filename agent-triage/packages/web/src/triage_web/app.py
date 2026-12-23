"""The web UI: the app factory, the route table with the access of each route, and `main`.

The process starts no model run: it can only write a `request` row, which the daemon reads. Its
network calls are the two OAuth calls and the PR facts refresh, with a token that can only read.
"""

import argparse
import ipaddress
import json
import logging
import os
import re
import secrets
import sqlite3
import unicodedata
import zoneinfo
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import httpx
import jinja2
import uvicorn
from markupsafe import Markup
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException
from starlette.middleware import Middleware
from starlette.middleware.sessions import SessionMiddleware
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

import triage_assigner as assigner
from triage_core import config, store
from triage_core.config import Config
from triage_overseer import facts, github, github_app

from . import auth, views
from .limits import Window

log = logging.getLogger(__name__)

HERE = Path(__file__).parent
HEADERS = [
    (
        b"content-security-policy",
        b"default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'"
        b" https://avatars.githubusercontent.com;"
        b" connect-src 'self'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'",
    ),
    (b"x-content-type-options", b"nosniff"),
    (b"referrer-policy", b"same-origin"),
]
OAUTH_PATHS = ("/login", "/auth/callback")
MAX_BODY_BYTES = 16 * 1024
# Path ids above this get 404. It is a round number below 2^63 - 1, the largest SQLite integer.
MAX_ID = 10**18 - 1
# Unicode categories that `plain` shows as escapes: controls, format (such as bidi controls),
# private use, surrogates, and line and paragraph separators.
HIDDEN = {"Cc", "Cf", "Co", "Cs", "Zl", "Zp"}
# A setting value of the form: at most 9 digits before and after the point.
NUMBER = re.compile(r"[0-9]{1,9}(\.[0-9]{1,9})?")
NOT_NUMBER = "The value must be a number such as 3 or 0.5"

# The access of a route. Names, not strings, in `ROUTES`: a typo fails at import, not open.
ALL = "all"
MAINTAINER = "maintainer"


@dataclass
class Page:
    """One request after `guard`: the database, the user and the body of a POST."""

    request: Request
    db: sqlite3.Connection
    cfg: Config
    login: str | None
    """The GitHub login of the session."""
    maintainer: str | None
    """The login as `[[reviewer]]` spells it, if the user is a maintainer."""
    body: dict[str, str]

    def render(self, template: str, status: int = 200, **data) -> HTMLResponse:
        if self.maintainer:
            row = assigner.reviewer(self.db, self.cfg, self.maintainer)
            zone, data["theme"] = row["timezone"], row["theme"]
            now = store.now()
            data["subscription"] = views.subscription(self.db, now)
            data["daemon"] = views.daemon_status(self.db, now)
            data["look"] = len(assigner.needs_look(self.db, self.cfg, now))
            data["can_refresh"] = self.request.app.state.github is not None
        else:
            zone = "UTC"
        return render(
            self.request, template, status, self.login, self.maintainer, zone=zone, **data
        )

    def error(self, status: int, message: str) -> HTMLResponse:
        return self.render("error.html.jinja", status, code=status, message=message)


def render(
    request: Request,
    template: str,
    status: int,
    login: str | None,
    maintainer: str | None,
    zone: str = "UTC",
    **data,
) -> HTMLResponse:
    """A page. `zone` is the time zone of the times on it."""
    state = request.app.state
    html = state.templates.get_template(template).render(
        zone=zone,
        login=login,
        maintainer=maintainer,
        csrf=request.session.get("csrf", ""),
        dev_login=state.dev_login,
        public=request.session.get("public"),
        path=request.url.path,
        **data,
    )
    return HTMLResponse(html, status_code=status, headers={"Cache-Control": "no-store"})


def answer(errors: dict, **data) -> JSONResponse:
    """The answer of a POST: 422 with the error of each field, else `ok` and `data`."""
    if errors:
        return JSONResponse({"errors": views.field_errors(errors)}, status_code=422)
    return JSONResponse({"ok": True} | data)


def error(
    request: Request,
    status: int,
    message: str,
    login: str | None = None,
    maintainer: str | None = None,
) -> HTMLResponse:
    """The error page. `message` is a fixed text, never data."""
    return render(
        request, "error.html.jinja", status, login, maintainer, code=status, message=message
    )


def plain(value):
    """The `finalize` of the templates: show hidden characters as `\\u{...}` text.

    Autoescape then escapes the result.
    """
    if value is None:
        return ""
    if isinstance(value, Markup):
        return value
    return "".join(
        f"\\u{{{ord(c):04x}}}" if c not in "\n\t" and unicodedata.category(c) in HIDDEN else c
        for c in str(value)
    )


def as_json(value, **options) -> str:
    """JSON text or a value as JSON, with the `json.dumps` options. Text that is not JSON stays as
    it is.
    """
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return value
    return json.dumps(value, ensure_ascii=False, **options)


def fields(value) -> str:
    """JSON text, or a dict or list, as plain text: an object as a `key: value` line for each key,
    a whole number with no `.0`, text with no quotes. Text that is not JSON stays as it is.
    """
    if not isinstance(value, dict | list):
        try:
            value = json.loads(value)
        except (TypeError, ValueError):
            return value

    def one(v) -> str:
        if isinstance(v, float) and v.is_integer():
            return str(int(v))
        return v if isinstance(v, str) else as_json(v, separators=(", ", ": "))

    if isinstance(value, dict):
        return "\n".join(f"{k}: {one(v)}" for k, v in value.items())
    return one(value)


def duration(value) -> str:
    """Seconds as `12.3 s`, `4 min 12 s` or `1 h 3 min`; nothing for None."""
    if value is None:
        return ""
    value = round(value, 1)
    if value < 60:
        return f"{value:.1f} s"
    minutes, rest = divmod(round(value), 60)
    if minutes < 60:
        return f"{minutes} min {rest} s"
    return f"{minutes // 60} h {minutes % 60} min"


def days(value) -> str:
    """Days as `less than 1 min`, `4 min` under 1 hour, `5 h` under 2 days, else as `3 days`;
    nothing for None. The value is rounded to the unit before the unit is chosen.
    """
    if value is None:
        return ""
    minutes, hours = round(value * 1440), round(value * 24)
    if minutes < 1:
        return "less than 1 min"
    if minutes < 60:
        return f"{minutes} min"
    if hours < 48:
        return f"{hours} h"
    return f"{round(value)} days"


def age(value) -> str:
    """The `days` from a time of the form of `store.ts` to now, at least 0; nothing for None."""
    if value is None:
        return ""
    return days(max(0, (store.now() - store.parse(value)).total_seconds() / 86400))


def until(value) -> str:
    """The `days` from now to a time of the form of `store.ts`, as `in 5 min`, or `now`."""
    left = (store.parse(value) - store.now()).total_seconds() / 86400
    return f"in {days(left)}" if left > 0 else "now"


def number(value) -> str:
    return f"{value:.4g}" if isinstance(value, int | float) else ""


def short(value: float) -> str:
    """A weight or a factor with 2 digits, and with each digit before the point."""
    return f"{value:.2g}" if value < 10 else f"{value:.0f}"


@jinja2.pass_context
def when(context, value, zone: str | None = None, short: bool = False):
    """A time, or a text of the form of `store.ts`, as `YYYY-MM-DD HH:MM` and the zone abbreviation.
    Other text stays as it is.

    With `zone`, the result is plain text in that zone; `short` gives the weekday instead of the
    date. With no `zone`, it is a `<time>` element whose text is in the time zone of the page,
    and `app.js` shows it in the time zone of the browser.
    """
    if not isinstance(value, datetime):
        try:
            value = store.parse(value)
        except (TypeError, ValueError):
            return "" if value is None else str(value)
    local = value.astimezone(zoneinfo.ZoneInfo(zone or context["zone"]))
    text = local.strftime("%a %H:%M %Z" if short else "%Y-%m-%d %H:%M %Z")
    if zone:
        return text
    # `format` escapes each part: a time in a fixed format and a zone abbreviation.
    return Markup('<time datetime="{}">{}</time>').format(store.ts(value), text)


def templates() -> jinja2.Environment:
    """The template environment. Autoescape is on for every template."""
    env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(HERE / "templates"),
        autoescape=True,
        finalize=plain,
    )
    env.filters["pretty"] = lambda value: as_json(value, indent=2)
    env.filters["compact"] = lambda value: as_json(value, separators=(", ", ": "))
    env.filters["fields"] = fields
    env.filters["num"] = number
    env.filters["short"] = short
    env.filters["when"] = when
    env.globals["github_url"] = views.github_url
    env.globals["tiles"] = views.tiles
    env.globals["audit_columns"] = views.audit_columns
    env.filters["duration"] = duration
    env.filters["days"] = days
    env.filters["age"] = age
    env.filters["until"] = until
    env.globals["label_key"] = config.label_key
    env.globals["plural"] = views.plural
    return env


def client_key(host: str) -> str:
    """The rate-limit key of a client address: the address, or its /64 prefix for IPv6."""
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return host
    if address.version == 6 and address.ipv4_mapped is None:
        return str(ipaddress.ip_network(f"{address}/64", strict=False))
    return host


async def read_body(request: Request) -> dict[str, str] | None:
    """The JSON object of the body, or None if it is not an object of text values.

    The `application/json` type also needs a CORS preflight, so no other site can send it.
    """
    kind = request.headers.get("content-type", "").split(";")[0].strip()
    if kind != "application/json":
        return None
    body = b""
    async for chunk in request.stream():
        body += chunk
        if len(body) > MAX_BODY_BYTES:
            return None
    try:
        data = json.loads(body)
    except (ValueError, RecursionError):
        return None
    if not isinstance(data, dict) or not all(isinstance(v, str) for v in data.values()):
        return None
    return data


def identify(request: Request) -> tuple[str | None, str | None]:
    """The login and the maintainer login of `request`, both None in the public view.

    A maintainer has the account ID of a `[[reviewer]]`: another user can take an old login.
    """
    state = request.app.state
    if state.dev_login:
        request.session.setdefault("csrf", secrets.token_urlsafe(32))
        login = maintainer = state.dev_login
    else:
        login, user_id = auth.session_user(request.session, state.cfg.web.session_hours)
        maintainer = next((r.login for r in state.cfg.reviewers if r.id == user_id), None)
    if request.session.get("public"):
        return None, None
    return login, maintainer


def guard(handler, who: str):
    """The endpoint of a route: rate limits, the access `who`, the CSRF check, the database.

    A user that is not a maintainer gets 404 for a maintainer route.
    """

    async def endpoint(request: Request) -> Response:
        state = request.app.state
        # uvicorn takes the client from `X-Forwarded-For` only if the peer is 127.0.0.1 (see
        # `main`), so a reverse proxy on the host must set that header.
        ip = client_key(request.client.host) if request.client else "unknown"
        login, maintainer = identify(request)
        if request.url.path in OAUTH_PATHS:
            allowed = state.login_limit.hit(ip)
        else:
            allowed = maintainer is not None or state.public_limit.hit(ip)
        if not allowed:
            return error(request, 429, "Too many requests.", login, maintainer)
        if who == MAINTAINER and maintainer is None:
            return error(request, 404, "Not found.", login, maintainer)
        if any(isinstance(v, int) and v > MAX_ID for v in request.path_params.values()):
            return error(request, 404, "Not found.", login, maintainer)
        body = {}
        if request.method == "POST":
            token = request.headers.get("x-csrf-token")
            body = await read_body(request) if auth.csrf_ok(request.session, token) else None
            if body is None:
                return JSONResponse({"errors": {"request": "Load the page again."}}, 403)

        def call() -> Response:
            db = store.connect(state.db_path)
            try:
                return handler(Page(request, db, state.cfg, login, maintainer, body))
            finally:
                db.close()

        response = await run_in_threadpool(call)
        response.headers["Cache-Control"] = "no-store"
        return response

    return endpoint


def index(page: Page) -> Response:
    settings = assigner.settings(page.db)
    now = store.now()
    prs, others = views.index(page.db, page.cfg, settings, now)
    colors = views.label_colors(page.db)
    reasons, requests = {}, {}
    if page.maintainer:
        requests = store.requests(page.db)
        for v in others:
            pr = views.find_pr(page.db, v["repo"], v["number"])
            reasons[v["repo"], v["number"]] = views.not_classified(page.db, page.cfg, pr, now)
    return page.render(
        "index.html.jinja",
        prs=prs,
        categories=list(views.CATEGORIES.values()),
        others=others,
        reasons=reasons,
        requests=requests,
        fresh=views.freshness(page.db, page.cfg, now),
        colors=colors,
        shares=views.shares(settings),
    )


def pr(page: Page) -> Response:
    p = page.request.path_params
    row = views.find_pr(page.db, f"{p['owner']}/{p['name']}", p["number"])
    if row is None or row["repo"] not in {r.slug for r in page.cfg.repos}:
        return page.error(404, "Not found.")
    now = store.now()
    settings = assigner.settings(page.db)
    run = store.classification(page.db, row["repo"], row["number"])
    entry = views.weigh(page.db, page.cfg, row, run, settings, now)
    public = views.public_pr(row, run, entry, page.cfg, views.review(page.db, page.cfg, row))
    if text := public.get("text"):
        text["related"] = views.linked(page.db, page.cfg, text["related"])
    private = None
    if page.maintainer:
        private = views.pr_private(page.db, page.cfg, row, run, entry, now)
    colors = views.label_colors(page.db).get(row["repo"], {})
    return page.render(
        "pr.html.jinja",
        pr=public,
        private=private,
        fresh=next(f for f in views.freshness(page.db, page.cfg, now) if f["repo"] == row["repo"]),
        settings=settings,
        colors=colors,
        logins=logins(page.cfg),
    )


def run(page: Page) -> Response:
    data = views.run_page(page.db, page.cfg, page.request.path_params["id"])
    if data is None:
        return page.error(404, "Not found.")
    colors = views.label_colors(page.db).get(data["run"]["repo"], {})
    return page.render("run.html.jinja", colors=colors, **data)


def queue(page: Page) -> Response:
    me = assigner.reviewer(page.db, page.cfg, page.maintainer)
    hour = int(assigner.settings(page.db)["dispatch_hour"])
    board = views.board(page.db, me, store.now(), hour)
    fresh = views.freshness(page.db, page.cfg, store.now())
    return page.render("queue.html.jinja", me=board, logins=logins(page.cfg), fresh=fresh)


def logins(cfg: Config) -> list[str]:
    """The logins of `[[reviewer]]`, the choices of a move or an assign."""
    return [r.login for r in cfg.reviewers]


def give_back(block: bool):
    """Handle a give back of the assignment of the path; with `block`, a give to someone else."""

    def handler(page: Page) -> Response:
        try:
            assigner.give_back(
                page.db, page.request.path_params["id"], page.maintainer, store.now(), block=block
            )
        except ValueError as e:
            return answer({"assignment": str(e)})
        return answer({})

    return handler


def unblock(page: Page) -> Response:
    """End the block of the reviewer of the path from the PR of the path."""
    p = page.request.path_params
    try:
        assigner.unblock(
            page.db,
            f"{p['owner']}/{p['name']}",
            p["number"],
            p["login"],
            page.maintainer,
            store.now(),
        )
    except ValueError as e:
        return answer({"assignment": str(e)})
    return answer({})


def move(page: Page) -> Response:
    """Move an assignment to the reviewer of the body."""
    to = page.body.get("reviewer", "")
    try:
        assigner.move(
            page.db, page.cfg, page.request.path_params["id"], to, page.maintainer, store.now()
        )
    except ValueError as e:
        return answer({"assignment": str(e)})
    return answer({})


def assign(page: Page) -> Response:
    """Assign the PR to the reviewer of the body. The answer has the id of the assignment."""
    p = page.request.path_params
    repo, to = f"{p['owner']}/{p['name']}", page.body.get("reviewer", "")
    try:
        new_id = assigner.assign(
            page.db, page.cfg, repo, p["number"], to, page.maintainer, store.now()
        )
    except ValueError as e:
        return answer({"assignment": str(e)})
    return answer({}, assignment=new_id)


def request_run(page: Page) -> Response:
    """Ask the daemon for a `manual` run of the PR. This process starts no run."""
    p = page.request.path_params
    repo = f"{p['owner']}/{p['name']}"
    try:
        assigner.request_run(page.db, page.cfg, repo, p["number"], page.maintainer, store.now())
    except ValueError as e:
        return answer({"run": str(e)})
    return answer({})


def dismiss_injection(page: Page) -> Response:
    """Dismiss the injection verdict of the run of the path."""
    run_id = page.request.path_params["id"]
    try:
        assigner.dismiss_injection(page.db, run_id, page.maintainer, store.now())
    except ValueError as e:
        return answer({"run": str(e)})
    return answer({})


def dispatch_button(kind: str):
    """The handler of a dispatch button: a dispatch of `kind` for the logged-in maintainer only. The
    answer has the id of the dispatch and its picks.
    """

    def handler(page: Page) -> Response:
        return _dispatch(page, page.maintainer, kind)

    return handler


def fill_for(page: Page) -> Response:
    """A `fill` dispatch for the reviewer of the path, by the logged-in maintainer. A paused
    reviewer gets none.
    """
    try:
        login = assigner.reviewer(page.db, page.cfg, page.request.path_params["login"])
    except ValueError as e:
        return answer({"dispatch": str(e)})
    if login["paused"]:
        return answer({"dispatch": f"{login['login']} is paused"})
    return _dispatch(page, login["login"], "fill")


def fill_all(page: Page) -> Response:
    """The assigner sync, then a `fill` dispatch for each reviewer that is not paused, in the
    `dispatch_order`. The answer has each dispatch with its reviewer and picks.
    """
    assigner.sync(page.db, page.cfg, store.now())
    logins = [r["login"] for r in assigner.dispatch_order(page.db, page.cfg) if not r["paused"]]
    out = []
    for login in logins:
        dispatch_id = assigner.dispatch(
            page.db, page.cfg, login, "fill", page.maintainer, store.now()
        )
        row = page.db.execute("SELECT picks FROM dispatch WHERE id = ?", (dispatch_id,)).fetchone()
        out.append({"dispatch": dispatch_id, "reviewer": login, "picks": json.loads(row["picks"])})
    return answer({}, dispatches=out)


def clear_all(page: Page) -> Response:
    """End all assignments except the `human` ones, by the logged-in maintainer."""
    return answer({}, cleared=assigner.clear(page.db, page.maintainer, store.now()))


def reviewers_post(page: Page) -> Response:
    """Save the fields of the body, which maps `login.field` to a value. A field that is not valid
    does not stop the others.
    """
    errors = {}
    for key, value in page.body.items():
        login, _, field = key.rpartition(".")
        if field not in REVIEWER_FIELDS:
            errors[key] = f"{field} is not a field"
        elif found := views.field_errors(save_reviewer(page, login, {field: value})):
            [errors[key]] = found.values()
    return answer(errors)


# The fields of a reviewer that each maintainer can change.
REVIEWER_FIELDS = ("queue_limit", "timezone", "schedule", "paused")


def save_reviewer(page: Page, login: str, body: dict[str, str]) -> dict[str, str]:
    """Change the fields of a reviewer to the texts of `body`, or none if one is not valid. Return
    the error of each field.
    """
    body, errors = dict(body), {}
    if "queue_limit" in body and not NUMBER.fullmatch(body["queue_limit"]):
        errors["queue_limit"] = NOT_NUMBER
    elif "queue_limit" in body:
        try:
            body["queue_limit"] = assigner.check_setting("queue_limit", body["queue_limit"])
        except ValueError as e:
            errors["queue_limit"] = str(e)
    if "timezone" in body and body["timezone"] not in zoneinfo.available_timezones():
        errors["timezone"] = f"{body['timezone']} is not an IANA time zone"
    if body.get("paused", "0") not in ("0", "1"):
        errors["paused"] = "paused must be 0 or 1"
    if body.get("theme", "system") not in assigner.THEMES:
        errors["theme"] = "theme must be system, light or dark"
    if body.get("schedule", "daily") not in assigner.SCHEDULES:
        errors["schedule"] = f"schedule must be one of {', '.join(assigner.SCHEDULES)}"
    if errors:
        return errors
    if "paused" in body:
        body["paused"] = body["paused"] == "1"
    try:
        assigner.set_reviewer(page.db, page.cfg, login, actor=page.maintainer, **body)
    except ValueError as e:
        errors["form"] = str(e)
    return errors


def refresh(page: Page) -> Response:
    """Read the PR facts from GitHub, then sync the assignments with them."""
    client = page.request.app.state.github
    if client is None:
        return answer({"refresh": "no GitHub App"})
    try:
        facts.refresh(page.db, page.cfg, client, store.now())
    except (facts.Outage, github.GraphQLError, github_app.AppError, httpx.HTTPError) as e:
        log.warning("the refresh failed: %r", e)
        return answer({"refresh": "GitHub could not be read"})
    assigner.sync(page.db, page.cfg, store.now())
    return answer({})


def _dispatch(page: Page, login: str, kind: str) -> Response:
    """Run a dispatch of `kind` for `login`. The answer has its id and picks."""
    try:
        dispatch_id = assigner.dispatch(
            page.db, page.cfg, login, kind, page.maintainer, store.now()
        )
    except ValueError as e:
        return answer({"dispatch": str(e)})
    row = page.db.execute("SELECT picks FROM dispatch WHERE id = ?", (dispatch_id,)).fetchone()
    return answer({}, dispatch=dispatch_id, picks=json.loads(row["picks"]))


def queues(page: Page) -> Response:
    return page.render(
        "queues.html.jinja",
        reviewers=views.boards(page.db, page.cfg, store.now()),
        limit=assigner.limit("queue_limit"),
        timezones=views.timezones(),
        schedules=views.SCHEDULE_NAMES,
    )


def status(page: Page) -> Response:
    now = store.now()
    boards = views.boards(page.db, page.cfg, now)
    system = views.system(page.db, page.cfg, now)
    daemon = views.daemon_status(page.db, now)
    return page.render(
        "status.html.jinja",
        system=system,
        jobs=views.daemon_jobs(page.db, page.cfg, daemon, system, boards, now),
        storage=views.storage(page.cfg),
    )


def me(page: Page) -> Response:
    return page.render(
        "me.html.jinja",
        me=assigner.reviewer(page.db, page.cfg, page.maintainer),
        limit=assigner.limit("queue_limit"),
        timezones=views.timezones(),
        themes=assigner.THEMES,
        schedules=views.SCHEDULE_NAMES,
    )


def me_post(page: Page) -> Response:
    """Save the fields of the body. A field that is not in the body keeps its value."""
    body = {k: v for k, v in page.body.items() if k in (*REVIEWER_FIELDS, "theme")}
    return answer(save_reviewer(page, page.maintainer, body))


def settings(page: Page) -> Response:
    current = assigner.settings(page.db)
    groups = views.settings_form(current)
    return page.render(
        "settings.html.jinja", groups=groups, settings=current, shares=views.shares(current)
    )


def settings_post(page: Page) -> Response:
    """Save each setting of the body, or none if one is not valid. The answer names the settings
    that changed.
    """
    current = assigner.settings(page.db)
    errors = {}
    for key, value in page.body.items():
        if key not in current:
            errors[key] = f"unknown setting {key}"
        elif not NUMBER.fullmatch(value):
            errors[key] = NOT_NUMBER
        else:
            try:
                assigner.check_setting(key, value)
            except ValueError as e:
                errors[key] = str(e)
    changed = []
    if not errors:
        try:
            changed = assigner.set_settings(page.db, page.body, page.maintainer)
        except ValueError as e:
            errors["form"] = str(e)
    return answer(errors, changed=changed)


def runs(page: Page) -> Response:
    return page.render("runs.html.jinja", runs=views.runs(page.db))


def audit(page: Page) -> Response:
    return page.render("audit.html.jinja", rows=views.audit(page.db))


def dispatches(page: Page) -> Response:
    return page.render("dispatches.html.jinja", dispatches=views.dispatches(page.db))


def dispatch(page: Page) -> Response:
    data = views.dispatch_page(page.db, page.request.path_params["id"])
    if data is None:
        return page.error(404, "Not found.")
    return page.render("dispatch.html.jinja", dispatch=data)


def security(page: Page) -> Response:
    return page.render("security.html.jinja", items=views.security(page.db, page.cfg))


def needs_look(page: Page) -> Response:
    items = assigner.needs_look(page.db, page.cfg, store.now())
    dismissed = views.dismissals(page.db)
    return page.render("needs_look.html.jinja", items=items, dismissed=dismissed)


def disagreements(page: Page) -> Response:
    items = views.disagreements(page.db, page.cfg, store.now())
    return page.render("disagreements.html.jinja", items=items)


def login(page: Page) -> Response:
    state = page.request.app.state
    url = auth.start(page.request.session, state.client_id, redirect_uri(state.base_url))
    return RedirectResponse(url, status_code=303)


def callback(page: Page) -> Response:
    state = page.request.app.state
    try:
        auth.finish(
            page.request.session,
            dict(page.request.query_params),
            state.client_id,
            state.client_secret,
            redirect_uri(state.base_url),
            state.http,
        )
    except auth.LoginError as e:
        return page.error(400, str(e))
    return RedirectResponse("/", status_code=303)


def logout(page: Page) -> Response:
    page.request.session.clear()
    return answer({})


def public_view(on: bool):
    """Handle the start or the end of the public view of the session."""

    def handler(page: Page) -> Response:
        page.request.session["public"] = on
        return answer({})

    return handler


async def http_error(request: Request, exc: HTTPException) -> Response:
    """The error page of an unknown path or method."""
    message = "Not found." if exc.status_code == 404 else "The request is not valid."
    return error(request, exc.status_code, message, *identify(request))


def redirect_uri(base_url: str) -> str:
    return base_url.rstrip("/") + "/auth/callback"


# Each route with its access. `guard` enforces the access column. `/static` serves the CSS and
# the script to all.
ROUTES = [
    ("GET", "/", index, ALL),
    ("GET", "/pr/{owner}/{name}/{number:int}", pr, ALL),
    ("GET", "/runs", runs, MAINTAINER),
    ("GET", "/run/{id:int}", run, MAINTAINER),
    ("GET", "/queue", queue, MAINTAINER),
    ("POST", "/queue/one-more", dispatch_button("one_more"), MAINTAINER),
    ("POST", "/queue/fill", dispatch_button("fill"), MAINTAINER),
    ("POST", "/assignment/{id:int}/give-back", give_back(block=False), MAINTAINER),
    ("POST", "/assignment/{id:int}/give-to-someone-else", give_back(block=True), MAINTAINER),
    ("POST", "/assignment/{id:int}/move", move, MAINTAINER),
    ("POST", "/pr/{owner}/{name}/{number:int}/assign", assign, MAINTAINER),
    ("POST", "/pr/{owner}/{name}/{number:int}/triage", request_run, MAINTAINER),
    ("POST", "/pr/{owner}/{name}/{number:int}/unblock/{login}", unblock, MAINTAINER),
    ("POST", "/run/{id:int}/dismiss-injection", dismiss_injection, MAINTAINER),
    ("POST", "/refresh", refresh, MAINTAINER),
    ("GET", "/status", status, MAINTAINER),
    ("GET", "/queues", queues, MAINTAINER),
    ("POST", "/queues/fill-all", fill_all, MAINTAINER),
    ("POST", "/queues/clear-all", clear_all, MAINTAINER),
    ("POST", "/queues/reviewers", reviewers_post, MAINTAINER),
    ("POST", "/queues/{login}/fill", fill_for, MAINTAINER),
    ("GET", "/me", me, MAINTAINER),
    ("POST", "/me", me_post, MAINTAINER),
    ("GET", "/settings", settings, MAINTAINER),
    ("POST", "/settings", settings_post, MAINTAINER),
    ("GET", "/audit", audit, MAINTAINER),
    ("GET", "/dispatches", dispatches, MAINTAINER),
    ("GET", "/dispatches/{id:int}", dispatch, MAINTAINER),
    ("GET", "/security", security, MAINTAINER),
    ("GET", "/needs-look", needs_look, MAINTAINER),
    ("GET", "/disagreements", disagreements, MAINTAINER),
    ("GET", "/login", login, ALL),
    ("GET", "/auth/callback", callback, ALL),
    ("POST", "/logout", logout, ALL),
    ("POST", "/public-view/start", public_view(on=True), MAINTAINER),
    ("POST", "/public-view/stop", public_view(on=False), ALL),
]


class Headers:
    """ASGI wrapper that adds `HEADERS` to each response, also errors and static files.

    A browser must ask for a static file each time, so that it never shows a page with old CSS.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        static = scope["path"].startswith("/static/")
        added = HEADERS + ([(b"cache-control", b"no-cache")] if static else [])
        names = {name for name, _ in added}

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                kept = [h for h in message.get("headers", []) if h[0].lower() not in names]
                message["headers"] = kept + added
            await send(message)

        await self.app(scope, receive, send_with_headers)


def create_app(
    cfg: Config,
    db_path: Path,
    *,
    env=os.environ,
    http=auth.http,
    dev_login: str | None = None,
    client: github.Client | None = None,
) -> Headers:
    """The ASGI app. Raises `SystemExit` if a secret is missing.

    `TRIAGE_BASE_URL` and `TRIAGE_OAUTH_CLIENT_ID` replace `web.base_url` and
    `web.github_client_id` of the config. `http` sends the two OAuth requests; tests replace it.
    With `dev_login`, a login in `[[reviewer]]`, the app needs no secret and has no OAuth routes.
    `client` reads the PR facts; without it, the pages have no "Refresh" button.
    """
    if dev_login is not None:
        reviewer = cfg.reviewer(dev_login)
        if reviewer is None:
            raise SystemExit("--dev-login must be a login of [[reviewer]] in the config")
        dev_login = reviewer.login
        session_secret = secrets.token_urlsafe(32)
        client_secret = ""
    else:
        session_secret = env.get("TRIAGE_SESSION_SECRET", "")
        if len(session_secret) < 32:
            raise SystemExit("TRIAGE_SESSION_SECRET must have at least 32 characters")
        client_secret = env.get("TRIAGE_OAUTH_CLIENT_SECRET", "")
        if not client_secret:
            raise SystemExit("TRIAGE_OAUTH_CLIENT_SECRET is not set")

    routes = [
        Route(path, guard(h, who), methods=[method])
        for method, path, h, who in ROUTES
        if dev_login is None or path not in OAUTH_PATHS
    ]
    routes.append(Mount("/static", StaticFiles(directory=HERE / "static"), name="static"))
    base_url = env.get("TRIAGE_BASE_URL") or cfg.web.base_url
    session = Middleware(
        SessionMiddleware,
        secret_key=session_secret,
        max_age=cfg.web.session_hours * 3600,
        same_site="lax",
        # Browsers drop a `Secure` cookie over http, Safari also on loopback.
        https_only=dev_login is None and base_url.startswith("https://"),
    )
    app = Starlette(
        routes=routes, middleware=[session], exception_handlers={HTTPException: http_error}
    )
    # A redirect to the path with or without a slash takes its host from the `Host` header.
    app.router.redirect_slashes = False
    web = cfg.web
    app.state.cfg = cfg
    app.state.base_url = base_url
    app.state.client_id = env.get("TRIAGE_OAUTH_CLIENT_ID") or web.github_client_id
    app.state.db_path = db_path
    app.state.http = http
    app.state.github = client
    app.state.client_secret = client_secret
    app.state.dev_login = dev_login
    app.state.templates = templates()
    app.state.login_limit = Window(web.login_per_ip_per_minute, 60)
    app.state.public_limit = Window(web.public_per_ip_per_minute, 60)
    return Headers(app)


def main(argv: list[str] | None = None) -> None:
    """Serve the app."""
    parser = argparse.ArgumentParser(prog="triage-web", description="Serve the web UI.")
    parser.add_argument("--host", default="127.0.0.1", help="the address to listen on")
    parser.add_argument("--port", type=int, default=8000, help="the port")
    parser.add_argument(
        "--dev-login",
        metavar="LOGIN",
        help="log in each request as LOGIN, a reviewer; no OAuth, for local development",
    )
    args = parser.parse_args(argv)
    cfg = config.load(config.find())
    path = store.path(cfg)
    app_tokens = github_app.tokens([r.slug for r in cfg.repos], apply=False)
    client = github.Client(app_tokens[1]) if app_tokens else None
    app = create_app(cfg, path, dev_login=args.dev_login, client=client)
    db = store.connect(path)
    try:
        store.init(db)
        assigner.init(db, cfg)
    finally:
        db.close()
    uvicorn.run(
        app, host=args.host, port=args.port, proxy_headers=True, forwarded_allow_ips="127.0.0.1"
    )
