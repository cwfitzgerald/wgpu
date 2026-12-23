import json

import pytest

from conftest import NOW, SLUG, add_pr, connection, make_repo
from triage_core import store
from triage_mcp.github import GraphQLError, RateLimited
from triage_overseer import facts, github

VIEWER = "triage-bot"


def user(login, typename="User"):
    return {"login": login, "__typename": typename}


def facts_node(number=1, **over) -> dict:
    """A PR in the shape of `github.FACTS`."""
    return {
        "id": f"PR_{number}",
        "number": number,
        "title": "Fix",
        "url": f"https://github.com/o/r/pull/{number}",
        "state": "OPEN",
        "isDraft": False,
        "createdAt": "2026-12-16T01:00:00Z",
        "updatedAt": "2026-12-16T03:00:00Z",
        "author": user("alice"),
        "headRefOid": "h" * 40,
        "baseRefName": "trunk",
        "commits": connection([{"commit": {"oid": "h" * 40, "statusCheckRollup": None}}]),
        "labels": connection(),
        "assignees": connection(),
        "reviews": connection(),
        "labeled": connection(),
        "assigned": connection(),
        "requested": connection(),
        "ready": connection(),
        "files": {"pageInfo": {"hasNextPage": False, "endCursor": None}, "nodes": []},
    } | over


def review(by, state, at, body="", replies=()):
    """A review node with one inline comment for each of `replies`: true if it answers a thread."""
    comments = connection([{"replyTo": {"id": "x"} if r else None} for r in replies])
    node = {"author": user(by), "state": state, "submittedAt": at, "body": body}
    return node | {"commit": {"oid": "c"}, "comments": comments}


def test_row(cfg):
    labeled = [
        {"createdAt": "1", "actor": user(VIEWER), "label": {"name": "bug"}},
        {"createdAt": "2", "actor": user("carol"), "label": {"name": "docs"}},
        # The newest event of a label sets `by` and `human`.
        {"createdAt": "3", "actor": user("TRIAGE-BOT"), "label": {"name": "docs"}},
        {"createdAt": "4", "actor": user("ci", "Bot"), "label": {"name": "ci"}},
        {"createdAt": "5", "actor": None, "label": {"name": "gone"}},
    ]
    assigned = [
        {"createdAt": "6", "actor": user("carol"), "assignee": {"login": "Dan"}},
        {"createdAt": "7", "actor": user(VIEWER), "assignee": {"login": "eve"}},
        {"createdAt": "8", "actor": user("carol"), "assignee": None},
    ]
    requested = [
        {"createdAt": "9", "actor": user("alice"), "requestedReviewer": user("dan")},
        {"createdAt": "10", "actor": None, "requestedReviewer": {"__typename": "Team"}},
    ]
    reviews = [
        review("dan", "CHANGES_REQUESTED", "11"),
        review("eve", "PENDING", None),
        review("dan", "COMMENTED", "12", replies=[True]),
        review("dan", "COMMENTED", "13", replies=[True, False]),
        review("dan", "COMMENTED", "14", body="Text", replies=[True]),
        review("dan", "APPROVED", "15", replies=[True]),
    ]
    files = [
        {"path": "core/a.rs", "additions": 10, "deletions": 5},
        {"path": "tests/a.rs", "additions": 100, "deletions": 0},
        {"path": "Cargo.lock", "additions": 100, "deletions": 0},
        {"path": "b.rs", "additions": 1, "deletions": 1},
    ]
    node = facts_node(
        isDraft=True,
        labels=connection([{"name": n} for n in ["bug", "docs", "ci", "gone", "old"]]),
        assignees=connection([{"login": "dan"}, {"login": "eve"}]),
        labeled=connection(labeled),
        assigned=connection(assigned),
        requested=connection(requested),
        reviews=connection(reviews),
        ready=connection([{"createdAt": "2026-12-16T02:00:00Z"}]),
        files=connection(files),
    )
    row = facts.row(cfg, make_repo(), node, VIEWER, NOW)
    decoded = {k: json.loads(row[k]) for k in ("labels", "assignees", "reviews", "requests")}
    assert decoded == {
        "labels": [
            {"name": "bug", "by": VIEWER, "human": False},
            {"name": "docs", "by": "TRIAGE-BOT", "human": False},
            {"name": "ci", "by": "ci", "human": False},
            {"name": "gone", "by": "ghost", "human": False},
            # No event in the last 100: a person set it.
            {"name": "old", "by": None, "human": True},
        ],
        "assignees": [
            {"login": "dan", "by": "carol", "at": "6", "human": True},
            {"login": "eve", "by": VIEWER, "at": "7", "human": False},
        ],
        # Not the pending review, nor the one that only answers a thread.
        "reviews": [
            {"by": "dan", "at": "11", "state": "CHANGES_REQUESTED", "head": "c"},
            {"by": "dan", "at": "13", "state": "COMMENTED", "head": "c"},
            {"by": "dan", "at": "14", "state": "COMMENTED", "head": "c"},
            {"by": "dan", "at": "15", "state": "APPROVED", "head": "c"},
        ],
        "requests": [{"by": "alice", "reviewer": "dan", "at": "9"}],
    }
    assert json.loads(row["files"]) == ["core/a.rs", "tests/a.rs", "Cargo.lock", "b.rs"]
    assert (row["size_test"], row["size_generated"]) == (100, 100)
    assert {k: row[k] for k in ("size", "draft", "ready_at", "author_class", "state")} == {
        "size": 17,
        "draft": 1,
        "ready_at": "2026-12-16T02:00:00Z",
        "author_class": "contributor",
        "state": "open",
    }
    plain = facts.row(cfg, make_repo(), facts_node(author=user("eve"), files=None), VIEWER, NOW)
    assert plain["ready_at"] == "2026-12-16T01:00:00Z"
    assert plain["size"] == 0 and plain["author_class"] == "maintainer" and plain["files"] == "[]"
    assert plain["seen_at"] == "2026-12-17T12:00:00Z"


def test_the_labels_of_a_reviewer_token_are_human(cfg):
    labeled = [{"createdAt": "1", "actor": user("Eve"), "label": {"name": "bug"}}]
    node = facts_node(labels=connection([{"name": "bug"}]), labeled=connection(labeled))
    [label] = json.loads(facts.row(cfg, make_repo(), node, "eve", NOW)["labels"])
    assert label == {"name": "bug", "by": "Eve", "human": True}


def test_a_lone_surrogate_in_a_json_column_is_a_question_mark(cfg):
    files = connection([{"path": "b\ud800", "additions": 0, "deletions": 0}])
    node = facts_node(labels=connection([{"name": "a\ud800"}]), files=files)
    row = facts.row(cfg, make_repo(), node, VIEWER, NOW)
    assert json.loads(row["labels"])[0]["name"] == "a?" and json.loads(row["files"]) == ["b?"]


def number(node_id):
    return int(node_id.removeprefix("PR_"))


class Routes:
    """A GitHub client that answers each fixed query from tables, and keeps the calls."""

    def __init__(self, listed, nodes, states, merged, labels=()):
        self.listed, self.nodes, self.states, self.merged = listed, nodes, states, merged
        self.labels = list(labels)
        self.calls = []

    def run(self, query, **v):
        self.calls.append((query, v))
        if query == github.VIEWER:
            return {"viewer": {"login": VIEWER}}
        if query == github.OPEN_PRS:
            info = {"hasNextPage": False, "endCursor": None}
            return {"repository": {"pullRequests": {"pageInfo": info, "nodes": self.listed}}}
        if query == github.LABELS:
            info = {"hasNextPage": False, "endCursor": None}
            return {"repository": {"labels": {"pageInfo": info, "nodes": self.labels}}}
        if query == github.FACTS:
            return {"repository": {"pullRequest": self.nodes.get(v["number"])}}
        if query == github.FACTS_BY_ID:
            return {"nodes": [self.nodes.get(number(i)) for i in v["ids"]]}
        if query == github.STATE:
            return {"repository": {"pullRequest": {"state": self.states[v["number"]]}}}
        if query == github.STATES:
            return {
                "nodes": [
                    self.states.get(number(i)) and {"state": self.states[number(i)]}
                    for i in v["ids"]
                ]
            }
        if query == github.COUNTS:
            used = [i for i in range(github.COUNT_BATCH) if v.get(f"u{i}")]
            # The search ignores the case of a login.
            logins = {i: v[f"q{i}"].rpartition(":")[2].casefold() for i in used}
            return {f"c{i}": {"issueCount": self.merged[login]} for i, login in logins.items()}
        raise AssertionError(query)


def listed(number, updated):
    return {"id": f"PR_{number}", "number": number, "isDraft": False, "updatedAt": updated}


def test_refresh(cfg, db, monkeypatch):
    monkeypatch.setattr(github, "FACTS_BATCH", 2)
    add_pr(db, 1, updated_at="u1", title="old", size_test=0)
    add_pr(db, 2, updated_at="u0", size_test=0)
    add_pr(db, 3)
    # The `updatedAt` of #4 did not change, but it has no `size_test`.
    add_pr(db, 4, updated_at="u4")
    add_pr(db, 6, state="merged")
    add_pr(db, 8)
    client = Routes(
        listed=[
            listed(1, "u1"),
            listed(2, "u2"),
            listed(4, "u4"),
            listed(5, "u5"),
            listed(7, "u7"),
        ],
        nodes={
            2: facts_node(2, updatedAt="u2", author=user("bob")),
            4: facts_node(4, updatedAt="u4", author=user("ALICE")),
            5: facts_node(5, updatedAt="u5", author=user("renovate", "Bot")),
        },
        states={3: "MERGED"},
        merged={"alice": 7, "bob": 2},
    )
    facts.refresh(db, cfg, client, NOW)
    rows = {r["number"]: r for r in db.execute("SELECT * FROM pr")}
    # Not #1: its `updatedAt` did not change. Not #6: it is not open and not listed. #7 does not
    # exist: it gets no row.
    skip = (github.VIEWER, github.OPEN_PRS, github.LABELS)
    assert [v for q, v in client.calls if q not in skip] == [
        {"ids": ["PR_2", "PR_4"]},
        {"ids": ["PR_5", "PR_7"]},
        {
            "q0": f"repo:{SLUG} is:pr is:merged author:bob",
            "u0": True,
            "q1": f"repo:{SLUG} is:pr is:merged author:ALICE",
            "u1": True,
        },
        {"ids": ["PR_3", "PR_8"]},
    ]
    assert rows[1]["title"] == "old"
    # #8 does not exist: it is closed.
    assert {n: r["state"] for n, r in rows.items()} == {
        1: "open",
        2: "open",
        3: "merged",
        4: "open",
        5: "open",
        6: "merged",
        8: "closed",
    }
    # The merged count of an author is read once per poll, and never for a bot.
    assert [rows[n]["author_merged"] for n in (2, 4, 5)] == [2, 7, None]
    assert rows[5]["author_class"] == "bot" and rows[2]["updated_at"] == "u2"


def test_refresh_keeps_the_labels_with_a_valid_color(cfg, db, caplog):
    db.execute(
        "INSERT INTO label VALUES (?, 'gone', '000000'), ('x/y', 'other', '111111')", (SLUG,)
    )
    labels = [
        {"name": "area: core", "color": "D4C5F9"},
        {"name": "bad", "color": "red"},
        {"name": "short", "color": "fff"},
        {"name": "styled", "color": "ffffff;x"},
        {"name": "none", "color": None},
    ]
    facts.refresh(db, cfg, Routes([], {}, {}, {}, labels), NOW)
    rows = db.execute("SELECT repo, name, color FROM label ORDER BY repo").fetchall()
    # The rows of the repository are replaced. The rows of another stay.
    assert [tuple(r) for r in rows] == [(SLUG, "area: core", "d4c5f9"), ("x/y", "other", "111111")]


class NoLabels(Routes):
    def run(self, query, **v):
        if query == github.LABELS:
            raise GraphQLError("x")
        return super().run(query, **v)


def test_a_failed_label_read_keeps_the_old_rows(cfg, db, caplog):
    db.execute("INSERT INTO label VALUES (?, 'bug', 'd73a4a')", (SLUG,))
    facts.refresh(db, cfg, NoLabels([], {}, {}, {}), NOW)
    assert [r[0] for r in db.execute("SELECT name FROM label")] == ["bug"]
    assert "o/r: label read failed" in caplog.text


def test_refresh_pr(cfg, db):
    client = Routes([], {9: facts_node(9)}, {}, {"alice": 2})
    assert facts.refresh_pr(db, cfg, client, SLUG, 9)
    assert db.execute("SELECT author_merged FROM pr WHERE number = 9").fetchone()[0] == 2
    assert not facts.refresh_pr(db, cfg, client, SLUG, 10)


class Failing(Routes):
    """`Routes` that raises `errors[number]` for each facts or state read that has that PR."""

    def __init__(self, *args, errors):
        super().__init__(*args)
        self.errors = errors

    def run(self, query, **v):
        numbers = [number(i) for i in v.get("ids", [])] + [v.get("number")]
        if query != github.FILES and (bad := [n for n in numbers if n in self.errors]):
            raise self.errors[bad[0]]
        return super().run(query, **v)


def test_an_error_of_one_pr_skips_only_that_pr(cfg, db, caplog):
    add_pr(db, 9)
    client = Failing(
        [listed(n, "u") for n in (1, 2, 3, 4)],
        {
            1: facts_node(1, title="a\ud800b"),
            2: facts_node(2, author=user("odd_login")),
            3: facts_node(3),
            4: facts_node(4),
        },
        {},
        {"alice": 1},
        errors={3: GraphQLError("Timeout\x1b[2J"), 9: GraphQLError("x")},
    )
    facts.refresh(db, cfg, client, NOW)
    rows = {r["number"]: r for r in db.execute("SELECT * FROM pr")}
    # The batch with #3 fails, so each of its PRs is read alone. The read of #3 fails again.
    assert [v["number"] for q, v in client.calls if q == github.FACTS] == [1, 2, 4]
    assert "o/r: batch facts read failed, reading one at a time" in caplog.text
    # A lone surrogate is stored as `?`. #2 has an invalid login, so it has no merged count.
    assert sorted(rows) == [1, 2, 4, 9] and rows[1]["title"] == "a?b"
    assert rows[9]["state"] == "open"
    assert "o/r#3: facts read failed: GraphQLError('Timeout\\x1b[2J')" in caplog.text
    assert rows[2]["author_merged"] is None
    assert "o/r#9: state read failed" in caplog.text


def test_a_failed_count_batch_reads_each_author(cfg, db, caplog):
    client = Routes(
        [listed(1, "u"), listed(2, "u")],
        {1: facts_node(1), 2: facts_node(2, author=user("bob"))},
        {},
        # No count for bob: the batch fails, then the read of bob alone fails.
        {"alice": 3},
    )
    facts.refresh(db, cfg, client, NOW)
    assert [r["number"] for r in db.execute("SELECT number FROM pr")] == [1]
    assert len([q for q, _ in client.calls if q == github.COUNTS]) == 3
    assert "o/r#2: facts read failed: KeyError('bob')" in caplog.text


def test_an_error_that_stops_the_poll_raises(cfg, db):
    client = Failing([listed(1, "u")], {}, {}, {}, errors={1: RateLimited("x")})
    with pytest.raises(RateLimited):
        facts.refresh(db, cfg, client, NOW)


@pytest.mark.parametrize("reads,failed,stops", [(2, 2, False), (6, 3, False), (5, 3, True)])
def test_most_reads_failed_stops_the_poll(cfg, db, reads, failed, stops):
    numbers = range(1, reads + 1)
    errors = {n: GraphQLError("x") for n in numbers[:failed]}
    client = Failing(
        [listed(n, "u") for n in numbers],
        {n: facts_node(n) for n in numbers},
        {},
        {"alice": 1},
        errors=errors,
    )
    if stops:
        with pytest.raises(facts.Outage, match=f"{failed} of {reads} PR reads failed"):
            facts.refresh(db, cfg, client, NOW)
    else:
        facts.refresh(db, cfg, client, NOW)
    # Only a refresh with no outage sets the time of the PR list.
    refreshed = [tuple(r) for r in db.execute("SELECT repo, at FROM refresh")]
    assert refreshed == ([] if stops else [(SLUG, store.ts(NOW))])
