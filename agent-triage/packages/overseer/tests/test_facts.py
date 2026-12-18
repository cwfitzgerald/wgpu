import json

import pytest

from conftest import NOW, SLUG, add_pr, connection, make_repo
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
        {"author": user("dan"), "state": "CHANGES_REQUESTED", "submittedAt": "11"},
        {"author": user("eve"), "state": "PENDING", "submittedAt": None},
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
        "reviews": [{"by": "dan", "at": "11", "state": "CHANGES_REQUESTED"}],
        "requests": [{"by": "alice", "reviewer": "dan", "at": "9"}],
    }
    assert json.loads(row["files"]) == ["core/a.rs", "tests/a.rs", "Cargo.lock", "b.rs"]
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


class Routes:
    """A GitHub client that answers each fixed query from tables, and keeps the calls."""

    def __init__(self, listed, nodes, states, merged):
        self.listed, self.nodes, self.states, self.merged = listed, nodes, states, merged
        self.calls = []

    def run(self, query, **v):
        self.calls.append((query, v))
        if query == github.VIEWER:
            return {"viewer": {"login": VIEWER}}
        if query == github.OPEN_PRS:
            info = {"hasNextPage": False, "endCursor": None}
            return {"repository": {"pullRequests": {"pageInfo": info, "nodes": self.listed}}}
        if query == github.FACTS:
            return {"repository": {"pullRequest": self.nodes.get(v["number"])}}
        if query == github.STATE:
            return {"repository": {"pullRequest": {"state": self.states[v["number"]]}}}
        if query == github.COUNT:
            return {"search": {"issueCount": self.merged[v["q"].rpartition(":")[2]]}}
        raise AssertionError(query)


def listed(number, updated):
    return {"number": number, "isDraft": False, "updatedAt": updated}


def test_refresh(cfg, db):
    add_pr(db, 1, updated_at="u1", title="old")
    add_pr(db, 2, updated_at="u0")
    add_pr(db, 3)
    add_pr(db, 4, state="closed")
    add_pr(db, 6, state="merged")
    client = Routes(
        listed=[listed(1, "u1"), listed(2, "u2"), listed(4, "u4"), listed(5, "u5")],
        nodes={
            2: facts_node(2, updatedAt="u2"),
            4: facts_node(4, updatedAt="u4", author=user("ALICE")),
            5: facts_node(5, updatedAt="u5", author=user("renovate", "Bot")),
        },
        states={3: "MERGED"},
        merged={"alice": 7},
    )
    facts.refresh(db, cfg, client, NOW)
    rows = {r["number"]: r for r in db.execute("SELECT * FROM pr")}
    reads = [v["number"] for q, v in client.calls if q == github.FACTS]
    # Not #1: its `updatedAt` did not change. Not #6: it is not open and not listed.
    assert reads == [2, 4, 5]
    assert rows[1]["title"] == "old"
    assert {n: r["state"] for n, r in rows.items()} == {
        1: "open",
        2: "open",
        3: "merged",
        4: "open",
        5: "open",
        6: "merged",
    }
    # The merged count of an author is read once per poll, and never for a bot.
    assert [v["q"] for q, v in client.calls if q == github.COUNT] == [
        f"repo:{SLUG} is:pr is:merged author:alice"
    ]
    assert [rows[n]["author_merged"] for n in (2, 4, 5)] == [7, 7, None]
    assert rows[5]["author_class"] == "bot" and rows[2]["updated_at"] == "u2"


def test_refresh_pr(cfg, db):
    client = Routes([], {9: facts_node(9)}, {}, {"alice": 2})
    assert facts.refresh_pr(db, cfg, client, SLUG, 9)
    assert db.execute("SELECT author_merged FROM pr WHERE number = 9").fetchone()[0] == 2
    assert not facts.refresh_pr(db, cfg, client, SLUG, 10)


class Failing(Routes):
    """`Routes` that raises `errors[number]` for the facts or the state read of that PR."""

    def __init__(self, *args, errors):
        super().__init__(*args)
        self.errors = errors

    def run(self, query, **v):
        if query in (github.FACTS, github.STATE) and v["number"] in self.errors:
            raise self.errors[v["number"]]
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
    # A lone surrogate is stored as `?`. #2 has an invalid login, so it has no merged count.
    assert sorted(rows) == [1, 2, 4, 9] and rows[1]["title"] == "a?b"
    assert rows[9]["state"] == "open"
    assert "o/r#3: facts read failed: GraphQLError('Timeout\\x1b[2J')" in caplog.text
    assert rows[2]["author_merged"] is None
    assert "o/r#9: state read failed" in caplog.text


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
