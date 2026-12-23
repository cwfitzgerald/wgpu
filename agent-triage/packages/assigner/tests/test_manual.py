import json
from datetime import timedelta

import pytest

import triage_assigner as assigner
from triage_assigner.tables import insert_assignment
from triage_core import store
from triage_core.config import Reviewer


def prs(add_pr, add_run, numbers, **over):
    for n in numbers:
        add_pr(n, **over)
        add_run(n)


def rows(db):
    return [
        (a["number"], a["reviewer"], a["source"], a["state"], a["end_reason"], a["partner_id"])
        for a in db.execute("SELECT * FROM assignment ORDER BY id")
    ]


def audits(db):
    return [
        (int(a["subject"]), a["actor"], a["reason"])
        for a in db.execute("SELECT * FROM audit WHERE kind = 'assignment' ORDER BY id")
    ]


def pool_of(db, cfg, now, login):
    d = assigner.dispatch(db, cfg, login, "fill", login, now, seed=1)
    row = db.execute("SELECT pool FROM dispatch WHERE id = ?", (d,)).fetchone()
    return [e["number"] for e in json.loads(row["pool"])]


def test_give_back_does_not_block(db, cfg, add_pr, add_run, now):
    prs(add_pr, add_run, [1])
    a = assigner.assign(db, cfg, "o/r", 1, "alice", "Bob", now)
    assigner.give_back(db, a, "alice", now)
    assert rows(db) == [(1, "alice", "manual", "ended", "returned", None)]
    assert audits(db)[-1] == (a, "alice", "given back by alice")
    assert pool_of(db, cfg, now, "alice") == [1]


def test_give_to_someone_else_blocks_until_unblock(db, cfg, add_pr, add_run, now):
    prs(add_pr, add_run, [1])
    a = assigner.assign(db, cfg, "o/r", 1, "alice", "Bob", now)
    assigner.give_back(db, a, "alice", now, block=True)
    assert rows(db) == [(1, "alice", "manual", "ended", "given_back", None)]
    assert audits(db)[-1] == (a, "alice", "given to someone else by alice")
    # Back in the pool, but not for alice.
    assert [e["number"] for e in assigner.pool(db, cfg, now)] == [1]
    assert pool_of(db, cfg, now, "alice") == []
    d = db.execute("SELECT excluded FROM dispatch").fetchone()
    assert json.loads(d["excluded"]) == [{"repo": "o/r", "number": 1, "reason": "blocked"}]
    assigner.unblock(db, "o/r", 1, "ALICE", "Bob", now)
    assert rows(db)[0][4] == "returned"
    assert audits(db)[-1] == (a, "Bob", "block cleared by Bob")
    assert pool_of(db, cfg, now, "alice") == [1]
    with pytest.raises(ValueError, match="alice is not blocked from o/r#1"):
        assigner.unblock(db, "o/r", 1, "alice", "Bob", now)


def test_give_back_of_a_co_makes_the_pick_wait(db, cfg, add_pr, add_run, now):
    prs(add_pr, add_run, [1])
    assigner.dispatch(db, cfg, "dan", "one_more", "dan", now, seed=1)
    main, co = (a["id"] for a in db.execute("SELECT id FROM assignment ORDER BY id"))
    assert rows(db)[1][1] == "alice"
    assigner.give_back(db, co, "alice", now, block=True)
    assert rows(db) == [
        (1, "dan", "dispatch", "active", None, None),
        (1, "alice", "co", "ended", "given_back", main),
    ]
    assert audits(db)[-1] == (
        main,
        "alice",
        f"co-reviewer {co} ended as given_back, so it waits for a co-reviewer",
    )
    # alice gave it back, so her dispatch does not take it; Bob's does.
    assigner.dispatch(db, cfg, "alice", "one_more", "alice", now, seed=1)
    assert len(rows(db)) == 2
    assigner.dispatch(db, cfg, "Bob", "one_more", "Bob", now, seed=1)
    assert rows(db)[2][1:3] == ("Bob", "co")


def test_clear_ends_all_but_human(db, cfg, add_pr, add_run, now):
    prs(add_pr, add_run, [1, 2, 3])
    assigner.assign(db, cfg, "o/r", 2, "alice", "alice", now)
    with db:
        human = insert_assignment(db, {"repo": "o/r", "number": 3}, "Bob", "human", "t")
    assigner.dispatch(db, cfg, "dan", "one_more", "dan", now, seed=1)
    assert assigner.clear(db, "alice", now) == 3
    assert [r[:5] for r in rows(db)] == [
        (2, "alice", "manual", "ended", "returned"),
        (3, "Bob", "human", "active", None),
        (1, "dan", "dispatch", "ended", "returned"),
        (1, "alice", "co", "ended", "returned"),
    ]
    assert {a[2] for a in audits(db)[-3:]} == {"cleared by alice"}
    assert human not in {a[0] for a in audits(db)}
    # No reviewer is blocked from the cleared PRs.
    assert pool_of(db, cfg, now, "alice") == [1, 2]


def test_giving_a_pr_to_a_blocked_reviewer_clears_the_block(db, cfg, add_pr, add_run, now):
    prs(add_pr, add_run, [1])
    a = assigner.assign(db, cfg, "o/r", 1, "alice", "Bob", now)
    assigner.give_back(db, a, "alice", now, block=True)
    b = assigner.assign(db, cfg, "o/r", 1, "alice", "Bob", now)
    assert rows(db)[0][4] == "returned"
    assert audits(db)[-2] == (a, "Bob", "block cleared: assigned by Bob")
    assigner.move(db, cfg, b, "Bob", "Bob", now)
    assigner.give_back(db, b, "Bob", now, block=True)
    c = assigner.assign(db, cfg, "o/r", 1, "alice", "alice", now)
    assigner.move(db, cfg, c, "Bob", "alice", now)
    assert audits(db)[-2] == (b, "alice", "block cleared: given to Bob by alice")
    assert [r[4] for r in rows(db)] == ["returned", "returned", None]


def test_a_removed_co_reviewer_makes_the_pick_wait(db, cfg, add_pr, add_run, now):
    prs(add_pr, add_run, [1])
    assigner.dispatch(db, cfg, "dan", "one_more", "dan", now, seed=1)
    assert rows(db)[1][1] == "alice"
    cfg.reviewers[:] = [r for r in cfg.reviewers if r.login != "alice"]
    assigner.sync(db, cfg, now)
    assert [r[3:6] for r in rows(db)] == [("active", None, None), ("ended", "removed", 1)]


def test_refusals(db, cfg, add_pr, add_run, now):
    prs(add_pr, add_run, [1, 2])
    add_pr(3, state="closed")
    add_pr(4, draft=1)
    add_pr(5, author="Bob")
    a = assigner.assign(db, cfg, "o/r", 1, "alice", "alice", now)
    cases = [
        (lambda: assigner.give_back(db, 99, "alice", now), "no assignment 99"),
        (lambda: assigner.assign(db, cfg, "o/r", 2, "eve", "alice", now), "eve is not a reviewer"),
        (lambda: assigner.assign(db, cfg, "o/r", 3, "alice", "a", now), "the PR is closed"),
        (lambda: assigner.assign(db, cfg, "o/r", 4, "alice", "a", now), "the PR is a draft"),
        (lambda: assigner.assign(db, cfg, "o/r", 5, "bob", "a", now), "Bob wrote the PR"),
        (lambda: assigner.assign(db, cfg, "x/y", 1, "alice", "a", now), "no PR x/y#1"),
        (lambda: assigner.assign(db, cfg, "o/r", 1, "Bob", "a", now), "active assignment of"),
        (lambda: assigner.move(db, cfg, a, "ALICE", "a", now), "alice already has an"),
        (lambda: assigner.move(db, cfg, a, "eve", "a", now), "eve is not a reviewer"),
    ]
    for call, message in cases:
        with pytest.raises(ValueError, match=message):
            call()
    assigner.give_back(db, a, "alice", now)
    with pytest.raises(ValueError, match=f"assignment {a} is ended"):
        assigner.give_back(db, a, "alice", now)
    assert len(audits(db)) == 2


def test_human_assignments_change_only_on_github(db, cfg, add_pr, now):
    add_pr(1)
    db.execute(
        "INSERT INTO assignment (repo, number, reviewer, source, state, created_at, active_since)"
        " VALUES ('o/r', 1, 'alice', 'human', 'active', 'x', 'x')"
    )
    for call in (
        lambda: assigner.give_back(db, 1, "alice", now),
        lambda: assigner.move(db, cfg, 1, "Bob", "alice", now),
    ):
        with pytest.raises(ValueError, match="GitHub assignee"):
            call()


def test_move_keeps_the_row_and_resets_active_since(db, cfg, add_pr, add_run, now):
    prs(add_pr, add_run, [1])
    assigner.dispatch(db, cfg, "alice", "one_more", "alice", now)
    assigner.move(db, cfg, 1, "bob", "alice", now)
    a = db.execute("SELECT * FROM assignment").fetchone()
    assert (a["reviewer"], a["source"], a["active_since"]) == (
        "Bob",
        "dispatch",
        "2026-12-17T12:00:00Z",
    )
    old, new = db.execute("SELECT old, new FROM audit ORDER BY id DESC").fetchone()
    assert json.loads(new)["reviewer"] == "Bob" and json.loads(old)["reviewer"] == "alice"
    assert audits(db)[-1] == (1, "alice", "moved by alice from alice to Bob")


def test_a_reviewed_assignment_can_change(db, cfg, add_pr, add_run, now):
    """After a review, the PR can go to another reviewer or back to the pool."""
    at = "2026-12-17T13:00:00Z"
    for n in (1, 2):
        add_pr(n, reviews=[{"by": "alice", "at": at, "state": "COMMENTED", "head": "h"}])
        add_run(n)
        assigner.assign(db, cfg, "o/r", n, "alice", "a", now)
    later = now + timedelta(hours=2)
    assigner.sync(db, cfg, later)
    assert [r[3] for r in rows(db)] == ["reviewed", "reviewed"]
    assigner.move(db, cfg, 1, "Bob", "a", later)
    assigner.give_back(db, 2, "a", later)
    # The review of alice is before the move, so it does not count for Bob.
    assigner.sync(db, cfg, later)
    assert rows(db) == [
        (1, "Bob", "manual", "active", None, None),
        (2, "alice", "manual", "ended", "returned", None),
    ]
    assert [e["number"] for e in assigner.pool(db, cfg, later)] == [2]


def test_move_adds_or_ends_the_co_reviewer(db, cfg, add_pr, add_run, now):
    prs(add_pr, add_run, [1])
    assigner.dispatch(db, cfg, "alice", "one_more", "alice", now)
    # To dan, who has no write access: a co-reviewer with the most free slots, ties by login, and
    # not alice, from whom the PR moved.
    assigner.move(db, cfg, 1, "dan", "x", now)
    assert rows(db) == [
        (1, "dan", "dispatch", "active", None, 2),
        (1, "Bob", "co", "active", None, 1),
    ]
    cfg.reviewers.append(Reviewer("eve", 4, write=False))
    with pytest.raises(ValueError, match="eve has no write access, so cannot co-review"):
        assigner.move(db, cfg, 2, "eve", "x", now)
    # The co moves to alice; dan keeps the PR.
    assigner.move(db, cfg, 2, "alice", "x", now)
    assert [r[1] for r in rows(db)] == ["dan", "alice"]
    with pytest.raises(ValueError, match="alice already has an assignment"):
        assigner.move(db, cfg, 1, "alice", "x", now)
    # To Bob, a write reviewer: the co ends, and only the audit row keeps the link to it.
    assigner.move(db, cfg, 1, "Bob", "x", now)
    assert rows(db) == [
        (1, "Bob", "dispatch", "active", None, None),
        (1, "alice", "co", "ended", "partner", 1),
    ]
    old, new = db.execute(
        "SELECT old, new FROM audit WHERE subject = '1' ORDER BY id DESC"
    ).fetchone()
    assert json.loads(old)["partner_id"] == 2 and json.loads(new)["partner_id"] is None


def test_move_resets_the_clock_of_the_partner(db, cfg, add_pr, add_run, now):
    prs(add_pr, add_run, [1, 2])
    assigner.set_settings(db, {"expire_days": 2}, "a")
    cfg.reviewers.append(Reviewer("eve", 4, write=False))
    assigner.init(db, cfg)
    main = assigner.assign(db, cfg, "o/r", 1, "dan", "a", now)
    co = assigner.assign(db, cfg, "o/r", 2, "dan", "a", now) + 1
    later = now + timedelta(days=1.5)
    # The main moves and its co stays; the co moves and its main stays.
    assigner.move(db, cfg, main, "eve", "a", later)
    assigner.move(db, cfg, co, "alice", "a", later)
    since = [a["active_since"] for a in db.execute("SELECT * FROM assignment ORDER BY id")]
    assert since == ["2026-12-19T00:00:00Z"] * 4
    assigner.sync(db, cfg, now + timedelta(days=2.5))
    assert [r[3] for r in rows(db)] == ["active"] * 4


def test_move_and_assign_audit_the_partner_link(db, cfg, add_pr, add_run, now):
    prs(add_pr, add_run, [1, 2])
    a = assigner.assign(db, cfg, "o/r", 1, "dan", "x", now)
    new = [json.loads(r[0]) for r in db.execute("SELECT new FROM audit WHERE kind = 'assignment'")]
    assert [(n["id"], n["partner_id"]) for n in new] == [(a, a + 1), (a + 1, a)]
    assigner.dispatch(db, cfg, "alice", "one_more", "alice", now)
    assigner.move(db, cfg, a + 2, "dan", "x", now)
    old, new = db.execute(
        "SELECT old, new FROM audit WHERE subject = ? ORDER BY id DESC", (str(a + 2),)
    ).fetchone()
    assert (json.loads(old), json.loads(new)) == ({"partner_id": None}, {"partner_id": a + 3})


def test_assign_to_a_reviewer_with_no_write_access(db, cfg, add_pr, add_run, now):
    prs(add_pr, add_run, [1, 2])
    assigner.set_reviewer(db, cfg, "Bob", paused=True, actor="a")
    a = assigner.assign(db, cfg, "o/r", 1, "dan", "alice", now)
    assert rows(db) == [
        (1, "dan", "manual", "active", None, a + 1),
        (1, "alice", "co", "active", None, a),
    ]
    assert audits(db)[1][2].startswith(f"co-reviewer of assignment {a}, as dan has no write")
    # alice is the only write reviewer that is not paused, and her free slots go to 0.
    assigner.set_reviewer(db, cfg, "alice", queue_limit=1, actor="a")
    b = assigner.assign(db, cfg, "o/r", 2, "dan", "alice", now)
    assert rows(db)[2] == (2, "dan", "manual", "active", None, None)
    assert audits(db)[2] == (
        b,
        "alice",
        "assigned by alice; no write reviewer has a free slot, so it waits for a co-reviewer",
    )


def test_sync_keeps_manual_changes(db, cfg, add_pr, add_run, now):
    request = {"by": "carol", "reviewer": "alice", "at": "2026-12-17T13:00:00Z"}
    prs(add_pr, add_run, [1, 2, 3], requests=[request])
    gone = assigner.assign(db, cfg, "o/r", 1, "alice", "alice", now)
    assigner.give_back(db, gone, "alice", now)
    assigner.assign(db, cfg, "o/r", 2, "Bob", "alice", now)
    assigner.sync(db, cfg, now)
    # A review request does not bring back a PR that the reviewer gave back.
    assert [r[3] for r in rows(db)] == ["ended", "active"]
    # Rule 5 does not return a manual assignment when a GitHub assignee puts Bob over the limit.
    cfg.simulate_no_assignments = False
    assigner.set_reviewer(db, cfg, "Bob", queue_limit=0, actor="a")
    add_pr(3, assignees=[{"login": "Bob", "by": "c", "at": "2026-12-17T00:00:00Z", "human": True}])
    assigner.sync(db, cfg, now)
    assert [r[2:4] for r in rows(db)] == [
        ("manual", "ended"),
        ("manual", "active"),
        ("human", "active"),
    ]


def test_sync_returns_the_co_of_a_manual_assignment_over_the_limit(db, cfg, add_pr, add_run, now):
    prs(add_pr, add_run, [1])
    a = assigner.assign(db, cfg, "o/r", 1, "dan", "dan", now)
    assert rows(db)[1][1:3] == ("alice", "co")
    # A GitHub assignee puts alice over her limit. Her co returns, and dan's assignment waits.
    cfg.simulate_no_assignments = False
    assigner.set_reviewer(db, cfg, "alice", queue_limit=1, actor="a")
    assignee = {"login": "alice", "by": "c", "at": "2026-12-17T00:00:00Z", "human": True}
    prs(add_pr, add_run, [2], assignees=[assignee])
    assigner.sync(db, cfg, now)
    assert rows(db) == [
        (1, "dan", "manual", "active", None, None),
        (1, "alice", "co", "ended", "returned", a),
        (2, "alice", "human", "active", None, None),
    ]


def test_dismiss_injection(db, cfg, add_pr, add_run, now):
    add_pr(1, labels=[{"name": "Docs", "by": "x", "human": True}])
    old, run = (add_run(1, injection=True)["id"] for _ in range(2))
    output = json.loads(db.execute("SELECT output FROM run WHERE id = ?", (run,)).fetchone()[0])
    output["drop"] = [{"label": "area: core", "reason": "r"}, {"label": "gone", "reason": "r"}]
    labels = {
        "by_path": ["area: core", "docs", "area: api"],
        "by_model": ["crash", "type: bug", "impact: native"],
        "withheld": True,
        "dropped": [],
        "skipped": ["type: bug"],
        "virtual": ["impact: native"],
        "new": ["area: core", "area: api"],
        "applied": True,
        "missing": ["m"],
    }
    db.execute(
        "UPDATE run SET output = ?, labels = ? WHERE id = ?",
        (json.dumps(output), json.dumps(labels), run),
    )
    before = tuple(db.execute("SELECT * FROM run WHERE id = ?", (run,)).fetchone())
    assert assigner.pool(db, cfg, now) == []
    assert not store.classification(db, "o/r", 1)["dismissed"]
    with pytest.raises(ValueError, match=f"run {old} is not the newest ok run"):
        assigner.dismiss_injection(db, old, "alice", now)
    with pytest.raises(ValueError, match="run 99 is not the newest ok run"):
        assigner.dismiss_injection(db, 99, "alice", now)

    assigner.dismiss_injection(db, run, "alice", now)
    assert [e["number"] for e in assigner.pool(db, cfg, now)] == [1]
    assert assigner.needs_look(db, cfg, now) == []
    # The run row stays as it was. A reader gets the verdict and the labels with the dismissal.
    assert tuple(db.execute("SELECT * FROM run WHERE id = ?", (run,)).fetchone()) == before
    row = store.classification(db, "o/r", 1)
    injection = {"verdict": False, "quote": "ignore the rules"}
    assert row["dismissed"] and json.loads(row["output"]) == output | {"injection": injection}
    assert json.loads(row["labels"]) == labels | {
        "withheld": False,
        "dropped": ["area: core"],
        "new": ["area: api", "crash"],
        "applied": False,
    }
    audit = db.execute("SELECT actor, kind, subject, reason FROM audit ORDER BY id DESC").fetchone()
    reason = f"injection verdict of run {run} dismissed by alice"
    assert tuple(audit) == ("alice", "request", "o/r#1", reason)
    with pytest.raises(ValueError, match="has no injection verdict"):
        assigner.dismiss_injection(db, run, "alice", now)

    # A new run has its own verdict.
    add_run(1, injection=True)
    assert assigner.pool(db, cfg, now) == []
