import json
import sqlite3

import pytest

import triage_assigner as assigner

SINCE = "2026-12-12T00:00:00Z"


def assign(db, number, reviewer="alice", *, source="dispatch", state="active", partner=None):
    return db.execute(
        "INSERT INTO assignment (repo, number, reviewer, source, state, created_at, active_since,"
        " partner_id, weight) VALUES ('o/r', ?, ?, ?, ?, ?, ?, ?, ?)",
        (number, reviewer, source, state, SINCE, SINCE, partner, None if source == "human" else 1),
    ).lastrowid


def get(db, assignment_id):
    return db.execute("SELECT * FROM assignment WHERE id = ?", (assignment_id,)).fetchone()


def reason(db, assignment_id):
    rows = db.execute(
        "SELECT actor, reason FROM audit WHERE kind = 'assignment' AND subject = ? ORDER BY id",
        (str(assignment_id),),
    ).fetchall()
    assert all(r["actor"] == "daemon" for r in rows)
    return [r["reason"] for r in rows]


def human(login, by="carol"):
    return {"login": login, "by": by, "at": "2026-12-15T00:00:00Z", "human": True}


def test_rule_1_ends_closed_and_merged(db, cfg, add_pr, now):
    add_pr(1, state="closed")
    add_pr(2, state="merged")
    ids = [assign(db, n, state="reviewed") for n in (1, 2)]
    assigner.sync(db, cfg, now)
    rows = [get(db, i) for i in ids]
    assert [(a["state"], a["end_reason"], a["ended_at"]) for a in rows] == [
        ("ended", "closed", "2026-12-17T12:00:00Z"),
        ("ended", "merged", "2026-12-17T12:00:00Z"),
    ]
    assert reason(db, ids[1]) == ["rule 1: PR is merged"]


def test_rule_2_review_after_active_since(db, cfg, add_pr, now):
    old = {"by": "alice", "at": "2026-12-11T00:00:00Z", "state": "COMMENTED"}
    add_pr(1, reviews=[old])
    add_pr(2, reviews=[old, {"by": "ALICE", "at": "2026-12-13T00:00:00Z", "state": "APPROVED"}])
    a, b = assign(db, 1), assign(db, 2)
    assigner.sync(db, cfg, now)
    assert (get(db, a)["state"], get(db, b)["state"]) == ("active", "reviewed")
    assert reason(db, b) == ["rule 2: review of ALICE at 2026-12-13T00:00:00Z"]
    audit = db.execute("SELECT old, new FROM audit WHERE subject = ?", (str(b),)).fetchone()
    assert (json.loads(audit["old"]), json.loads(audit["new"])) == (
        {"state": "active"},
        {"state": "reviewed"},
    )


def test_rule_3_re_request_reactivates_and_ends_nothing(db, cfg, add_pr, now):
    review = {"by": "alice", "at": "2026-12-13T00:00:00Z", "state": "COMMENTED"}
    early = {"by": "carol", "reviewer": "alice", "at": "2026-12-12T06:00:00Z"}
    late = {"by": "carol", "reviewer": "Alice", "at": "2026-12-14T00:00:00Z"}
    add_pr(1, reviews=[review], requests=[early])
    add_pr(2, reviews=[review], requests=[early, late])
    others = [assign(db, n) for n in (3, 4, 5)]
    for n in (3, 4, 5):
        add_pr(n)
    a, b = assign(db, 1, state="reviewed"), assign(db, 2, state="reviewed")
    assigner.sync(db, cfg, now)
    assert get(db, a)["state"] == "reviewed"
    assert (get(db, b)["state"], get(db, b)["active_since"]) == ("active", late["at"])
    assert reason(db, b) == [
        "rule 3: review request for Alice at 2026-12-14T00:00:00Z"
        " after review at 2026-12-13T00:00:00Z"
    ]
    # Over the limit, the reviewer keeps each PR and gets no more.
    assert all(get(db, i)["state"] == "active" for i in others)
    assert assigner.reviewers(db, cfg)[0]["free"] == -1


def pair(db, **over) -> tuple[int, int]:
    """An assignment of `dan`, with no write access, and its `co` of `alice`, on PR 1."""
    main = assign(db, 1, "dan", **over)
    co = assign(db, 1, "alice", source="co", partner=main, **over)
    db.execute("UPDATE assignment SET partner_id = ? WHERE id = ?", (co, main))
    return main, co


def test_a_review_of_the_co_reviewer_clears_the_pair(db, cfg, add_pr, now):
    review = {"by": "Alice", "at": "2026-12-13T00:00:00Z", "state": "CHANGES_REQUESTED"}
    add_pr(1, reviews=[review])
    ids = pair(db)
    assigner.sync(db, cfg, now)
    assert [get(db, i)["state"] for i in ids] == ["reviewed", "reviewed"]
    assert reason(db, ids[0]) == ["rule 2: review of Alice at 2026-12-13T00:00:00Z"]


@pytest.mark.parametrize("before_the_pair", [True, False])
def test_a_review_with_no_write_access_clears_only_itself(db, cfg, add_pr, now, before_the_pair):
    old = {"by": "alice", "at": "2026-12-11T00:00:00Z", "state": "COMMENTED"}
    review = {"by": "dan", "at": "2026-12-13T00:00:00Z", "state": "APPROVED"}
    # The first request for the co-reviewer does not bring the other reviewer back.
    ask = {"by": "carol", "reviewer": "alice", "at": "2026-12-14T00:00:00Z"}
    add_pr(1, reviews=[old, review] if before_the_pair else [review], requests=[ask])
    ids = pair(db)
    assigner.sync(db, cfg, now)
    assert [get(db, i)["state"] for i in ids] == ["reviewed", "active"]


def test_a_co_review_after_a_request_for_the_partner_clears_both(db, cfg, add_pr, now):
    by_dan = {"by": "dan", "at": "2026-12-13T00:00:00Z", "state": "COMMENTED"}
    ask = {"by": "carol", "reviewer": "dan", "at": "2026-12-14T00:00:00Z"}
    by_alice = {"by": "alice", "at": "2026-12-15T00:00:00Z", "state": "APPROVED"}
    add_pr(1, reviews=[by_dan, by_alice], requests=[ask])
    ids = pair(db)
    assigner.sync(db, cfg, now)
    assert [get(db, i)["state"] for i in ids] == ["reviewed", "reviewed"]


@pytest.mark.parametrize("asked", ["alice", "dan"])
@pytest.mark.parametrize("dan_reviews", [True, False])
def test_a_new_request_for_one_brings_the_pair_back(db, cfg, add_pr, now, asked, dan_reviews):
    reviews = [{"by": "alice", "at": "2026-12-13T00:00:00Z", "state": "CHANGES_REQUESTED"}]
    if dan_reviews:
        reviews.append({"by": "dan", "at": "2026-12-13T06:00:00Z", "state": "COMMENTED"})
    ask = {"by": "carol", "reviewer": asked, "at": "2026-12-14T00:00:00Z"}
    add_pr(1, reviews=reviews, requests=[ask])
    ids = pair(db, state="reviewed")
    for _ in range(2):
        assigner.sync(db, cfg, now)
        got = [(get(db, i)["state"], get(db, i)["active_since"]) for i in ids]
        assert got == [("active", ask["at"])] * 2
        assert all(len(reason(db, i)) == 1 for i in ids)


def test_a_review_after_the_new_request_clears_the_pair_by_the_same_rule(db, cfg, add_pr, now):
    first = {"by": "alice", "at": "2026-12-13T00:00:00Z", "state": "CHANGES_REQUESTED"}
    ask = {"by": "carol", "reviewer": "alice", "at": "2026-12-14T00:00:00Z"}
    by_dan = {"by": "dan", "at": "2026-12-14T06:00:00Z", "state": "APPROVED"}
    by_alice = {"by": "alice", "at": "2026-12-14T12:00:00Z", "state": "APPROVED"}
    add_pr(1, reviews=[first, by_dan], requests=[ask])
    main, co = pair(db)
    assigner.sync(db, cfg, now)
    assert (get(db, main)["state"], get(db, co)["state"]) == ("reviewed", "active")
    db.execute("UPDATE pr SET reviews = ?", (json.dumps([first, by_dan, by_alice]),))
    assigner.sync(db, cfg, now)
    assert (get(db, main)["state"], get(db, co)["state"]) == ("reviewed", "reviewed")


def test_rule_4_expiry_ends_the_partner(db, cfg, add_pr, now):
    add_pr(1)
    add_pr(2)
    main, co = pair(db)
    done = assign(db, 2, state="reviewed")
    assigner.sync(db, cfg, now)
    assert get(db, main)["state"] == "active"
    assigner.set_settings(db, {"expire_days": 5}, "alice")
    assigner.sync(db, cfg, now)
    assert [get(db, i)["end_reason"] for i in (main, co, done)] == ["expired", "partner", None]
    assert reason(db, main) == [f"rule 4: active and ready since {SINCE}, over 5 days"]
    assert reason(db, co) == [f"partner of assignment {main}, which ended as expired"]


def test_rule_4_at_the_highest_expire_days(db, cfg, add_pr, now):
    add_pr(1)
    a = assign(db, 1)
    assigner.set_settings(db, {"expire_days": assigner.limit("expire_days").high}, "a")
    assigner.sync(db, cfg, now)
    assert get(db, a)["state"] == "active"


def test_rules_2_then_3_in_one_sync(db, cfg, add_pr, now):
    review = {"by": "alice", "at": "2026-12-13T00:00:00Z", "state": "COMMENTED"}
    ask = {"by": "carol", "reviewer": "alice", "at": "2026-12-14T00:00:00Z"}
    add_pr(1, reviews=[review], requests=[ask])
    a = assign(db, 1)
    assigner.sync(db, cfg, now)
    assert (get(db, a)["state"], get(db, a)["active_since"]) == ("active", ask["at"])
    assert reason(db, a) == [
        "rule 2: review of alice at 2026-12-13T00:00:00Z",
        "rule 3: review request for alice at 2026-12-14T00:00:00Z"
        " after review at 2026-12-13T00:00:00Z",
    ]


def test_rule_4_keeps_human_assignments(db, cfg, add_pr, now):
    cfg.simulate_no_assignments = False
    add_pr(1, assignees=[human("alice")])
    a = assign(db, 1, source="human")
    assigner.set_settings(db, {"expire_days": 1}, "alice")
    assigner.sync(db, cfg, now)
    assert get(db, a)["state"] == "active"
    assert reason(db, a) == []
    assert db.execute("SELECT count(*) FROM assignment").fetchone()[0] == 1


def test_removed_reviewer_ends_and_returns_the_pr(db, cfg, add_pr, add_run, now):
    add_pr(1)
    add_run(1)
    main = assign(db, 1, "dan")
    co = assign(db, 1, "alice", source="co", partner=main)
    db.execute("UPDATE assignment SET partner_id = ? WHERE id = ?", (co, main))
    cfg.reviewers = [r for r in cfg.reviewers if r.login != "dan"]
    assigner.sync(db, cfg, now)
    assert [get(db, i)["end_reason"] for i in (main, co)] == ["removed", "partner"]
    assert reason(db, main) == ["removed: dan is not in [[reviewer]]"]
    assert assigner.pool_reason(db, cfg, "o/r", 1, now) is None


def test_removed_repo_ends_its_assignments_and_frees_the_slot(db, cfg, add_pr, now):
    add_pr(1)
    a = assign(db, 1)
    cfg.repos = []
    with pytest.raises(ValueError, match="o/r is not a repository of the config"):
        assigner.move(db, cfg, a, "Bob", "alice", now)
    assigner.sync(db, cfg, now)
    assert get(db, a)["end_reason"] == "removed"
    assert reason(db, a) == ["removed: o/r is not in [[repo]]"]
    assert assigner.reviewer(db, cfg, "alice")["active"] == 0


def test_simulate_no_assignments_ignores_assignees(db, cfg, add_pr, now):
    add_pr(1, assignees=[human("alice")])
    gone = assign(db, 2, source="human")
    add_pr(2)
    assigner.sync(db, cfg, now)
    assert assigner.queue(db, "alice")[0]["id"] == gone
    assert len(assigner.queue(db, "alice")) == 1


def test_rule_5_human_assignee(db, cfg, add_pr, now):
    cfg.simulate_no_assignments = False
    bot = {"login": "bob", "by": "triage-bot", "at": SINCE, "human": False}
    add_pr(1, assignees=[human("ALICE"), human("zed"), bot])
    add_pr(2, draft=1, assignees=[human("alice")])
    assigner.sync(db, cfg, now)
    (a,) = db.execute("SELECT * FROM assignment").fetchall()
    assert (a["number"], a["reviewer"], a["source"], a["state"], a["weight"]) == (
        1,
        "alice",
        "human",
        "active",
        None,
    )
    assert reason(db, a["id"]) == ["rule 5: GitHub assignee, set by carol at 2026-12-15T00:00:00Z"]
    assigner.sync(db, cfg, now)
    assert db.execute("SELECT count(*) FROM assignment").fetchone()[0] == 1


def test_rule_5_skips_the_author_and_a_held_pr(db, cfg, add_pr, now):
    cfg.simulate_no_assignments = False
    add_pr(1, author="Alice", author_class="maintainer", assignees=[human("alice")])
    add_pr(2, assignees=[human("ALICE")])
    held = assign(db, 2)
    assigner.sync(db, cfg, now)
    assert [tuple(r) for r in db.execute("SELECT id, source FROM assignment")] == [
        (held, "dispatch")
    ]


def test_rule_5_unknown_assign_event(db, cfg, add_pr, now):
    cfg.simulate_no_assignments = False
    add_pr(1, assignees=[human("alice") | {"by": None, "at": None}])
    assigner.sync(db, cfg, now)
    (a,) = db.execute("SELECT * FROM assignment").fetchall()
    assert a["active_since"] == "2026-12-17T12:00:00Z"
    assert reason(db, a["id"]) == ["rule 5: GitHub assignee, the assign event is unknown"]


def test_rule_5_returns_dispatch_then_co_lowest_weight_first(db, cfg, add_pr, add_run, now):
    cfg.simulate_no_assignments = False
    assigner.set_reviewer(db, cfg, "alice", queue_limit=3, timezone="UTC", paused=False, actor="a")
    add_pr(1, assignees=[human("alice")])
    for n in (2, 3, 4, 5):
        add_pr(n, author=f"c{n}", size=0 if n == 3 else 400)
        add_run(n)
    low_old = assign(db, 2)
    high = assign(db, 3)
    dans = assign(db, 4, "dan")
    co = assign(db, 4, source="co", partner=dans)
    db.execute("UPDATE assignment SET partner_id = ? WHERE id = ?", (co, dans))
    low_new = assign(db, 5)
    assigner.sync(db, cfg, now)
    states = {i: (get(db, i)["state"], get(db, i)["end_reason"]) for i in (high, dans, co)}
    assert states == {high: ("active", None), dans: ("active", None), co: ("active", None)}
    human_id = db.execute("SELECT id FROM assignment WHERE source = 'human'").fetchone()[0]
    assert reason(db, low_new) == [
        f"rule 5: alice is over the limit 3 after human assignment {human_id};"
        " dispatch before co, then lowest category share, then lowest current weight;"
        " dispatch, weight 0.5625"
    ]
    returned = db.execute(
        "SELECT subject FROM audit WHERE reason LIKE 'rule 5: alice is over%' ORDER BY id"
    ).fetchall()
    assert [int(r[0]) for r in returned] == [low_new, low_old]
    assert assigner.reviewers(db, cfg)[0]["free"] == 0


def test_rule_5_returns_the_lowest_share_first_and_maintainer_prs_last(
    db, cfg, add_pr, add_run, now
):
    cfg.simulate_no_assignments = False
    assigner.set_reviewer(db, cfg, "alice", queue_limit=3, timezone="UTC", paused=False, actor="a")
    add_pr(1, assignees=[human("alice")])
    add_pr(2, author="Bob", author_class="maintainer", size=9000)
    add_pr(3, author="c3", size=4000)
    add_pr(4, author="c4", size=0)
    add_run(2, type="enhancement", webgpu=False)
    add_run(3)
    add_run(4, type="enhancement", webgpu=False)
    maintainer, bug, enhancement = (assign(db, n) for n in (2, 3, 4))
    assigner.sync(db, cfg, now)
    assert get(db, enhancement)["end_reason"] == "returned"
    assert [get(db, i)["state"] for i in (maintainer, bug)] == ["active", "active"]
    add_pr(5, assignees=[human("alice")])
    assigner.sync(db, cfg, now)
    assert get(db, bug)["end_reason"] == "returned"
    assert get(db, maintainer)["state"] == "active"


def test_rule_5_returns_nothing_for_a_reviewed_human_assignment(db, cfg, add_pr, add_run, now):
    cfg.simulate_no_assignments = False
    assigner.set_reviewer(db, cfg, "alice", queue_limit=0, timezone="UTC", paused=False, actor="a")
    review = {"by": "alice", "at": "2026-12-15T06:00:00Z", "state": "APPROVED"}
    add_pr(1, assignees=[human("alice")], reviews=[review])
    add_pr(2)
    kept = assign(db, 2)
    assigner.sync(db, cfg, now)
    (h,) = db.execute("SELECT * FROM assignment WHERE source = 'human'").fetchall()
    assert (h["state"], h["active_since"]) == ("reviewed", "2026-12-15T00:00:00Z")
    assert reason(db, h["id"])[1] == "rule 2: review of alice at 2026-12-15T06:00:00Z"
    assert get(db, kept)["state"] == "active"


def test_rule_6_unassigned(db, cfg, add_pr, now):
    cfg.simulate_no_assignments = False
    add_pr(1, assignees=[human("bob")])
    gone = assign(db, 1, source="human")
    kept = assign(db, 1, "Bob", source="human")
    assigner.sync(db, cfg, now)
    assert (get(db, gone)["end_reason"], get(db, kept)["state"]) == ("unassigned", "active")
    assert reason(db, gone) == ["rule 6: alice is not an assignee of the PR"]
    # A bot assignee entry keeps the human assignment.
    add_pr(1, assignees=[human("bob") | {"by": "triage-bot", "human": False}])
    assigner.sync(db, cfg, now)
    assert get(db, kept)["state"] == "active"


def test_one_open_assignment_per_reviewer_case_ignored(db):
    assign(db, 1, "alice")
    with pytest.raises(sqlite3.IntegrityError):
        assign(db, 1, "ALICE")


def test_sync_rolls_back_on_error(db, cfg, add_pr, now):
    add_pr(1, state="closed")
    a = assign(db, 1)
    add_pr(2, reviews="not a list")
    assign(db, 2)
    with pytest.raises(TypeError):
        assigner.sync(db, cfg, now)
    assert get(db, a)["state"] == "active"
    assert not db.in_transaction
