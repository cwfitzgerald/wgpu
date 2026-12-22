"""The review of one PR from its dispatch to its merge, one sync after each event on GitHub."""

from datetime import UTC, datetime

import pytest

import triage_assigner as assigner


@pytest.fixture
def cycle(db, cfg, add_pr, add_run):
    """Return `event(day, **changes)`: change PR 1, sync, and give the state of alice's assignment
    and alice's active count. `review` and `request` add an event of that day.
    """
    facts = {"reviews": [], "requests": []}
    add_pr(1)
    add_run(1)
    assigner.assign(db, cfg, "o/r", 1, "alice", "alice", datetime(2026, 12, 11, tzinfo=UTC))

    def event(day, review=None, request=None, **changes):
        at = f"2026-12-{day}T12:00:00Z"
        if review:
            facts["reviews"].append({"by": "alice", "at": at, "state": review, "head": "h"})
        if request:
            facts["requests"].append({"by": "carol", "reviewer": request, "at": at})
        facts.update(changes)
        add_pr(1, **facts)
        assigner.sync(db, cfg, datetime(2026, 12, day, 13, tzinfo=UTC))
        row = db.execute("SELECT * FROM assignment").fetchone()
        return row["state"], assigner.reviewers(db, cfg)[0]["active"]

    return event


def test_changes_then_a_new_request_then_approval(cycle):
    assert cycle(12) == ("active", 1)
    assert cycle(13, review="CHANGES_REQUESTED") == ("reviewed", 0)
    assert cycle(14, head_sha="new") == ("reviewed", 0)
    assert cycle(15, request="alice") == ("active", 1)
    assert cycle(16, review="APPROVED") == ("reviewed", 0)
    assert cycle(17, state="merged") == ("ended", 0)


def test_a_draft_keeps_its_reviewer_and_uses_no_slot(cycle):
    assert cycle(12, draft=1) == ("active", 0)
    assert cycle(13, draft=0) == ("active", 1)
    assert cycle(14, review="CHANGES_REQUESTED") == ("reviewed", 0)
    assert cycle(15, draft=1) == ("reviewed", 0)
    assert cycle(16, draft=0, request="alice") == ("active", 1)


def test_a_draft_does_not_expire(cycle, db):
    assigner.set_settings(db, {"expire_days": 3}, "alice")
    assert cycle(16, draft=1) == ("active", 0)
    assert cycle(17, draft=0, ready_at="2026-12-17T12:00:00Z") == ("active", 1)
    assert cycle(21) == ("ended", 0)


def test_a_comment_after_a_request_for_changes_still_waits_on_the_author(db, cfg, add_pr, add_run):
    reviews = [
        {"by": "alice", "at": f"2026-12-{day}T12:00:00Z", "state": state, "head": "h"}
        for day, state in ((12, "CHANGES_REQUESTED"), (13, "COMMENTED"))
    ]
    add_pr(1, reviews=reviews)
    add_run(1)
    reason = assigner.pool_reason(db, cfg, "o/r", 1, datetime(2026, 12, 14, tzinfo=UTC))
    assert reason == "waits on its author: changes requested by alice at 2026-12-12T12:00:00Z"
