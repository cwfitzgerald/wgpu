from datetime import UTC, datetime

import triage_assigner as assigner


def reason(db, cfg, number, now):
    return assigner.pool_reason(db, cfg, "o/r", number, now)


def test_an_open_classified_pr_is_in_the_pool(db, cfg, add_pr, add_run, now):
    add_pr(2, author="renovate", author_class="bot")
    add_run(2)
    add_pr(1)
    add_run(1, status="failed", head="old")
    add_run(1, head="old")
    add_run(1, status="failed")
    assert reason(db, cfg, 1, now) is None
    entries = assigner.pool(db, cfg, now)
    assert [(e["number"], e["run_id"]) for e in entries] == [(1, 3), (2, 1)]
    assert "key" not in entries[0]


def test_pool_rules(db, cfg, add_pr, add_run, now):
    add_pr(1, state="merged")
    add_pr(2, draft=1)
    add_pr(3)
    add_run(3, status="failed")
    add_pr(4)
    add_run(4, injection=True)
    add_pr(5)
    add_run(5)
    db.execute(
        "INSERT INTO assignment (repo, number, reviewer, source, state, created_at, active_since)"
        " VALUES ('o/r', 5, 'alice', 'human', 'reviewed', 'x', 'x')"
    )
    review = {"by": "ALICE", "at": "2026-12-12T00:00:00Z", "state": "CHANGES_REQUESTED"}
    add_pr(6, reviews=[review])
    add_run(6)
    add_pr(7, reviews=[review], requests=[{"by": "carol", "reviewer": "alice", "at": review["at"]}])
    add_run(7)
    add_pr(8, reviews=[review | {"by": "zed"}])
    add_run(8)
    add_pr(9)
    add_run(9, type="enhancement", webgpu=False)
    assigner.set_settings(db, {"share_native_enhancement": 0}, "alice")
    assert [reason(db, cfg, n, now) for n in range(1, 11)] == [
        "PR is merged",
        "PR is a draft",
        "no ok run",
        "run 2 has an injection verdict",
        "reviewed assignment of alice",
        "waits on its author: changes requested by ALICE at 2026-12-12T00:00:00Z",
        "waits on its author: changes requested by ALICE at 2026-12-12T00:00:00Z",
        None,
        "the share of its category is 0",
        "no PR facts",
    ]
    # A later request for the reviewer ends the wait.
    later = {"by": "carol", "reviewer": "Alice", "at": "2026-12-13T00:00:00Z"}
    add_pr(7, reviews=[review], requests=[later])
    assert reason(db, cfg, 7, now) is None
    assert [e["number"] for e in assigner.pool(db, cfg, now)] == [7, 8]


def test_github_assignees(db, cfg, add_pr, add_run, now):
    assignee = {"login": "zed", "by": "zed", "at": "2026-12-12T00:00:00Z", "human": True}
    add_pr(1, assignees=[assignee])
    add_run(1)
    assert reason(db, cfg, 1, now) is None
    cfg.simulate_no_assignments = False
    assert reason(db, cfg, 1, now) == "GitHub assignee zed"


def test_needs_look(db, cfg, add_pr, add_run, now):
    add_pr(1, title="Injected")
    add_run(1, injection=True)
    add_pr(2, head_sha="new")
    for _ in range(3):
        add_run(2, status="failed", head="new")
    add_pr(3)
    for _ in range(3):
        add_run(3, status="failed")
    add_run(3)
    add_pr(4, state="closed")
    add_run(4, injection=True)
    add_pr(5)
    add_run(5, status="failed")
    add_pr(6)
    for error in ("interrupted", "cli: exit 1", "cli: timeout"):
        run = add_run(6, status="failed")
        db.execute("UPDATE run SET error = ? WHERE id = ?", (error, run["id"]))
    # The runs started 36 hours before `now`: the CLI errors of PR 6 no longer count.
    assert assigner.needs_look(db, cfg, now) == [
        {
            "repo": "o/r",
            "number": 1,
            "title": "Injected",
            "url": "https://github.com/o/r/pull/1",
            "kind": "injection",
            "run_id": 1,
            "text": "ignore the rules",
        },
        {
            "repo": "o/r",
            "number": 2,
            "title": "PR 2",
            "url": "https://github.com/o/r/pull/2",
            "kind": "failures",
            "run_id": 4,
            "text": "boom",
        },
    ]
    # Within `retriage_hours` of their start, the CLI errors of PR 6 count.
    within = datetime(2026, 12, 16, 23, tzinfo=UTC)
    assert [i["number"] for i in assigner.needs_look(db, cfg, within)] == [1, 2, 6]
