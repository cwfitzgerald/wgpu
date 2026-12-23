import json
from collections import Counter
from datetime import UTC, datetime, timedelta

import pytest

import triage_assigner as assigner
from triage_assigner.dispatch import choose, waiting
from triage_core import store


def assignment_partner(db, assignment_id):
    return db.execute(
        "SELECT partner_id FROM assignment WHERE id = ?", (assignment_id,)
    ).fetchone()[0]


def row(db, dispatch_id):
    return db.execute("SELECT * FROM dispatch WHERE id = ?", (dispatch_id,)).fetchone()


def prs(add_pr, add_run, numbers, **over):
    for n in numbers:
        add_pr(n, **over)
        add_run(n)


SHARES = {
    "share_webgpu_bug": 2,
    "share_native_bug": 2,
    "share_webgpu_enhancement": 1,
    "share_native_enhancement": 1,
}


def pool_entry(number, category, weight=1):
    return {
        "repo": "o/r",
        "number": number,
        "author": "x",
        "category": category,
        "weight": weight,
    }


def test_maintainers_go_first_then_categories_by_share():
    # 100 WebGPU bugs and 1 PR of each other category: the count does not change the share.
    entries = [pool_entry(n, "webgpu_bug") for n in range(100)]
    entries += [
        pool_entry(100, "native_bug"),
        pool_entry(101, "webgpu_enhancement"),
        pool_entry(102, "native_enhancement"),
        pool_entry(103, "maintainer", 0.01),
        pool_entry(104, "maintainer", 0.01),
    ]
    categories = {e["number"]: e["category"] for e in entries}
    runs = 3000
    third = Counter()
    for seed in range(runs):
        picks = choose(entries, seed, 3, True, {}, SHARES)[1]
        assert {p["number"] for p in picks[:2]} == {103, 104}
        third[categories[picks[2]["number"]]] += 1
    for category, share in [
        ("webgpu_bug", 2 / 6),
        ("native_bug", 2 / 6),
        ("webgpu_enhancement", 1 / 6),
        ("native_enhancement", 1 / 6),
    ]:
        assert third[category] / runs == pytest.approx(share, abs=0.04)
    # An empty category gives its picks to the others, and each PR is picked once.
    picks = choose(entries, 1, 200, True, {}, SHARES)[1]
    assert sorted(p["number"] for p in picks) == list(range(105))


def test_picks_of_a_category_follow_the_weights():
    entries = [pool_entry(n, "webgpu_bug", w) for n, w in [(1, 1), (2, 2), (3, 5)]]
    runs = 4000
    first = Counter(
        choose(entries, seed, 1, True, {}, SHARES)[1][0]["number"] for seed in range(runs)
    )
    for number, share in [(1, 1 / 8), (2, 2 / 8), (3, 5 / 8)]:
        assert first[number] / runs == pytest.approx(share, abs=0.03)
    # Without replacement: after 3, 1 and 2 share the second place as 1 to 2.
    second = Counter()
    for seed in range(runs):
        picks = choose(entries, seed, 2, True, {}, SHARES)[1]
        if picks[0]["number"] == 3:
            second[picks[1]["number"]] += 1
    assert second[1] / second.total() == pytest.approx(1 / 3, abs=0.04)


def test_fill_takes_free_slots_without_replacement(db, cfg, add_pr, add_run, now):
    prs(add_pr, add_run, range(1, 6))
    first = row(db, assigner.dispatch(db, cfg, "Alice", "fill", "alice", now, seed=1))
    assert (first["reviewer"], first["kind"], first["wanted"], first["local_date"]) == (
        "alice",
        "fill",
        3,
        None,
    )
    picked = {p["number"] for p in json.loads(first["picks"])}
    assert len(picked) == 3
    assert len(json.loads(first["pool"])) == 5
    queue = assigner.queue(db, "alice")
    assert [(a["number"], a["source"], a["state"]) for a in queue] == [
        (p["number"], "dispatch", "active") for p in json.loads(first["picks"])
    ]
    # The queue is full, so a fill dispatch wants none; the picked PRs left the pool.
    assert row(db, assigner.dispatch(db, cfg, "alice", "fill", "alice", now))["wanted"] == 0
    other = row(db, assigner.dispatch(db, cfg, "Bob", "fill", "Bob", now))
    assert {e["number"] for e in json.loads(other["pool"])} == {1, 2, 3, 4, 5} - picked
    assert len(json.loads(other["picks"])) == 2


def test_one_more_also_over_the_limit(db, cfg, add_pr, add_run, now):
    prs(add_pr, add_run, range(1, 4))
    assigner.set_reviewer(db, cfg, "alice", queue_limit=0, timezone="UTC", paused=True, actor="a")
    one = row(db, assigner.dispatch(db, cfg, "alice", "one_more", "alice", now))
    assert (one["wanted"], len(json.loads(one["picks"]))) == (1, 1)
    assert assigner.reviewers(db, cfg)[0]["free"] == -1
    assert row(db, assigner.dispatch(db, cfg, "alice", "fill", "alice", now))["wanted"] == 0


def test_scheduled_wants_the_free_slots(db, cfg, add_pr, add_run, now):
    prs(add_pr, add_run, range(1, 3))
    d = row(db, assigner.dispatch(db, cfg, "Bob", "scheduled", "daemon", now))
    assert (d["wanted"], d["local_date"], len(json.loads(d["picks"]))) == (3, "2026-12-17", 2)


def test_never_the_authors_own_pr(db, cfg, add_pr, add_run, now):
    prs(add_pr, add_run, [1, 2], author="ALICE", author_class="maintainer")
    prs(add_pr, add_run, [3])
    for seed in range(20):
        d = row(db, assigner.dispatch(db, cfg, "alice", "one_more", "alice", now, seed=seed))
        assert [e["number"] for e in json.loads(d["pool"])] in ([3], [])
        db.execute("DELETE FROM assignment")
    assert assigner.queue(db, "alice") == []


def test_co_reviewer(db, cfg, add_pr, add_run, now):
    prs(add_pr, add_run, [1, 2, 3])
    d = row(db, assigner.dispatch(db, cfg, "dan", "fill", "dan", now, seed=5))
    assert json.loads(d["write_free"]) == {"alice": 3, "Bob": 3}
    # Most free slots, ties by login with case ignored.
    assert [p["co_reviewer"] for p in json.loads(d["picks"])] == ["alice", "Bob", "alice"]
    rows = db.execute("SELECT * FROM assignment ORDER BY id").fetchall()
    assert [(a["reviewer"], a["source"]) for a in rows] == [
        ("dan", "dispatch"),
        ("alice", "co"),
        ("dan", "dispatch"),
        ("Bob", "co"),
        ("dan", "dispatch"),
        ("alice", "co"),
    ]
    for main, co in zip(rows[::2], rows[1::2], strict=True):
        assert (main["partner_id"], co["partner_id"]) == (co["id"], main["id"])
        assert main["weight"] == co["weight"] is not None
    reasons = [
        a["reason"] for a in db.execute("SELECT reason FROM audit WHERE kind = 'assignment'")
    ]
    assert reasons[0].startswith(f"dispatch {d['id']} (fill): webgpu_bug, weight ")
    assert reasons[1].startswith(f"dispatch {d['id']} (fill): co-reviewer of assignment 1, as dan")
    assert [r["free"] for r in assigner.reviewers(db, cfg)] == [1, 2, 0]


def test_a_pick_with_no_free_co_reviewer_waits(db, cfg, add_pr, add_run, now):
    prs(add_pr, add_run, [1], author="alice", author_class="maintainer")
    prs(add_pr, add_run, [2])
    assigner.set_reviewer(db, cfg, "Bob", paused=True, actor="a")
    assigner.set_reviewer(db, cfg, "alice", queue_limit=0, actor="a")
    d = row(db, assigner.dispatch(db, cfg, "dan", "fill", "dan", now, seed=3))
    assert json.loads(d["write_free"]) == {"alice": 0}
    assert {p["co_reviewer"] for p in json.loads(d["picks"])} == {None}
    assert {(a["number"], a["partner_id"]) for a in db.execute("SELECT * FROM assignment")} == {
        (1, None),
        (2, None),
    }
    reason = db.execute("SELECT reason FROM audit WHERE kind = 'assignment'").fetchone()[0]
    assert reason.endswith("so it waits for a co-reviewer")
    # alice gets the waiting co-review of 2 before the pool, but not 1, which she wrote.
    prs(add_pr, add_run, [3])
    assigner.set_reviewer(db, cfg, "alice", queue_limit=3, actor="a")
    later = now + timedelta(days=1)
    d = row(db, assigner.dispatch(db, cfg, "alice", "fill", "alice", later, seed=3))
    two = db.execute("SELECT id FROM assignment WHERE number = 2").fetchone()[0]
    assert json.loads(d["picks"]) == [
        {"repo": "o/r", "number": 2, "co_of": two, "reviewer": "dan"},
        {"repo": "o/r", "number": 3, "co_reviewer": None},
    ]
    assert assigner.replay(d) == json.loads(d["picks"])
    co = db.execute("SELECT * FROM assignment WHERE reviewer = 'alice' AND number = 2").fetchone()
    assert (co["source"], co["partner_id"], co["dispatch_id"]) == ("co", two, d["id"])
    main = db.execute("SELECT active_since FROM assignment WHERE id = ?", (two,)).fetchone()[0]
    assert main == co["active_since"] == d["at"]
    assert assignment_partner(db, two) == co["id"]
    # 1 still waits: no other write reviewer is free.
    assert [a["number"] for a in waiting(db, cfg, "alice")] == []
    assert [a["number"] for a in waiting(db, cfg, "Bob")] == [1]


def test_replay_gives_the_same_picks(db, cfg, add_pr, add_run, now):
    prs(add_pr, add_run, range(1, 9))
    prs(add_pr, add_run, [9, 10], author="Bob", author_class="maintainer")
    assigner.set_reviewer(db, cfg, "alice", queue_limit=1, timezone="UTC", paused=False, actor="a")
    assigner.set_reviewer(db, cfg, "dan", queue_limit=6, timezone="UTC", paused=False, actor="a")
    co = row(db, assigner.dispatch(db, cfg, "dan", "fill", "dan", now))
    assert None in {p["co_reviewer"] for p in json.loads(co["picks"])}
    assigner.set_reviewer(db, cfg, "Bob", queue_limit=10, actor="a")
    write = row(db, assigner.dispatch(db, cfg, "Bob", "fill", "Bob", now))
    assert "co_of" in json.loads(write["picks"])[0]
    for d in (co, write):
        assert d["seed"] >= 0
        assert assigner.replay(d) == json.loads(d["picks"])
        for e in json.loads(d["pool"]):
            assert set(e) == {
                "repo",
                "number",
                "author",
                "run_id",
                "category",
                "weight",
                "factors",
                "inputs",
                "key",
            }


def test_replay_uses_the_seed(db, cfg, add_pr, add_run, now):
    prs(add_pr, add_run, range(1, 9))
    d = dict(row(db, assigner.dispatch(db, cfg, "alice", "fill", "alice", now, seed=1)))
    stored = json.loads(d["picks"])
    assert assigner.replay(d) == stored
    assert assigner.replay(d | {"seed": 2}) != stored
    # A dispatch from before the categories took the highest keys.
    pool = json.loads(d["pool"])
    old = [{k: v for k, v in e.items() if k != "category"} for e in pool]
    best = sorted(old, key=lambda e: -e["key"])[:3]
    replayed = assigner.replay(d | {"pool": json.dumps(old), "settings": "{}"})
    assert [p["number"] for p in replayed] == [e["number"] for e in best]


def test_replay_uses_the_stored_shares(db, cfg, add_pr, add_run, now):
    for n in range(1, 21):
        add_pr(n)
        add_run(n, type="bug" if n % 2 else "enhancement", webgpu=n % 4 < 2)
    shares = {"share_webgpu_bug": 50, "share_native_bug": 9, "share_native_enhancement": 3}
    assigner.set_settings(db, shares, "a")
    d = dict(row(db, assigner.dispatch(db, cfg, "alice", "fill", "alice", now, seed=1)))
    assigner.set_settings(db, dict.fromkeys(SHARES, 1), "a")
    assert len({e["category"] for e in json.loads(d["pool"])}) == 4
    equal = json.dumps(json.loads(d["settings"]) | dict.fromkeys(SHARES, 1))
    seeds = [d | {"seed": n} for n in range(20)]
    assert any(assigner.replay(x) != assigner.replay(x | {"settings": equal}) for x in seeds)
    assert assigner.replay(d) == json.loads(d["picks"])


def test_dispatch_stores_the_excluded_prs(db, cfg, add_pr, add_run, now):
    prs(add_pr, add_run, [1])
    prs(add_pr, add_run, [2], author="Alice", author_class="maintainer")
    add_pr(3)
    add_pr(4, draft=1)
    d = row(db, assigner.dispatch(db, cfg, "alice", "one_more", "alice", now, seed=1))
    assert [e["number"] for e in json.loads(d["pool"])] == [1]
    assert json.loads(d["excluded"]) == [
        {"repo": "o/r", "number": 2, "reason": "own PR"},
        {"repo": "o/r", "number": 3, "reason": "no ok run"},
    ]
    other = row(db, assigner.dispatch(db, cfg, "Bob", "one_more", "Bob", now, seed=1))
    assert json.loads(other["excluded"]) == [
        {"repo": "o/r", "number": 1, "reason": "active assignment of alice"},
        {"repo": "o/r", "number": 3, "reason": "no ok run"},
    ]


def test_dispatch_refuses_and_rolls_back(db, cfg, add_pr, add_run, now):
    prs(add_pr, add_run, [1])
    with pytest.raises(ValueError):
        assigner.dispatch(db, cfg, "zed", "fill", "zed", now)
    with pytest.raises(ValueError):
        assigner.dispatch(db, cfg, "alice", "more", "alice", now)
    assigner.dispatch(db, cfg, "alice", "scheduled", "daemon", now)
    assert db.execute("SELECT count(*) FROM dispatch").fetchone()[0] == 1
    assert db.execute("SELECT count(*) FROM assignment").fetchone()[0] == 1
    assert not db.in_transaction


def test_scheduled_dispatch_checks_in_its_transaction(db, cfg, now):
    # `now` is 12:00 UTC: 12:00 for alice and 07:00 for dan.
    assert assigner.dispatch(db, cfg, "alice", "scheduled", "daemon", now) is not None
    assert assigner.dispatch(db, cfg, "alice", "scheduled", "daemon", now) is None
    # A new time zone gives the same local date: no second dispatch and no UNIQUE error.
    assigner.set_reviewer(db, cfg, "alice", timezone="Europe/Paris", actor="a")
    assert assigner.dispatch(db, cfg, "alice", "scheduled", "daemon", now) is None
    assigner.set_reviewer(db, cfg, "dan", paused=True, actor="a")
    assert assigner.dispatch(db, cfg, "dan", "scheduled", "daemon", now) is None
    # A pause that ended before each day of this test.
    db.execute("UPDATE reviewer SET paused = 0, resumed_at = '2026-12-01T00:00:00Z'")
    # The dispatch of the 16th is late, and that of the 17th is not due before the hour.
    assigner.set_settings(db, {"dispatch_hour": 8}, "a")
    late = assigner.dispatch(db, cfg, "dan", "scheduled", "daemon", now)
    assert row(db, late)["local_date"] == "2026-12-16"
    assert assigner.dispatch(db, cfg, "dan", "scheduled", "daemon", now) is None
    assigner.set_settings(db, {"dispatch_hour": 7}, "a")
    today = assigner.dispatch(db, cfg, "dan", "scheduled", "daemon", now)
    assert row(db, today)["local_date"] == "2026-12-17"
    assert db.execute("SELECT count(*) FROM dispatch").fetchone()[0] == 3
    assert not db.in_transaction


@pytest.mark.parametrize(
    "schedule, days",
    [
        ("daily", [14, 15, 16, 17, 18, 19, 20, 21]),
        ("weekdays", [14, 15, 16, 17, 18, 21]),
        ("twice a week", [14, 17, 21]),
        ("weekly", [14, 21]),
        ("never", []),
    ],
)
def test_scheduled_dispatch_on_the_days_of_the_schedule(db, cfg, schedule, days):
    # Each hour from Monday 2026-12-14 at 03:00, the dispatch hour, to the next Monday.
    assigner.set_reviewer(db, cfg, "alice", schedule=schedule, actor="a")
    start = datetime(2026, 12, 14, 3, tzinfo=UTC)
    hours = [start + timedelta(hours=n) for n in range(7 * 24 + 1)]
    ran = [at for at in hours if assigner.dispatch(db, cfg, "alice", "scheduled", "daemon", at)]
    assert ran == [datetime(2026, 12, day, 3, tzinfo=UTC) for day in days]


def test_a_missed_scheduled_dispatch_runs_once_and_late(db, cfg):
    def run(day, hour):
        at = datetime(2026, 12, day, hour, tzinfo=UTC)
        i = assigner.dispatch(db, cfg, "alice", "scheduled", "daemon", at)
        return i and row(db, i)["local_date"]

    assigner.set_reviewer(db, cfg, "alice", schedule="weekly", actor="a")
    assert run(7, 3) == "2026-12-07"
    # Monday the 14th is missed. The next Monday keeps its dispatch.
    assert run(16, 1) == "2026-12-14"
    assert (run(16, 5), run(21, 2), run(21, 3)) == (None, None, "2026-12-21")
    # Several missed days give one dispatch.
    assigner.set_reviewer(db, cfg, "alice", schedule="daily", actor="a")
    assert (run(25, 9), run(25, 10)) == ("2026-12-25", None)


@pytest.mark.parametrize(
    "off, on",
    [({"paused": True}, {"paused": False}), ({"schedule": "never"}, {"schedule": "weekly"})],
)
def test_no_late_dispatch_for_a_day_of_a_pause(db, cfg, monkeypatch, off, on):
    def ran(day, hour):
        at = datetime(2026, 12, day, hour, tzinfo=UTC)
        return assigner.dispatch(db, cfg, "alice", "scheduled", "daemon", at) is not None

    def change(day, hour, **fields):
        monkeypatch.setattr(store, "now", lambda: datetime(2026, 12, day, hour, tzinfo=UTC))
        assigner.set_reviewer(db, cfg, "alice", actor="a", **fields)

    change(8, 0, schedule="weekly")
    assert ran(8, 0)
    # The pause ends on a Wednesday, after the Monday of its schedule.
    change(9, 0, **off)
    assert not ran(14, 3)
    change(16, 0, **on)
    # Another change does not move the end of the pause.
    change(21, 4, queue_limit=5)
    assert (ran(16, 1), ran(21, 2), ran(21, 5)) == (False, False, True)
    # A pause that ends before the hour of the day does not stop its dispatch.
    change(22, 0, **off)
    change(28, 2, **on)
    assert ran(28, 3)


def test_scheduled_dispatches_once_per_local_date(db, cfg):
    before = datetime(2026, 12, 16, 3, tzinfo=UTC)
    assert len(assigner.scheduled_dispatches(db, cfg, before)) == 3
    at = datetime(2026, 12, 17, 2, tzinfo=UTC)
    # alice (UTC) is at 02:00, Bob (Tokyo) at 11:00, dan (New York) at 21:00 of 2026-12-16.
    ids = assigner.scheduled_dispatches(db, cfg, at)
    assert [(row(db, i)["reviewer"], row(db, i)["local_date"]) for i in ids] == [
        ("dan", "2026-12-16"),
        ("Bob", "2026-12-17"),
    ]
    assert assigner.scheduled_dispatches(db, cfg, at) == []
    later = datetime(2026, 12, 17, 3, tzinfo=UTC)
    ids = assigner.scheduled_dispatches(db, cfg, later)
    assert [(row(db, i)["reviewer"], row(db, i)["actor"]) for i in ids] == [("alice", "daemon")]
    assigner.set_reviewer(
        db, cfg, "dan", queue_limit=3, timezone="America/New_York", paused=True, actor="a"
    )
    ids = assigner.scheduled_dispatches(db, cfg, datetime(2026, 12, 18, 12, tzinfo=UTC))
    assert sorted(row(db, i)["reviewer"] for i in ids) == ["Bob", "alice"]


def test_scheduled_dispatches_share_the_co_reviews(db, cfg, add_pr, add_run, now):
    """The reviewer with no write access goes first, so each of its picks has a co-reviewer."""
    prs(add_pr, add_run, range(1, 21))
    orders = {tuple(r["login"] for r in assigner.dispatch_order(db, cfg)) for _ in range(99)}
    assert orders == {("dan", "alice", "Bob"), ("dan", "Bob", "alice")}
    ids = assigner.scheduled_dispatches(db, cfg, now)
    picks = [p for i in ids for p in json.loads(row(db, i)["picks"])]
    assert len(picks) == 6 and not any("co_of" in p for p in picks)
    co = db.execute("SELECT reviewer FROM assignment WHERE source = 'co' ORDER BY reviewer")
    assert [a[0] for a in co] == ["alice", "alice", "Bob"]


def test_no_co_review_of_a_pr_that_waits_on_its_author(db, cfg, add_pr, add_run, now):
    prs(add_pr, add_run, [1])
    for login in ("alice", "Bob"):
        assigner.set_reviewer(db, cfg, login, paused=True, actor="a")
    assigner.assign(db, cfg, "o/r", 1, "dan", "a", now)
    assert [a["number"] for a in waiting(db, cfg, "alice")] == [1]
    review = {"by": "dan", "at": "2026-12-17T13:00:00Z", "state": "CHANGES_REQUESTED", "head": "h"}
    add_pr(1, reviews=[review])
    assert waiting(db, cfg, "alice") == []
    add_pr(1, reviews=[review], requests=[{"reviewer": "dan", "at": "2026-12-17T14:00:00Z"}])
    assert [a["number"] for a in waiting(db, cfg, "alice")] == [1]


def test_scheduled_dispatches_on_a_dst_day(db, cfg):
    # On 2026-03-08 New York skips 02:00 to 03:00 local time, at 07:00 UTC.
    assigner.set_settings(db, {"dispatch_hour": 2}, "alice")

    def dans(at):
        ids = assigner.scheduled_dispatches(db, cfg, at)
        return [row(db, i)["local_date"] for i in ids if row(db, i)["reviewer"] == "dan"]

    assert dans(datetime(2026, 3, 7, 23, tzinfo=UTC)) == ["2026-03-07"]
    assert dans(datetime(2026, 3, 8, 6, 59, tzinfo=UTC)) == []
    assert dans(datetime(2026, 3, 8, 7, tzinfo=UTC)) == ["2026-03-08"]
    assert dans(datetime(2026, 3, 8, 23, tzinfo=UTC)) == []
