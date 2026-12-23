import json

import pytest

import triage_assigner as assigner
from triage_core.config import Reviewer


def audits(db, kind):
    return db.execute("SELECT * FROM audit WHERE kind = ? ORDER BY id", (kind,)).fetchall()


def test_init_inserts_missing_values_and_never_overwrites(db, cfg):
    assert assigner.settings(db)["size_half"] == 400
    assert len(audits(db, "setting")) == len(cfg.defaults)
    first = audits(db, "reviewer")[0]
    assert (first["actor"], first["subject"], first["old"]) == ("config", "alice", None)
    assert json.loads(first["new"]) == {
        "queue_limit": 3,
        "timezone": "UTC",
        "paused": False,
        "theme": "system",
        "schedule": "daily",
    }

    assigner.set_settings(db, {"size_half": 100}, "alice")
    assigner.set_settings(db, {"queue_limit": 5}, "alice")
    cfg.defaults["size_half"] = 999
    cfg.defaults["new_setting"] = 2
    cfg.reviewers.append(Reviewer("ALICE", 4, timezone="Europe/Paris"))
    cfg.reviewers.append(Reviewer("erin", 5))
    assigner.init(db, cfg)
    assert assigner.settings(db)["size_half"] == 100
    assert assigner.settings(db)["new_setting"] == 2
    rows = db.execute("SELECT login, queue_limit, timezone FROM reviewer ORDER BY login")
    # A new row gets the current `queue_limit` setting; a row that exists does not change.
    assert [tuple(r) for r in rows] == [
        ("alice", 3, "UTC"),
        ("Bob", 3, "Asia/Tokyo"),
        ("dan", 3, "America/New_York"),
        ("erin", 5, "America/New_York"),
    ]
    assert len(audits(db, "setting")) == len(cfg.defaults) + 2
    assert audits(db, "reviewer")[-1]["subject"] == "erin"


def test_set_settings(db):
    assigner.set_settings(db, {"share_native_bug": 0}, "alice")
    assigner.set_settings(db, {"dispatch_hour": "23"}, "alice")
    assigner.set_settings(db, {"expire_days": 7.0}, "alice")
    assigner.set_settings(db, {"max_session_percent": "100", "max_weekly_percent": 1}, "alice")
    assigner.set_settings(db, {"wait_cap": 2.5}, "alice")
    s = assigner.settings(db)
    assert (s["max_session_percent"], s["max_weekly_percent"]) == (100, 1)
    assert (s["share_native_bug"], s["dispatch_hour"], s["expire_days"], s["wait_cap"]) == (
        0,
        23,
        7,
        2.5,
    )
    last = audits(db, "setting")[-1]
    assert (last["actor"], last["subject"], last["old"], last["new"]) == (
        "alice",
        "wait_cap",
        "3.0",
        "2.5",
    )
    bad = [
        ("nope", 1),
        ("share_native_bug", -1),
        ("size_half", 0),
        ("author_floor", -0.5),
        ("dispatch_hour", 24),
        ("dispatch_hour", 2.5),
        ("expire_days", -1),
        ("wait_days", "nan"),
        ("wait_days", "x"),
        ("wait_days", True),
        ("author_floor", 1.5),
        ("size_floor", -0.1),
        ("size_floor", 1.5),
        ("queue_limit", 51),
        ("queue_limit", 2.5),
        ("max_session_percent", 0),
        ("max_session_percent", 80.5),
        ("max_weekly_percent", 101),
    ]
    for key, value in bad:
        with pytest.raises(ValueError):
            assigner.set_settings(db, {key: value}, "alice")
    assert assigner.settings(db) == s


def test_set_settings_is_one_change_and_audits_changed_keys(db):
    before = assigner.settings(db)
    rows = len(audits(db, "setting"))
    with pytest.raises(ValueError, match="dispatch_hour must be an integer 0 to 23"):
        assigner.set_settings(db, {"size_half": 100, "dispatch_hour": 24}, "alice")
    assert assigner.settings(db) == before and len(audits(db, "setting")) == rows
    changed = assigner.set_settings(
        db, {"size_half": "100", "wait_cap": 3, "dispatch_hour": 5}, "a"
    )
    assert changed == ["size_half", "dispatch_hour"]
    assert [r["subject"] for r in audits(db, "setting")[rows:]] == changed


def test_limits_match_the_checks():
    keys = ("dispatch_hour", "share_webgpu_bug", "author_floor", "size_half", "expire_days")
    for key in (*keys, "size_floor", "max_session_percent", "max_weekly_percent"):
        lim = assigner.limit(key)
        assert assigner.check_setting(key, lim.low + (1 if lim.above else 0)) is not None
        if not lim.above:
            assert assigner.check_setting(key, lim.low) == lim.low
        with pytest.raises(ValueError):
            assigner.check_setting(key, lim.low - 1 if not lim.above else lim.low)
        if lim.high is not None:
            assert assigner.check_setting(key, lim.high) == lim.high
            with pytest.raises(ValueError):
                assigner.check_setting(key, lim.high + 1)


@pytest.mark.parametrize(
    "key,value",
    [
        ("size_half", 0),
        ("author_floor", 1.5),
        ("dispatch_hour", 24),
        ("wait_cap", True),
        ("queue_limit", -1),
        ("expire_days", 10**9),
    ],
)
def test_init_refuses_bad_defaults(cfg, db, key, value):
    cfg.defaults[key] = value
    with pytest.raises(ValueError, match=f"\\[defaults\\] in the config: {key} must"):
        assigner.init(db, cfg)
    assert not db.in_transaction


def test_init_stores_the_checked_value(cfg, db):
    db.execute("DELETE FROM setting")
    db.execute("DELETE FROM reviewer")
    cfg.defaults["queue_limit"] = 3.0
    assigner.init(db, cfg)
    stored = db.execute("SELECT value FROM setting WHERE key = 'queue_limit'").fetchone()[0]
    limits = [r[0] for r in db.execute("SELECT queue_limit FROM reviewer")]
    assert stored == "3" and limits == [3, 3, 3] and all(type(x) is int for x in limits)


def test_reviewers_and_set_reviewer(db, cfg):
    db.execute(
        "INSERT INTO assignment (repo, number, reviewer, source, state, created_at, active_since)"
        " VALUES ('o/r', 1, 'ALICE', 'human', 'active', 'x', 'x'),"
        " ('o/r', 2, 'alice', 'human', 'reviewed', 'x', 'x')"
    )
    alice = assigner.reviewers(db, cfg)[0]
    assert alice == {
        "login": "alice",
        "queue_limit": 3,
        "timezone": "UTC",
        "paused": False,
        "theme": "system",
        "schedule": "daily",
        "resumed_at": "",
        "write": True,
        "active": 1,
        "free": 2,
    }
    assert [r["reviewer"] for r in assigner.queue(db, "Alice")] == ["ALICE", "alice"]

    assigner.set_reviewer(
        db, cfg, "ALICE", queue_limit=0, timezone="Europe/Paris", paused=True, actor="alice"
    )
    alice = assigner.reviewers(db, cfg)[0]
    assert (alice["queue_limit"], alice["timezone"], alice["paused"], alice["free"]) == (
        0,
        "Europe/Paris",
        True,
        -1,
    )
    last = audits(db, "reviewer")[-1]
    assert (last["actor"], last["subject"]) == ("alice", "alice")
    assert json.loads(last["old"]) == {
        "queue_limit": 3,
        "timezone": "UTC",
        "paused": False,
        "theme": "system",
        "schedule": "daily",
    }
    for login, limit, tz in [
        ("zed", 3, "UTC"),
        ("alice", 51, "UTC"),
        ("alice", -1, "UTC"),
        ("alice", 2.5, "UTC"),
        ("alice", 3, "Mars/Base"),
        ("alice", 3, "../etc"),
    ]:
        with pytest.raises(ValueError):
            assigner.set_reviewer(
                db, cfg, login, queue_limit=limit, timezone=tz, paused=False, actor="a"
            )


def test_set_reviewer_changes_only_the_given_fields(db, cfg):
    # Two saves of one field each, as `/me` sends them: both hold.
    assigner.set_reviewer(db, cfg, "alice", timezone="Asia/Tokyo", actor="alice")
    assigner.set_reviewer(db, cfg, "alice", paused=True, actor="alice")
    alice = assigner.reviewer(db, cfg, "alice")
    assert (alice["queue_limit"], alice["timezone"], alice["paused"]) == (3, "Asia/Tokyo", True)
    rows = audits(db, "reviewer")
    assert [json.loads(r["new"]) for r in rows[-2:]] == [
        {
            "queue_limit": 3,
            "timezone": "Asia/Tokyo",
            "paused": False,
            "theme": "system",
            "schedule": "daily",
        },
        {
            "queue_limit": 3,
            "timezone": "Asia/Tokyo",
            "paused": True,
            "theme": "system",
            "schedule": "daily",
        },
    ]
    # No change writes no audit row; a value that is not valid changes nothing.
    assigner.set_reviewer(db, cfg, "alice", paused=True, actor="alice")
    with pytest.raises(ValueError):
        assigner.set_reviewer(db, cfg, "alice", queue_limit=51, paused=False, actor="alice")
    assert len(audits(db, "reviewer")) == len(rows)
    assert assigner.reviewer(db, cfg, "alice")["paused"] is True


def test_init_adds_the_later_columns_to_an_old_reviewer_table(db, cfg):
    db.execute("ALTER TABLE reviewer DROP COLUMN theme")
    db.execute("ALTER TABLE reviewer DROP COLUMN schedule")
    db.execute("ALTER TABLE reviewer DROP COLUMN resumed_at")
    before = [tuple(r) for r in db.execute("SELECT * FROM reviewer")]
    for _ in range(2):
        assigner.init(db, cfg)
        rows = [tuple(r) for r in db.execute("SELECT * FROM reviewer")]
        assert rows == [(*r, "system", "daily", "") for r in before]


def test_theme(db, cfg):
    assigner.set_reviewer(db, cfg, "alice", theme="dark", actor="alice")
    assert [r["theme"] for r in assigner.reviewers(db, cfg)] == ["dark", "system", "system"]
    with pytest.raises(ValueError):
        assigner.set_reviewer(db, cfg, "alice", theme="blue", actor="alice")
