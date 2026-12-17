import json

import pytest

import triage_assigner as assigner
from triage_overseer.config import Reviewer


def audits(db, kind):
    return db.execute("SELECT * FROM audit WHERE kind = ? ORDER BY id", (kind,)).fetchall()


def test_init_inserts_missing_values_and_never_overwrites(db, cfg):
    assert assigner.settings(db)["size_half"] == 400
    assert len(audits(db, "setting")) == len(cfg.defaults)
    first = audits(db, "reviewer")[0]
    assert (first["actor"], first["subject"], first["old"]) == ("config", "alice", None)
    assert json.loads(first["new"]) == {"queue_limit": 3, "timezone": "UTC", "paused": False}

    assigner.set_setting(db, "size_half", 100, "alice")
    cfg.defaults["size_half"] = 999
    cfg.defaults["new_knob"] = 2
    cfg.reviewers.append(Reviewer("ALICE", limit=9))
    cfg.reviewers.append(Reviewer("erin"))
    assigner.init(db, cfg)
    assert assigner.settings(db)["size_half"] == 100
    assert assigner.settings(db)["new_knob"] == 2
    logins = [r["login"] for r in db.execute("SELECT login FROM reviewer ORDER BY login")]
    assert logins == ["alice", "Bob", "dan", "erin"]
    assert len(audits(db, "setting")) == len(cfg.defaults) + 1
    assert audits(db, "reviewer")[-1]["subject"] == "erin"


def test_set_setting(db):
    assigner.set_setting(db, "tier_native_bug", 0, "alice")
    assigner.set_setting(db, "draw_hour", "23", "alice")
    assigner.set_setting(db, "expire_days", 7.0, "alice")
    assigner.set_setting(db, "wait_cap", 2.5, "alice")
    s = assigner.settings(db)
    assert (s["tier_native_bug"], s["draw_hour"], s["expire_days"], s["wait_cap"]) == (
        0,
        23,
        7,
        2.5,
    )
    last = audits(db, "setting")[-1]
    assert (last["actor"], last["subject"], last["old"], last["new"]) == (
        "alice",
        "wait_cap",
        "3",
        "2.5",
    )
    bad = [
        ("nope", 1),
        ("tier_native_bug", -1),
        ("size_half", 0),
        ("author_floor", -0.5),
        ("draw_hour", 24),
        ("draw_hour", 2.5),
        ("expire_days", -1),
        ("wait_days", "nan"),
        ("wait_days", "x"),
        ("wait_days", True),
        ("author_floor", 1.5),
    ]
    for key, value in bad:
        with pytest.raises(ValueError):
            assigner.set_setting(db, key, value, "alice")
    assert assigner.settings(db) == s


@pytest.mark.parametrize(
    "key,value",
    [("size_half", 0), ("author_floor", 1.5), ("draw_hour", 24), ("wait_cap", True)],
)
def test_init_refuses_bad_defaults(cfg, db, key, value):
    cfg.defaults[key] = value
    with pytest.raises(ValueError, match=f"\\[defaults\\] in the config: {key} must"):
        assigner.init(db, cfg)
    assert not db.in_transaction


def test_init_refuses_a_bad_limit(cfg, db):
    cfg.reviewers.append(Reviewer("erin", limit=51))
    with pytest.raises(ValueError, match="erin"):
        assigner.init(db, cfg)
    assert db.execute("SELECT count(*) FROM reviewer").fetchone()[0] == 3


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
    assert json.loads(last["old"]) == {"queue_limit": 3, "timezone": "UTC", "paused": False}
    for login, limit, tz in [
        ("zed", 3, "UTC"),
        ("alice", 51, "UTC"),
        ("alice", -1, "UTC"),
        ("alice", 2.0, "UTC"),
        ("alice", 3, "Mars/Base"),
        ("alice", 3, "../etc"),
    ]:
        with pytest.raises(ValueError):
            assigner.set_reviewer(
                db, cfg, login, queue_limit=limit, timezone=tz, paused=False, actor="a"
            )
