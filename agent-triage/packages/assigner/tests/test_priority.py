import pytest

import triage_assigner as assigner


def entry(db, cfg, pr, run, now):
    return assigner.priority(pr, run, assigner.settings(db), now, assigner.rank(db, pr), cfg)


def test_factors_with_the_default_settings(db, cfg, add_pr, add_run, now):
    pr = add_pr(1)
    e = entry(db, cfg, pr, add_run(1), now)
    assert e["factors"] == {"size": 0.5, "author": 0.75, "concurrency": 1, "wait": 1.5}
    assert e["weight"] == pytest.approx(0.5 * 0.75 * 1.5)
    assert e["inputs"] == {
        "author_class": "contributor",
        "author_merged": 3,
        "size": 400,
        "rank": 1,
        "ready_at": "2026-12-10T12:00:00Z",
        "days": 7.0,
        "type": "bug",
        "type_source": "model",
        "impact": "webgpu",
        "impact_source": "model",
        "disagrees": False,
    }
    assert (e["repo"], e["number"], e["author"], e["run_id"]) == ("o/r", 1, "carol", 1)


def test_categories(db, cfg, add_pr, add_run, now):
    pr = add_pr(1)
    cases = {
        ("bug", True): "webgpu_bug",
        ("enhancement", True): "webgpu_enhancement",
        ("bug", False): "native_bug",
        ("enhancement", False): "native_enhancement",
    }
    for (kind, webgpu), category in cases.items():
        run = add_run(1, type=kind, webgpu=webgpu)
        assert entry(db, cfg, pr, run, now)["category"] == category
    maintainer = add_pr(2, author="alice", author_class="maintainer", author_merged=0)
    run = add_run(2, type="enhancement", webgpu=False)
    e = entry(db, cfg, maintainer, run, now)
    assert (e["category"], e["factors"]["author"]) == ("maintainer", 1)


def test_author_concurrency_and_wait(db, cfg, add_pr, add_run, now):
    new = add_pr(1, author_merged=0, ready_at="2026-12-17T12:00:00Z")
    run = add_run(1)
    e = entry(db, cfg, new, run, now)
    assert e["factors"]["author"] == 0.5
    assert e["factors"]["wait"] == 1
    assert e["inputs"]["rank"] == 1
    old = add_pr(2, ready_at="2026-10-01T00:00:00Z")
    add_pr(3, ready_at="2026-10-01T00:00:00Z")
    add_pr(4, ready_at="2026-10-01T00:00:00Z", draft=1)
    add_pr(5, ready_at="2026-10-01T00:00:00Z", author="CAROL")
    assert entry(db, cfg, old, run, now)["factors"]["wait"] == 3
    # Rank by ready time, then number; the draft does not count; the case of the login does not.
    e = entry(db, cfg, new, run, now)
    assert e["inputs"]["rank"] == 4
    assert e["factors"]["concurrency"] == pytest.approx(1 / (1 + 3 / 2))
    bot = add_pr(6, author="renovate", author_class="bot", author_merged=None, size=1200)
    e = entry(db, cfg, bot, run, now)
    assert (e["factors"]["author"], e["factors"]["concurrency"], e["category"]) == (
        1,
        1,
        "webgpu_bug",
    )
    assert e["factors"]["size"] == 0.25


def test_human_label_wins_and_disagrees(db, cfg, add_pr, add_run, now):
    # Labels compare by `label_key`.
    labels = [
        {"name": "Type:  Enhancement", "by": "alice", "human": True},
        {"name": "impact: webgpu impls", "by": "bot", "human": False},
    ]
    pr = add_pr(1, labels=labels)
    e = entry(db, cfg, pr, add_run(1, type="bug", webgpu=False), now)
    i = e["inputs"]
    assert (i["type"], i["type_source"], i["impact"], i["impact_source"]) == (
        "enhancement",
        "human",
        "native",
        "model",
    )
    assert i["disagrees"] is True
    assert e["category"] == "native_enhancement"
    agree = add_pr(2, labels=labels[:1])
    assert (
        entry(db, cfg, agree, add_run(2, type="enhancement"), now)["inputs"]["disagrees"] is False
    )


def test_both_labels_of_a_field(db, cfg, add_pr, add_run, now):
    names = ["type: bug", "type: enhancement", "impact: native", "impact: webgpu impls"]
    pr = add_pr(1, labels=[{"name": n, "by": "alice", "human": True} for n in names])
    i = entry(db, cfg, pr, add_run(1, type="enhancement", webgpu=False), now)["inputs"]
    assert (i["type"], i["impact"], i["disagrees"]) == ("bug", "webgpu", True)


def test_a_repository_with_impact_sets_the_impact(db, cfg, add_pr, add_run, now):
    cfg.repos[0].impact = "native"
    cfg.repos[0].tags = cfg.repos[0].tags[:3]
    pr = add_pr(1, labels=[{"name": "type: enhancement", "by": "alice", "human": True}])
    i = entry(db, cfg, pr, add_run(1, type="bug", webgpu=None), now)["inputs"]
    assert (i["type"], i["type_source"], i["impact"], i["impact_source"], i["disagrees"]) == (
        "enhancement",
        "human",
        "native",
        "config",
        True,
    )


def test_no_impact_gives_a_webgpu_category(db, cfg, add_pr, add_run, now):
    # A run with no `webgpu` field, of a repository with no `impact`.
    e = entry(db, cfg, add_pr(1), add_run(1, webgpu=None), now)
    assert (e["category"], e["inputs"]["impact"]) == ("webgpu_bug", None)
    assert e["inputs"]["disagrees"] is False
    assert assigner.pool_reason(db, cfg, "o/r", 1, now) is None
    labels = [{"name": "impact: native", "by": "alice", "human": True}]
    e = entry(db, cfg, add_pr(2, labels=labels), add_run(2, webgpu=None), now)
    assert (e["category"], e["inputs"]["impact_source"], e["inputs"]["disagrees"]) == (
        "native_bug",
        "human",
        False,
    )
    maintainer = add_pr(3, author="alice", author_class="maintainer")
    assert entry(db, cfg, maintainer, add_run(3, webgpu=None), now)["category"] == "maintainer"


def test_size_floor(db, cfg, add_pr, add_run, now):
    assigner.set_settings(db, {"size_floor": 0.5}, "alice")
    tiny, half, big = add_pr(1, size=0), add_pr(2, size=400), add_pr(3, size=40_000)
    run = add_run(1)
    assert entry(db, cfg, tiny, run, now)["factors"]["size"] == 1
    assert entry(db, cfg, half, run, now)["factors"]["size"] == 0.75
    assert 0.5 < entry(db, cfg, big, run, now)["factors"]["size"] < 0.51
