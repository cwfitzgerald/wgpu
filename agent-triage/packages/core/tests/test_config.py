from pathlib import Path

import pytest

from conftest import FIELD_TAGS, TABLES, write_config
from triage_core import config

REPO = '\n[[repo]]\nslug = "o/r"\n'


def load(tmp_path, text: str) -> config.Config:
    return config.load(write_config(tmp_path, text))


def test_the_shipped_config_loads():
    cfg = config.load(Path(__file__).parents[3] / "config" / "triage.toml")
    repo, native = cfg.repos
    assert repo.slug == "gfx-rs/wgpu" and repo.impact is None
    assert {t.label for t in repo.tags if t.virtual} == {"impact: webgpu impls", "impact: native"}
    assert repo.field_tag("webgpu.true").label == "impact: webgpu impls"
    assert native.slug == "gfx-rs/wgpu-native" and native.impact == "native"
    assert native.field_tag("type.bug").label == "bug" and [p.name for p in native.pins] == ["wgpu"]
    assert cfg.readable == [repo.slug, native.slug]
    assert [r.login for r in cfg.reviewers if not r.write] == ["inner-daemons"]
    assert cfg.reviewer("WUMPF").login == "Wumpf" and not cfg.is_reviewer("someone")
    for r in cfg.repos:
        assert (cfg.root / "config" / "guidance" / r.guidance).is_file()


def test_defaults_and_reviewers(tmp_path):
    cfg = load(tmp_path, '[[reviewer]]\nlogin = "a"\n\n[[reviewer]]\nlogin = "b"\nwrite = false\n')
    assert cfg.reviewers == [config.Reviewer("a"), config.Reviewer("b", write=False)]
    assert set(cfg.defaults) == set(config.SETTINGS)
    assert cfg.web.public_per_ip_per_minute == 60 and cfg.simulate_no_assignments
    assert (cfg.max_output_tokens, cfg.max_thinking_tokens) == (64000, 32000)


@pytest.mark.parametrize("value", ["0", "-1", "true", "1.5", '"8"', "1"])
def test_token_limits_are_positive_integers(tmp_path, value):
    for key in ("max_output_tokens", "max_thinking_tokens"):
        text = f"{key} = {value}\n"
        if value == "1":
            assert getattr(load(tmp_path, text), key) == 1
        else:
            with pytest.raises(SystemExit, match=key):
                load(tmp_path, text)


@pytest.mark.parametrize(
    "text,match",
    [
        ('[[reviewer]]\nlogin = "a"\n\n[[reviewer]]\nlogin = "A"\n', "same login"),
        ('[[reviewer]]\nlogin = "a"\ntimezone = "Mars/Base"\n', "time zone"),
    ],
)
def test_bad_reviewers(tmp_path, text, match):
    with pytest.raises(SystemExit, match=match):
        load(tmp_path, text)


def test_defaults_need_each_known_key(tmp_path):
    path = write_config(tmp_path, "")
    path.write_text(TABLES.replace("wait_cap = 1\n", ""))
    with pytest.raises(SystemExit, match="defaults"):
        config.load(path)
    path.write_text(TABLES + "other = 1\n")
    with pytest.raises(SystemExit, match="defaults"):
        config.load(path)


def test_field_tags(tmp_path):
    repo = load(tmp_path, REPO + FIELD_TAGS).repos[0]
    assert repo.free_tags == [] and repo.field_tag("type.bug").label == "type.bug"
    for text in [
        "",
        FIELD_TAGS.replace('field = "webgpu.false"', 'field = "webgpu.true"'),
        FIELD_TAGS.replace('field = "webgpu.false"', 'field = "webgpu.maybe"'),
        FIELD_TAGS + '[[repo.tag]]\nlabel = "x"\nfield = "type.bug"\ndescription = "D"\n',
    ]:
        with pytest.raises(SystemExit, match="exactly one tag"):
            load(tmp_path, REPO + text)


def test_impact_native_has_no_webgpu_field_tags(tmp_path):
    native = REPO + 'impact = "native"\n'
    type_tags = FIELD_TAGS.split('[[repo.tag]]\nlabel = "webgpu.true"')[0]
    repo = load(tmp_path, native + type_tags).repos[0]
    assert repo.impact == "native" and repo.fields == ("type.bug", "type.enhancement")
    with pytest.raises(SystemExit, match="exactly one tag"):
        load(tmp_path, native + FIELD_TAGS)
    with pytest.raises(SystemExit, match="impact must be one of"):
        load(tmp_path, REPO + 'impact = "webgpu"\n' + type_tags)


@pytest.mark.parametrize(
    "text",
    [
        '[[repo.tag]]\nlabel = "firefox: triaged"\ndescription = "D"\n',
        '[[repo.tag]]\nlabel = "Firefox: Triaged"\ndescription = "D"\n',
        '[[repo.path_label]]\nlabel = "firefox: triaged"\npaths = ["**"]\n',
        '[[repo.path_label]]\nlabel = " Firefox:  triaged"\npaths = ["**"]\n',
        '[[repo.tag]]\nlabel = "Merge:  Rebase"\ndescription = "D"\n',
        '[[repo.tag]]\nlabel = "queue: queued"\ndescription = "D"\n',
        '[[repo.path_label]]\nlabel = "queue: dequeued"\npaths = ["**"]\n',
        '[[repo.path_label]]\nlabel = "changelog: released entry changed"\npaths = ["**"]\n',
    ],
)
def test_refuses_forbidden_labels(tmp_path, text):
    with pytest.raises(SystemExit, match="is not allowed"):
        load(tmp_path, REPO + FIELD_TAGS + text)


@pytest.mark.parametrize(
    "text,match",
    [
        ('[[repo.tag]]\nlabel = "Type.Bug "\ndescription = "D"\n', "same label"),
        ('[[repo.path_label]]\nlabel = "webgpu.TRUE"\npaths = ["**"]\n', "virtual tag"),
    ],
)
def test_refuses_label_clashes(tmp_path, text, match):
    tags = FIELD_TAGS.replace('field = "webgpu.true"', 'field = "webgpu.true"\nvirtual = true')
    with pytest.raises(SystemExit, match=match):
        load(tmp_path, REPO + tags + text)


def test_refuses_a_description_that_github_refuses(tmp_path):
    tag = '[[repo.tag]]\nlabel = "a"\ndescription = "{}"\n'
    load(tmp_path, REPO + FIELD_TAGS + tag.format("D" * 100))
    with pytest.raises(SystemExit, match="over 100 characters"):
        load(tmp_path, REPO + FIELD_TAGS + tag.format("D" * 101))


@pytest.mark.parametrize("name", ["base", "head", "other"])
def test_tree_names_are_unique(tmp_path, name):
    path = write_config(
        tmp_path,
        f"""
[[repo]]
slug = "o/r"
{FIELD_TAGS}
[[repo.pin]]
name = "other"
slug = "o/p"
package = "p"
tag = "v{{version}}"
[[repo.pin]]
name = "{name}"
slug = "o/p"
package = "p"
tag = "v{{version}}"
""",
    )
    with pytest.raises(SystemExit, match="a pin is named"):
        config.load(path)


@pytest.mark.parametrize(
    "doc",
    [
        'repo = "o/r"',
        'urls = ["p"]\nrepo = "o/r"\nref = "main"',
        'repo = "o/r/x"\nref = "main"',
        "urls = []",
        'urls = ["p"]\nref = "main"',
        'urls = ["http://a.example/s.pdf"]',
        'urls = ["https://a.example/s.pdf", "https://b.example/s.pdf"]',
        'urls = ["https://a.example/s.txt"]',
        'sdk = ["A.h"]\nrepo = "o/r"\nref = "main"',
        'sdk = ["A.h"]\npaths = ["a/**"]',
        'sdk = ["../A.h"]',
        'sdk = ["/etc/*"]',
        'apple = ["metal/**"]\nsdk = ["A.h"]',
        'apple = ["metal"]',
        'apple = ["**/mtldevice"]',
        'apple = ["metal/MTLDevice/**"]',
    ],
)
def test_a_doc_needs_one_valid_source(tmp_path, doc):
    path = write_config(tmp_path, f'[[doc]]\nname = "d"\ndescription = "D"\n{doc}\n')
    with pytest.raises(SystemExit, match="doc d|same name"):
        config.load(path)
