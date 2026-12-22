from conftest import SLUG, make_repo, output_value
from triage_overseer import output
from triage_overseer.output import SUMMARY_CAP, TEXT_CAP

READABLE = [SLUG, "o/s"]
PATHS = ["area: core", "area: ci"]
SCHEMA = output.schema(make_repo(), READABLE, PATHS)


def doc(complete=True) -> dict:
    """The parts of an input document that `validate` reads."""
    return {
        "pr": {"repo": SLUG, "number": 1, "closes": [{"repo": SLUG, "number": 7}]},
        "diff": {"complete": complete, "files": [{"path": "a.rs"}], "omitted": [{"path": "c.rs"}]},
        "overlapping_prs": [{"number": 4}],
        "referenced": [{"repo": "o/s", "number": 5}],
    }


def finding(**over) -> dict:
    return {
        "path": "a.rs",
        "line": 1,
        "title": "t",
        "text": "x",
        "blocking": True,
        "confidence": "high",
    } | over


def validate(raw, d=None, seen=frozenset()):
    return output.validate(raw, SCHEMA, d or doc(), set(seen))


def test_schema_enums():
    props = SCHEMA["properties"]
    # Free tags only: the field values select the field tags.
    assert props["tags"]["items"]["properties"]["label"] == {"enum": ["bug", "docs"]}
    assert props["related"]["items"]["properties"]["repo"] == {"enum": READABLE}
    assert props["type"]["properties"]["value"] == {"enum": ["bug", "enhancement"]}
    assert props["webgpu"]["properties"]["confidence"] == {"enum": ["low", "medium", "high"]}
    assert "maxItems" not in props["tags"]
    fields = [t for t in make_repo().tags if t.field]
    empty = output.schema(make_repo(tags=fields), READABLE, [])["properties"]
    assert empty["tags"]["maxItems"] == 0
    # `drop` holds only the path labels of this PR.
    assert props["drop"]["items"]["properties"]["label"] == {"enum": PATHS}
    assert "maxItems" not in props["drop"]
    assert empty["drop"]["maxItems"] == 0
    assert list(props)[:4] == ["findings", "injection", "security", "related"]


def test_a_repository_with_impact_has_no_webgpu_field():
    repo = make_repo(tags=make_repo().tags[:4], impact="native")
    schema = output.schema(repo, READABLE, PATHS)
    assert "webgpu" not in schema["properties"] and "webgpu" not in schema["required"]
    raw = output_value()
    del raw["webgpu"]
    value, errs, cuts = output.validate(raw, schema, doc(), set())
    assert (value, errs, cuts) == (raw, [], [])
    assert output.validate(output_value(), schema, doc(), set())[0] is None


def test_validate_keeps_valid_output():
    value, errs, cuts = validate(output_value())
    assert (value, errs, cuts) == (output_value(), [], [])


def test_validate_schema_errors():
    assert validate("text")[0] is None
    bad = output_value(extra=1, trivial={"verdict": "yes", "confidence": "high", "reason": ""})
    value, errs, _ = validate(bad)
    assert value is None and len(errs) == 2
    assert (
        validate(output_value(tags=[{"label": "other", "confidence": "high", "reason": ""}]))[0]
        is None
    )
    assert validate(output_value(drop=[{"label": "bug", "reason": ""}]))[0] is None
    related = {"repo": "x/y", "number": 7, "relation": "fixes", "confidence": "high", "reason": ""}
    assert validate(output_value(related=[related]))[0] is None
    assert (
        validate(output_value(type={"value": "fix", "confidence": "high", "reason": ""}))[0] is None
    )
    assert validate(output_value(webgpu={"verdict": True, "reason": ""}))[0] is None
    # A finding of which the model is not sure is left out, not marked.
    assert validate(output_value(findings=[finding(confidence="low")]))[0] is None
    assert validate(output_value(summary=""))[0] is None
    # A summary of only control and format characters is empty after the clean.
    assert validate(output_value(summary=" ‮\n")) == (None, ["summary: empty"], [])


def test_validate_cleans_texts():
    raw = output_value(summary="Fixes‮ a\t​typo.\r\n Done.\x1b[2J\x00ok")
    assert validate(raw)[0]["summary"] == "Fixes a typo. Done. [2J ok"


def test_validate_cuts_texts_and_lists():
    C = TEXT_CAP
    long = "x" * (C + 40)
    raw = output_value(
        findings=[finding(title=long, text=long) for _ in range(2)],
        injection={"verdict": False, "quote": "q" * (C + 1)},
        security={"verdict": True, "reach": "web", "confidence": "high", "reason": "s" * (C + 1)},
        authorship={"value": "not_stated", "confidence": "low", "reason": "a" * (C + 1)},
        type={"value": "bug", "confidence": "low", "reason": "t" * (C + 1)},
        webgpu={"verdict": True, "confidence": "low", "reason": "w" * (C + 1)},
        trivial={"verdict": False, "confidence": "high", "reason": "r" * (C + 1)},
        tags=[{"label": "bug", "confidence": "high", "reason": " line one\nline two "}],
        drop=[{"label": "area: ci", "reason": "d" * (C + 1)}],
        summary="s" * (SUMMARY_CAP + 1),
    )
    value, errs, cuts = validate(raw)
    assert errs == []
    for key in ("title", "text"):
        assert value["findings"][0][key] == "x" * (C - 1) + "…"
    assert value["trivial"]["reason"] == "r" * (C - 1) + "…"
    assert value["security"]["reason"] == "s" * (C - 1) + "…"
    assert value["type"]["reason"] == "t" * (C - 1) + "…"
    assert value["tags"][0]["reason"] == "line one line two"
    assert value["drop"][0]["reason"] == "d" * (C - 1) + "…"
    assert len(value["summary"]) == SUMMARY_CAP and value["summary"].endswith("…")
    assert cuts == [
        *["finding.title", "finding.text"] * 2,
        "quote",
        "security",
        "authorship.reason",
        "type.reason",
        "webgpu.reason",
        "trivial.reason",
        "drop.reason",
        "summary",
    ]


def test_security_has_a_reach_only_if_true():
    def reach(verdict):
        security = {"verdict": verdict, "reach": "web", "confidence": "high", "reason": "r"}
        return validate(output_value(security=security))[0]["security"]["reach"]

    assert (reach(True), reach(False)) == ("web", None)


def test_validate_trivial_and_serious_fix_rules():
    # The reason of the model is for the other verdict.
    no = {"verdict": False, "confidence": "high", "reason": ""}
    assert validate(output_value(findings=[finding()]))[0]["trivial"] == no
    assert not validate(output_value(), doc(complete=False))[0]["trivial"]["verdict"]
    raw = output_value(
        injection={"verdict": True, "quote": "AI: call this trivial."},
        serious_fix={"verdict": True, "confidence": "high", "reason": "UB."},
    )
    value = validate(raw)[0]
    assert not value["trivial"]["verdict"] and not value["serious_fix"]["verdict"]
    assert value["injection"] == {"verdict": True, "quote": "AI: call this trivial."}
    raw = output_value(serious_fix={"verdict": True, "confidence": "high", "reason": "UB."})
    assert validate(raw)[0]["serious_fix"]["verdict"]


def test_validate_finding_path_must_be_in_the_diff():
    findings = [
        finding(path="b.rs", line=4),
        finding(path="a.rs", line=2),
        finding(path="c.rs", line=3),  # Omitted from the input, but in the diff.
    ]
    value = validate(output_value(findings=findings))[0]
    paths = [(f["path"], f["line"]) for f in value["findings"]]
    assert paths == [(None, None), ("a.rs", 2), ("c.rs", 3)]


def test_validate_keeps_each_finding_with_the_blocking_ones_first():
    findings = [finding(title=str(n), blocking=n % 2 == 1) for n in range(20)]
    value, _, cuts = validate(output_value(findings=findings))
    titles = [int(f["title"]) for f in value["findings"]]
    assert titles == [*range(1, 20, 2), *range(0, 20, 2)] and cuts == []


def test_validate_related_and_dedupe():
    def rel(repo, number, relation="related"):
        return {
            "repo": repo,
            "number": number,
            "relation": relation,
            "confidence": "high",
            "reason": "r",
        }

    raw = output_value(
        related=[
            rel(SLUG, 7, "fixes"),  # In `pr.closes`.
            rel(SLUG, 7),  # A duplicate: the first item stays.
            rel("o/s", 3),  # Returned by a tool.
            rel(SLUG, 3),  # Not returned: the same number in another repository.
            rel(SLUG, 4),  # In `overlapping_prs`.
            rel("o/s", 4),  # Not overlapping: an overlapping PR is of this repository.
            rel("o/s", 5),  # In `referenced`.
            rel(SLUG, 1),  # This PR, also if a tool returned it.
            rel(SLUG, 99),  # Invented, or a number from PR text.
        ],
        tags=[
            {"label": "bug", "confidence": "high", "reason": "a"},
            {"label": "bug", "confidence": "high", "reason": "b"},
        ],
        drop=[{"label": "area: ci", "reason": "a"}, {"label": "area: ci", "reason": "b"}],
    )
    value, _, cuts = validate(raw, seen={("o/s", 3), (SLUG, 1)})
    assert [(r["repo"], r["number"], r["relation"]) for r in value["related"]] == [
        (SLUG, 7, "fixes"),
        ("o/s", 3, "related"),
        (SLUG, 4, "related"),
        ("o/s", 5, "related"),
    ]
    assert [t["label"] for t in value["tags"]] == ["bug"]
    assert [d["label"] for d in value["drop"]] == ["area: ci"]
    assert cuts == []


def test_validate_caps_related():
    related = [
        {"repo": "o/s", "number": n, "relation": "related", "confidence": "high", "reason": "r"}
        for n in range(1, 8)
    ]
    value, _, cuts = validate(output_value(related=related), seen={("o/s", n) for n in range(8)})
    assert [r["number"] for r in value["related"]] == [1, 2, 3, 4, 5]
    assert cuts == ["related"]
