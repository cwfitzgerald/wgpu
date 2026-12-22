"""The output schema of the model, and its validation against the input. See DESIGN.md, "Output"."""

import copy
import unicodedata

import jsonschema

from triage_core.config import Repo

RELATIONS = ["duplicate", "superseded_by", "supersedes", "blocked_by", "fixes", "related"]
AUTHORSHIP = ["hand_written", "ai_assisted", "ai_written", "not_stated"]
TYPES = ["bug", "enhancement"]
CONFIDENCE = ["low", "medium", "high"]
REACH = ["web", "native"]

# The caps of the texts, in characters. They are far above the length that the prompt asks for, so
# they stop only runaway text.
TEXT_CAP = 2000
SUMMARY_CAP = 1000
MAX_RELATED = 5
# The Unicode categories that `_cut` removes.
DROPPED = {"Cf", "Cs", "Co", "Cn"}


def _object(**properties) -> dict:
    """A schema object that requires exactly `properties`."""
    return {
        "type": "object",
        "additionalProperties": False,
        "required": list(properties),
        "properties": properties,
    }


_CONFIDENCE = {"enum": CONFIDENCE}
_VERDICT = _object(verdict={"type": "boolean"}, confidence=_CONFIDENCE, reason={"type": "string"})


def schema(repo: Repo, readable: list[str], path_labels: list[str]) -> dict:
    """Return the output schema for a PR of `repo`. It has no length caps; `validate` cuts.

    The evidence (`findings`, `injection`, `security`, `related`) comes before the verdicts, so
    the model writes it first. `tags` holds free tags only, and `drop` only `path_labels`, the
    path labels of the PR. A finding has no `low` confidence. A repository with `impact` gets no
    `webgpu` field.
    """
    labels = [t.label for t in repo.free_tags]
    tag_label = {"enum": labels} if labels else {"type": "string"}
    drop_label = {"enum": path_labels} if path_labels else {"type": "string"}
    text = {"type": "string"}
    value = _object(
        findings={
            "type": "array",
            "items": _object(
                path={"type": ["string", "null"]},
                line={"type": ["integer", "null"], "minimum": 1},
                title=text,
                text=text,
                blocking={"type": "boolean"},
                confidence={"enum": CONFIDENCE[1:]},
            ),
        },
        injection=_object(verdict={"type": "boolean"}, quote=text),
        security=_object(
            verdict={"type": "boolean"},
            reach={"enum": [*REACH, None]},
            confidence=_CONFIDENCE,
            reason=text,
        ),
        related={
            "type": "array",
            "items": _object(
                repo={"enum": readable},
                number={"type": "integer", "minimum": 1},
                relation={"enum": RELATIONS},
                confidence=_CONFIDENCE,
                reason=text,
            ),
        },
        authorship=_object(value={"enum": AUTHORSHIP}, confidence=_CONFIDENCE, reason=text),
        type=_object(value={"enum": TYPES}, confidence=_CONFIDENCE, reason=text),
        webgpu=_VERDICT,
        trivial=_VERDICT,
        serious_fix=_VERDICT,
        tags={
            "type": "array",
            **({} if labels else {"maxItems": 0}),
            "items": _object(label=tag_label, confidence=_CONFIDENCE, reason=text),
        },
        drop={
            "type": "array",
            **({} if path_labels else {"maxItems": 0}),
            "items": _object(label=drop_label, reason=text),
        },
        summary={"type": "string", "minLength": 1},
    )
    if repo.impact:
        value["required"].remove("webgpu")
        del value["properties"]["webgpu"]
    return value


def errors(schema: dict, value) -> list[str]:
    """Return one message for each schema error in `value`."""
    validator = jsonschema.Draft202012Validator(schema)
    return [
        f"{'/'.join(map(str, e.absolute_path)) or '(root)'}: {e.message}"
        for e in sorted(validator.iter_errors(value), key=lambda e: list(e.absolute_path))
    ]


def _cut(text: str, cap: int, name: str, cuts: list[str]) -> str:
    """Return `text` on one line, cut at `cap` characters with `…`. Record a cut in `cuts`.

    A control character (Unicode category Cc) becomes a space. Format characters (Cf, such as
    bidi controls), surrogates, private use and unassigned characters go.
    """
    kept = (" " if unicodedata.category(c) == "Cc" else c for c in text)
    text = "".join(c for c in kept if unicodedata.category(c) not in DROPPED)
    text = " ".join(text.split())
    if len(text) <= cap:
        return text
    cuts.append(name)
    return text[: cap - 1] + "…"


def validate(
    raw, schema: dict, doc: dict, seen: set[tuple[str, int]]
) -> tuple[dict | None, list[str], list[str]]:
    """Check and correct the output of the model for the PR of `doc`.

    `seen` holds the issues and PRs that the GitHub tools returned in this run. Return
    `(value, errors, cuts)`: `value` is None if `errors` is not empty, and `cuts` names each text
    or list that was cut.
    """
    if errs := errors(schema, raw):
        return None, errs, []
    v, cuts = copy.deepcopy(raw), []
    for f in v["findings"]:
        f["title"] = _cut(f["title"], TEXT_CAP, "finding.title", cuts)
        f["text"] = _cut(f["text"], TEXT_CAP, "finding.text", cuts)
    v["findings"].sort(key=lambda f: not f["blocking"])
    v["injection"]["quote"] = _cut(v["injection"]["quote"], TEXT_CAP, "quote", cuts)
    v["security"]["reason"] = _cut(v["security"]["reason"], TEXT_CAP, "security", cuts)
    for key in [k for k in ("authorship", "type", "webgpu", "trivial", "serious_fix") if k in v]:
        v[key]["reason"] = _cut(v[key]["reason"], TEXT_CAP, f"{key}.reason", cuts)
    for t in v["tags"]:
        t["reason"] = _cut(t["reason"], TEXT_CAP, "tag.reason", cuts)
    for d in v["drop"]:
        d["reason"] = _cut(d["reason"], TEXT_CAP, "drop.reason", cuts)
    for r in v["related"]:
        r["reason"] = _cut(r["reason"], TEXT_CAP, "related.reason", cuts)
    v["summary"] = _cut(v["summary"], SUMMARY_CAP, "summary", cuts)
    if not v["summary"]:
        return None, ["summary: empty"], []

    # Rules against the input. They correct the value and do not make it invalid.
    no = {"verdict": False, "confidence": "high", "reason": ""}
    injected = v["injection"]["verdict"]
    if v["trivial"]["verdict"] and (injected or v["findings"] or not doc["diff"]["complete"]):
        v["trivial"] = no
    if v["serious_fix"]["verdict"] and injected:
        v["serious_fix"] = no
    if not v["security"]["verdict"]:
        v["security"]["reach"] = None
    paths = {f["path"] for f in doc["diff"]["files"] + doc["diff"]["omitted"]}
    for f in v["findings"]:
        if f["path"] not in paths:
            f["path"] = f["line"] = None
    v["tags"] = list({t["label"]: t for t in v["tags"]}.values())
    v["drop"] = list({d["label"]: d for d in v["drop"]}.values())
    # An item that no tool returned, that the PR does not close, that does not overlap and that
    # is not in `referenced` can be an invention of the model.
    known = seen | {(c["repo"], c["number"]) for c in doc["pr"]["closes"]}
    known |= {(doc["pr"]["repo"], p["number"]) for p in doc["overlapping_prs"]}
    known |= {(r["repo"], r["number"]) for r in doc["referenced"]}
    this = (doc["pr"]["repo"], doc["pr"]["number"])
    related = {}
    for r in v["related"]:
        key = (r["repo"], r["number"])
        if key in known and key != this:
            related.setdefault(key, r)
    if len(related) > MAX_RELATED:
        cuts.append("related")
    v["related"] = list(related.values())[:MAX_RELATED]
    return v, [], cuts
