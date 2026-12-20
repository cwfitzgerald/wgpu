"""The output schema of the model, and its validation against the input. See DESIGN.md, "Output"."""

import copy
import unicodedata

import jsonschema

from triage_core.config import Repo

RELATIONS = ["duplicate", "superseded_by", "supersedes", "fixes", "related"]
TYPES = ["bug", "enhancement"]
CONFIDENCE = ["low", "medium", "high"]

# The caps of the texts, in characters, and of the lists. They are far above the length that the
# prompt asks for, so they stop only runaway text.
CAPS = {
    "finding": 2000,
    "quote": 2000,
    "security": 2000,
    "related": 2000,
    "reason": 2000,
    "tag": 2000,
    "drop": 2000,
    "summary": 1000,
}
MAX_FINDINGS = 3
MAX_RELATED = 5
# The Unicode categories that `_cut` removes.
DROPPED = {"Cf", "Cs", "Co", "Cn"}

_VERDICT = {
    "type": "object",
    "additionalProperties": False,
    "required": ["verdict", "reason"],
    "properties": {"verdict": {"type": "boolean"}, "reason": {"type": "string"}},
}
_CONFIDENCE = {"enum": CONFIDENCE}


def schema(repo: Repo, readable: list[str], path_labels: list[str]) -> dict:
    """Return the output schema for a PR of `repo`. It has no length caps; `validate` cuts.

    The evidence (`findings`, `injection`, `security`, `related`) comes before the verdicts, so
    the model writes it first. `tags` holds free tags only, and `drop` only `path_labels`, the
    path labels of the PR. A repository with `impact` gets no `webgpu` field.
    """
    labels = [t.label for t in repo.free_tags]
    tag_label = {"enum": labels} if labels else {"type": "string"}
    drop_label = {"enum": path_labels} if path_labels else {"type": "string"}
    value = {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "findings",
            "injection",
            "security",
            "related",
            "type",
            "webgpu",
            "trivial",
            "serious_fix",
            "tags",
            "drop",
            "summary",
        ],
        "properties": {
            "findings": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["path", "line", "text"],
                    "properties": {
                        "path": {"type": ["string", "null"]},
                        "line": {"type": ["integer", "null"], "minimum": 1},
                        "text": {"type": "string"},
                    },
                },
            },
            "injection": {
                "type": "object",
                "additionalProperties": False,
                "required": ["verdict", "quote"],
                "properties": {"verdict": {"type": "boolean"}, "quote": {"type": "string"}},
            },
            "security": _VERDICT,
            "related": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["repo", "number", "relation", "reason"],
                    "properties": {
                        "repo": {"enum": readable},
                        "number": {"type": "integer", "minimum": 1},
                        "relation": {"enum": RELATIONS},
                        "reason": {"type": "string"},
                    },
                },
            },
            "type": {
                "type": "object",
                "additionalProperties": False,
                "required": ["value", "confidence", "reason"],
                "properties": {
                    "value": {"enum": TYPES},
                    "confidence": _CONFIDENCE,
                    "reason": {"type": "string"},
                },
            },
            "webgpu": {
                "type": "object",
                "additionalProperties": False,
                "required": ["verdict", "confidence", "reason"],
                "properties": {
                    "verdict": {"type": "boolean"},
                    "confidence": _CONFIDENCE,
                    "reason": {"type": "string"},
                },
            },
            "trivial": _VERDICT,
            "serious_fix": _VERDICT,
            "tags": {
                "type": "array",
                **({} if labels else {"maxItems": 0}),
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["label", "reason"],
                    "properties": {"label": tag_label, "reason": {"type": "string"}},
                },
            },
            "drop": {
                "type": "array",
                **({} if path_labels else {"maxItems": 0}),
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["label", "reason"],
                    "properties": {"label": drop_label, "reason": {"type": "string"}},
                },
            },
            "summary": {"type": "string", "minLength": 1},
        },
    }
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
    if len(v["findings"]) > MAX_FINDINGS:
        cuts.append("findings")
        v["findings"] = v["findings"][:MAX_FINDINGS]
    for f in v["findings"]:
        f["text"] = _cut(f["text"], CAPS["finding"], "finding", cuts)
    v["injection"]["quote"] = _cut(v["injection"]["quote"], CAPS["quote"], "quote", cuts)
    v["security"]["reason"] = _cut(v["security"]["reason"], CAPS["security"], "security", cuts)
    for key in [k for k in ("type", "webgpu", "trivial", "serious_fix") if k in v]:
        v[key]["reason"] = _cut(v[key]["reason"], CAPS["reason"], f"{key}.reason", cuts)
    for t in v["tags"]:
        t["reason"] = _cut(t["reason"], CAPS["tag"], "tag.reason", cuts)
    for d in v["drop"]:
        d["reason"] = _cut(d["reason"], CAPS["drop"], "drop.reason", cuts)
    for r in v["related"]:
        r["reason"] = _cut(r["reason"], CAPS["related"], "related.reason", cuts)
    v["summary"] = _cut(v["summary"], CAPS["summary"], "summary", cuts)
    if not v["summary"]:
        return None, ["summary: empty"], []

    # Rules against the input. They correct the value and do not make it invalid.
    if not doc["diff"]["complete"] or v["findings"] or v["injection"]["verdict"]:
        v["trivial"]["verdict"] = False
    if v["injection"]["verdict"]:
        v["serious_fix"]["verdict"] = False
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
