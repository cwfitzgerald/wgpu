"""The priority weight of a PR, with each factor and its inputs."""

import json
from datetime import datetime

from triage_overseer import store
from triage_overseer.config import label_key

# The field of each field tag value, and the value that it selects.
FIELD_VALUES = {
    "type.bug": ("type", "bug"),
    "type.enhancement": ("type", "enhancement"),
    "webgpu.true": ("impact", "webgpu"),
    "webgpu.false": ("impact", "native"),
}


def human_values(pr, cfg) -> dict[str, str]:
    """The `type` and `impact` that the human field tag labels of the PR set.

    With both labels of one field, `bug` and `webgpu` win. Labels compare by `label_key`.
    """
    repo = next((r for r in cfg.repos if r.slug == pr["repo"]), None)
    fields = {label_key(t.label): t.field for t in (repo.tags if repo else []) if t.field}
    keys = [label_key(x["name"]) for x in json.loads(pr["labels"]) if x["human"]]
    found = {fields[k] for k in keys if k in fields}
    out = {}
    for field in ("type.enhancement", "type.bug", "webgpu.false", "webgpu.true"):
        if field in found:
            name, value = FIELD_VALUES[field]
            out[name] = value
    return out


def priority(pr, run, settings: dict, now: datetime, rank: int, cfg) -> dict:
    """The pool entry of a PR without `key`: the weight, each factor and its inputs.

    `run` is the newest `ok` run of the PR. `rank` is the rank of the PR among the open non-draft
    PRs of its author in the repository, from 1.
    """
    output = json.loads(run["output"])
    model = {
        "type": output["type"]["value"],
        "impact": "webgpu" if output["webgpu"]["verdict"] else "native",
    }
    human = human_values(pr, cfg)
    value = model | human
    disagrees = any(human[k] != model[k] for k in human)

    author_class = pr["author_class"]
    contributor = author_class not in ("maintainer", "bot")
    tier_class = "maintainer" if author_class == "maintainer" else value["impact"]
    m = pr["author_merged"] or 0
    days = (now - store.parse(pr["ready_at"])).total_seconds() / 86400
    s = settings
    factors = {
        "tier": s[f"tier_{tier_class}_{value['type']}"],
        "size": 1 / (1 + pr["size"] / s["size_half"]),
        "author": (
            s["author_floor"] + (1 - s["author_floor"]) * m / (m + s["author_half"])
            if contributor
            else 1
        ),
        "concurrency": 1 / (1 + (rank - 1) / s["concurrency_half"]) if contributor else 1,
        "wait": min(s["wait_cap"], 1 + days / s["wait_days"]),
    }
    weight = 1
    for f in factors.values():
        weight *= f
    return {
        "repo": pr["repo"],
        "number": pr["number"],
        "author": pr["author"],
        "run_id": run["id"],
        "weight": weight,
        "factors": factors,
        "inputs": {
            "author_class": author_class,
            "author_merged": pr["author_merged"],
            "size": pr["size"],
            "rank": rank,
            "ready_at": pr["ready_at"],
            "days": days,
            "type": value["type"],
            "type_source": "human" if "type" in human else "model",
            "impact": value["impact"],
            "impact_source": "human" if "impact" in human else "model",
            "disagrees": disagrees,
        },
    }
