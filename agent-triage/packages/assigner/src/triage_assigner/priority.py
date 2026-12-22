"""The priority weight of a PR, with each factor and its inputs."""

import json
from datetime import datetime

from triage_core import store
from triage_core.config import label_key

# The field of each field tag value, and the value that it selects.
FIELD_VALUES = {
    "type.bug": ("type", "bug"),
    "type.enhancement": ("type", "enhancement"),
    "webgpu.true": ("impact", "webgpu"),
    "webgpu.false": ("impact", "native"),
}


def _repo(pr, cfg):
    """The `[[repo]]` of the PR, or None."""
    return next((r for r in cfg.repos if r.slug == pr["repo"]), None)


def human_values(pr, cfg) -> dict[str, str]:
    """The `type` and `impact` that the human field tag labels of the PR set.

    With both labels of one field, `bug` and `webgpu` win. Labels compare by `label_key`.
    """
    repo = _repo(pr, cfg)
    fields = {label_key(t.label): t.field for t in (repo.tags if repo else []) if t.field}
    keys = [label_key(x["name"]) for x in json.loads(pr["labels"]) if x["human"]]
    found = {fields[k] for k in keys if k in fields}
    out = {}
    for field in ("type.enhancement", "type.bug", "webgpu.false", "webgpu.true"):
        if field in found:
            name, value = FIELD_VALUES[field]
            out[name] = value
    return out


def size_factor(s: dict, size: int) -> float:
    """The factor of a PR of `size` changed lines."""
    return s["size_floor"] + (1 - s["size_floor"]) / (1 + size / s["size_half"])


def author_factor(s: dict, merged: int) -> float:
    """The factor of a contributor with `merged` merged PRs."""
    return s["author_floor"] + (1 - s["author_floor"]) * merged / (merged + s["author_half"])


def concurrency_factor(s: dict, rank: int) -> float:
    """The factor of the PR of a contributor with this `rank`, from 1."""
    return 1 / (1 + (rank - 1) / s["concurrency_half"])


def wait_factor(s: dict, days: float) -> float:
    """The factor of a PR that is ready since `days`."""
    return min(s["wait_cap"], 1 + days / s["wait_days"])


def priority(pr, run, settings: dict, now: datetime, rank: int, cfg) -> dict:
    """The pool entry of a PR without `key`: the category, the weight in it, each factor and its
    inputs.

    `run` is the newest `ok` run of the PR. `rank` is the rank of the PR among the open non-draft
    PRs of its author in the repository, from 1. A repository with `impact` sets the impact. With
    no impact from a human label, the config or the model, a PR that is not of a maintainer gets a
    WebGPU category.
    """
    output = json.loads(run["output"])
    model = {"type": output["type"]["value"]}
    repo = _repo(pr, cfg)
    if repo and repo.impact:
        fixed = {"impact": repo.impact}
    else:
        fixed = {}
        if "webgpu" in output:
            model["impact"] = "webgpu" if output["webgpu"]["verdict"] else "native"
    human = human_values(pr, cfg)
    value = model | fixed | human
    disagrees = any(k in model and human[k] != model[k] for k in human)

    author_class = pr["author_class"]
    contributor = author_class not in ("maintainer", "bot")
    category = f"{value.get('impact', 'webgpu')}_{value['type']}"
    if author_class == "maintainer":
        category = "maintainer"
    m = pr["author_merged"] or 0
    days = (now - store.parse(pr["ready_at"])).total_seconds() / 86400
    factors = {
        "size": size_factor(settings, pr["size"]),
        "author": author_factor(settings, m) if contributor else 1,
        "concurrency": concurrency_factor(settings, rank) if contributor else 1,
        "wait": wait_factor(settings, days),
    }
    weight = 1
    for f in factors.values():
        weight *= f
    return {
        "repo": pr["repo"],
        "number": pr["number"],
        "author": pr["author"],
        "run_id": run["id"],
        "category": category,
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
            "impact": value.get("impact"),
            "impact_source": "human" if "impact" in human else "config" if fixed else "model",
            "disagrees": disagrees,
        },
    }
