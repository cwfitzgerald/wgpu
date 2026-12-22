"""The docs that the model can read. `agent-docs` fetches them as text files to the doc store, and
the doc tools of the model read them with `triage_mcp.docs`."""

from datetime import datetime
from pathlib import Path

from agent_docs import config, fetch

from triage_core.config import Config


def store_path(var: Path) -> Path:
    return var / "docs"


def stale(cfg: Config, now: datetime) -> bool:
    """True if there is no store, or the last `build` was `docs_hours` or more ago."""
    index = store_path(cfg.var) / "INDEX.md"
    return not index.exists() or now.timestamp() - index.stat().st_mtime >= cfg.docs_hours * 3600


def build(cfg: Config) -> list[str]:
    """Bring the store up to date, and return the names of the docs that failed."""
    return fetch.build(store_path(cfg.var), config.load())


def stored(var: Path) -> dict[str, tuple[str, str]]:
    """Return the version and the description of each doc of the store, by name."""
    found = fetch.stored(store_path(var))
    return {
        d.name: (found[d.name]["version"], d.description) for d in config.load() if d.name in found
    }
