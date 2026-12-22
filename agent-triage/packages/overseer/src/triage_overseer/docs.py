"""The docs that the model can read. `agent-docs` fetches them as text files to the doc store, and
the doc tools of the model read them with `triage_mcp.docs`."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

from agent_docs import config, fetch

from triage_core.config import Config


def store_path(var: Path) -> Path:
    return var / "docs"


def built(cfg: Config) -> datetime | None:
    """The time of the last `build`, or None if there is no store."""
    index = store_path(cfg.var) / "INDEX.md"
    return datetime.fromtimestamp(index.stat().st_mtime, UTC) if index.exists() else None


def stale(cfg: Config, now: datetime) -> bool:
    """True if there is no store, or the last `build` was `docs_hours` or more ago."""
    at = built(cfg)
    return at is None or now - at >= timedelta(hours=cfg.docs_hours)


def build(cfg: Config) -> list[str]:
    """Bring the store up to date, and return the names of the docs that failed."""
    return fetch.build(store_path(cfg.var), config.load())


def stored(var: Path) -> dict[str, tuple[str, str]]:
    """Return the version and the description of each doc of the store, by name."""
    found = fetch.stored(store_path(var))
    return {
        d.name: (found[d.name]["version"], d.description) for d in config.load() if d.name in found
    }
