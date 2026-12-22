"""The source of the crates.io crates of a `Cargo.lock`, as one git tree for the tools of the model.

`var/git/crates.git` holds each crate as a commit at `refs/crates/<name>-<version>`, so a run
downloads only the crates that no run had before. Nothing checks out, builds or runs a crate.
"""

import hashlib
import io
import logging
import re
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from agent_docs import fetch

from triage_mcp.git import BIG_FILE, run
from triage_mcp.server import Tree

from . import claude, git

log = logging.getLogger(__name__)

REGISTRY = "registry+https://github.com/rust-lang/crates.io-index"
URL = "https://static.crates.io/crates/{name}/{name}-{version}.crate"
NAME = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")
# `.lock` cannot end the name of a ref.
VERSION = re.compile(r"(?!.*\.lock$)\d+\.\d+\.\d+([-+][0-9A-Za-z-]+(\.[0-9A-Za-z-]+)*)*")
DOWNLOADS = 8


def tree(var: Path, packages: list[dict]) -> Tree | None:
    """Return a tree with a directory `<name>-<version>` for each crate of `packages`, the packages
    of a `Cargo.lock`. A crate that is not from crates.io, or whose download fails, is not in it.
    Return None if there is no crate."""
    wanted = {}
    for p in packages:
        name, version, checksum = (str(p.get(k, "")) for k in ("name", "version", "checksum"))
        if p.get("source") == REGISTRY and NAME.fullmatch(name) and VERSION.fullmatch(version):
            wanted[f"{name}-{version}"] = (URL.format(name=name, version=version), checksum)
    git_dir = var / "git" / "crates.git"
    with git.locked(git_dir):
        if not git_dir.exists():
            run(git_dir, "init", "-q", "--bare", str(git_dir))
        stored = _stored(git_dir)
        if missing := {k: v for k, v in wanted.items() if k not in stored}:
            _add(git_dir, missing)
        found = {k: sha for k, sha in _stored(git_dir).items() if k in wanted}
        if not found:
            return None
        lines = [f"M 040000 {sha} {crate}\n".encode() for crate, sha in found.items()]
        _import(git_dir, [_commit("refs/deps"), *lines])
        # The lock covers the resolve: another run can write another tree to the same ref.
        return Tree(git_dir, git.resolve(git_dir, "refs/deps"))


def _stored(git_dir: Path) -> dict[str, str]:
    """Return the id of the git tree of each stored crate, by `<name>-<version>`."""
    out = run(git_dir, "for-each-ref", "--format=%(refname:lstrip=2) %(tree)", "refs/crates")
    return dict(line.split() for line in out.stdout.decode().splitlines())


def _add(git_dir: Path, crates: dict[str, tuple[str, str]]) -> None:
    """Download `crates`, `(url, checksum)` by `<name>-<version>`, and store each as a commit.

    The downloads stop at Ctrl-C, and after `DOWNLOADS` network errors: the next run tries again.
    """
    down = []

    def download(crate: str) -> bytes | Exception:
        url, checksum = crates[crate]
        if claude.STOP.is_set() or len(down) >= DOWNLOADS:
            return ConnectionError(f"{url}: the downloads stopped")
        try:
            data = fetch.download(url)
            if hashlib.sha256(data).hexdigest() != checksum:
                raise ValueError(f"{url} does not have the checksum of Cargo.lock")
        except (httpx.HTTPError, ValueError) as error:
            if isinstance(error, httpx.TransportError):
                down.append(crate)
            return error
        return data

    def stream():
        errors = []
        with ThreadPoolExecutor(DOWNLOADS) as pool:
            for crate, data in zip(crates, pool.map(download, crates), strict=True):
                if isinstance(data, Exception):
                    errors.append(data)
                    continue
                yield _commit(f"refs/crates/{crate}")
                for path, text in _files(crate, data):
                    yield f"M 100644 inline {path}\ndata {len(text)}\n".encode() + text + b"\n"
        if errors:
            log.warning("%d crates have no source; the first error: %s", len(errors), errors[0])

    _import(git_dir, stream())


def _files(crate: str, data: bytes):
    """Yield the path and the bytes of each text file of the `.crate` file `data`."""
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for member in tar:
            path = member.name.removeprefix(f"{crate}/")
            # `git fast-import` stops at a path that has another form.
            plain = path.isprintable() and '"' not in path
            if not plain or {"", ".", "..", ".git"} & set(path.lower().split("/")):
                continue
            if member.isfile() and member.size <= BIG_FILE:
                text = tar.extractfile(member).read()
                if b"\0" not in text:
                    yield path, text


def _commit(ref: str) -> bytes:
    """The start of a commit with no parent, for `git fast-import`. Its id depends only on its
    files."""
    return f"commit {ref}\ncommitter overseer <overseer> 0 +0000\ndata 0\n".encode()


def _import(git_dir: Path, stream) -> None:
    with tempfile.TemporaryFile() as file:
        file.writelines(stream)
        file.seek(0)
        run(git_dir, "fast-import", "--quiet", "--force", stdin=file, timeout=600)
