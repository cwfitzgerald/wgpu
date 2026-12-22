import hashlib
import io
import tarfile
import threading

import httpx
import pytest
from agent_docs import fetch

from triage_mcp import git as mcp_git
from triage_overseer import claude, crates

BIG = b"x" * (mcp_git.BIG_FILE + 1)


def crate(name, files):
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as tar:
        for path, data in files.items():
            info = tarfile.TarInfo(f"{name}/{path}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        link = tarfile.TarInfo(f"{name}/link")
        link.type, link.linkname = tarfile.SYMTYPE, "/etc/passwd"
        tar.addfile(link)
    return out.getvalue()


def package(name, version, data):
    checksum = hashlib.sha256(data).hexdigest()
    return {"name": name, "version": version, "source": crates.REGISTRY, "checksum": checksum}


@pytest.fixture
def registry(monkeypatch):
    """The files of crates.io by URL, and the URLs of the downloads."""
    files, urls = {}, []

    def download(url):
        urls.append(url)
        if url not in files:
            raise httpx.ConnectError("no route")
        return files[url]

    monkeypatch.setattr(fetch, "download", download)
    return files, urls


def test_tree(tmp_path, registry):
    files, urls = registry
    a = crate(
        "a-1.0.0+x.1",
        {"src/lib.rs": b"fn a() {}\n", "b.a": b"\0", "big": BIG, "../e": b"e", ".Git/config": b"c"},
    )
    b = crate("b-2.0.0", {"é\n.rs": b"x", "src/x y.rs": b"fn b() {}"})
    root = "https://static.crates.io/crates"
    files[f"{root}/a/a-1.0.0+x.1.crate"], files[f"{root}/b/b-2.0.0.crate"] = a, b
    first = package("a", "1.0.0+x.1", a)
    one = crates.tree(tmp_path, [first])
    both = crates.tree(tmp_path, [first, package("b", "2.0.0", b)])
    # A stored crate is not downloaded again, and a tree has only the crates of its lock file.
    assert urls == list(files)
    assert mcp_git.ls_tree(one.git_dir, one.commit, "") == ["a-1.0.0+x.1/"]
    assert mcp_git.ls_tree(both.git_dir, both.commit, "") == ["a-1.0.0+x.1/", "b-2.0.0/"]
    assert mcp_git.ls_tree(one.git_dir, one.commit, "a-1.0.0+x.1") == ["src/"]
    assert mcp_git.show(both.git_dir, both.commit, "b-2.0.0/src/x y.rs") == b"fn b() {}"


@pytest.mark.parametrize(
    "changes",
    [
        {"checksum": "0" * 64},
        {"source": "registry+https://evil.example/index"},
        {"source": None},
        {"name": "../a"},
        {"version": "1.0.0/../../x"},
        {"version": "1.0.0\nx"},
        {"version": "1.0.0-a.lock"},
        {"name": "gone"},
    ],
)
def test_a_crate_that_does_not_match_the_lock_file_is_not_in_the_tree(tmp_path, registry, changes):
    data = crate("a-1.0.0", {"src/lib.rs": b"x"})
    registry[0]["https://static.crates.io/crates/a/a-1.0.0.crate"] = data
    assert crates.tree(tmp_path, [package("a", "1.0.0", data) | changes]) is None


def test_the_downloads_stop_after_network_errors(tmp_path, registry, monkeypatch):
    lock = [package(f"a{n}", "1.0.0", b"") for n in range(99)]
    assert crates.tree(tmp_path, lock) is None
    # Each worker can have one more download in flight.
    assert crates.DOWNLOADS <= len(registry[1]) < 2 * crates.DOWNLOADS
    registry[1].clear()
    monkeypatch.setattr(claude, "STOP", threading.Event())
    claude.STOP.set()
    assert crates.tree(tmp_path, lock) is None and registry[1] == []
