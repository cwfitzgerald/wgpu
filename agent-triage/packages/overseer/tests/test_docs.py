import contextlib
import io
import tarfile
from types import SimpleNamespace

import httpx
import pytest

from triage_mcp import docs as mcp_docs
from triage_overseer import docs


def tarball(members, commit="c" * 40):
    """A GitHub tarball with `(name, data)` files, `(name, None)` directories and
    `(name, "->target")` symlinks."""
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz", pax_headers={"comment": commit}) as tar:
        for name, data in members:
            info = tarfile.TarInfo(f"repo-main/{name}")
            if data is None:
                info.type = tarfile.DIRTYPE
                tar.addfile(info)
            elif isinstance(data, str):
                info.type, info.linkname = tarfile.SYMTYPE, data[2:]
                tar.addfile(info)
            else:
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    return out.getvalue()


def test_tarball_files(monkeypatch):
    monkeypatch.setattr(docs, "FILE_LIMIT", 10)
    data = tarball(
        [
            ("dir", None),
            ("dir/a.md", "é\n".encode()),
            ("bin.png", b"\0x"),
            ("big.txt", b"x" * 11),
            ("link", "->/etc/passwd"),
            ("bad.txt", b"\xff\n"),
        ]
    )
    assert docs.tarball_files(data) == ("c" * 40, {"dir/a.md": "é\n", "bad.txt": "�\n"})


def test_wrap(monkeypatch):
    monkeypatch.setattr(docs, "WRAP", 10)
    assert docs._wrap("short") == ["short"]
    assert docs._wrap("one two three four") == ["one two", "three four"]


class Response:
    def __init__(self, url, status=200, chunks=()):
        self.url = httpx.URL(url)
        self.request = httpx.Request("GET", url)
        self.status_code, self.chunks = status, chunks

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("bad", request=self.request, response=None)

    def iter_bytes(self):
        yield from self.chunks


@pytest.mark.parametrize(
    "response,error",
    [
        (Response("https://a.example/x", chunks=[b"ab", b"c"]), None),
        (Response("https://a.example/x", status=404), httpx.HTTPStatusError),
        (Response("http://a.example/x"), ValueError),
        (Response("https://a.example/x", chunks=[b"abc", b"de"]), ValueError),
    ],
)
def test_download(monkeypatch, response, error):
    monkeypatch.setattr(docs, "DOWNLOAD_LIMIT", 4)
    monkeypatch.setattr(httpx, "stream", lambda *a, **kw: contextlib.nullcontext(response))
    if error:
        with pytest.raises(error):
            docs.download("https://a.example/x")
    else:
        assert docs.download("https://a.example/x") == b"abc"


def test_fetch_of_a_repository_reads_its_tarball(monkeypatch):
    urls = []

    def download(url):
        urls.append(url)
        return tarball([("a.md", b"A\n")])

    monkeypatch.setattr(docs, "download", download)
    doc = SimpleNamespace(repo="o/r", ref="main")
    assert docs.fetch(doc) == ("c" * 40, {"a.md": "A\n"})
    assert urls == ["https://codeload.github.com/o/r/tar.gz/refs/heads/main"]


def test_a_failed_build_keeps_the_old_store(tmp_path, monkeypatch):
    cfg = SimpleNamespace(var=tmp_path, docs=[SimpleNamespace(name="a"), SimpleNamespace(name="b")])
    monkeypatch.setattr(docs, "fetch", lambda doc: ("v1", {f"{doc.name}.txt": "x"}))
    docs.build(cfg)

    def fails(doc):
        if doc.name == "b":
            raise httpx.ConnectError("down")
        return "v2", {}

    monkeypatch.setattr(docs, "fetch", fails)
    with pytest.raises(httpx.ConnectError):
        docs.build(cfg)
    db = mcp_docs.connect(docs.store_path(tmp_path))
    assert docs.versions(db) == {"a": "v1", "b": "v1"}
    assert mcp_docs.read(db, "b", "b.txt") == "x" and mcp_docs.read(db, "b", "nope") is None
    assert mcp_docs.connect(tmp_path / "none.sqlite") is None and docs.versions(None) == {}


def test_tarball_size_limit(monkeypatch):
    monkeypatch.setattr(docs, "DOC_LIMIT", 5)
    with pytest.raises(ValueError, match="more than 5 bytes"):
        docs.tarball_files(tarball([("a", b"abc"), ("b", b"abc")]))
