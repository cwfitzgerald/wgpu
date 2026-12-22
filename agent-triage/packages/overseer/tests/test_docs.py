import contextlib
import io
import subprocess
import tarfile
from types import SimpleNamespace

import httpx
import pytest

from triage_mcp import docs as mcp_docs
from triage_overseer import docs, markup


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
    assert docs.tarball_files(data, []) == ("c" * 40, {"dir/a.md": "é\n", "bad.txt": "�\n"})


def test_wrap(monkeypatch):
    monkeypatch.setattr(docs, "WRAP", 10)
    assert docs._wrap("short") == ["short"]
    assert docs._wrap("one two three four") == ["one two", "three four"]
    assert docs._wrap("  a" + "b" * 20 + " c") == [" ", "abbbbbbbbb", "bbbbbbbbbb", "b c"]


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
    doc = SimpleNamespace(repo="o/r", ref="main", paths=[])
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
        docs.tarball_files(tarball([("a", b"abc"), ("b", b"abc")]), [])


def test_tarball_paths():
    data = tarball([("d/a.md", b"A\n"), ("d/e/b.md", b"B\n"), ("x/c.md", b"C\n")])
    assert docs.tarball_files(data, ["d/*.md"])[1] == {"d/a.md": "A\n"}
    assert set(docs.tarball_files(data, ["d/**/*.md", "x/c.md"])[1]) == {
        *["d/a.md", "d/e/b.md", "x/c.md"]
    }
    with pytest.raises(ValueError, match="no file matches .'gone"):
        docs.tarball_files(data, ["d/*.md", "gone/*.md"])


def test_sdk_files(tmp_path, monkeypatch):
    headers = tmp_path / "System/Library/Frameworks/Metal.framework/Headers"
    headers.mkdir(parents=True)
    (headers / "A.h").write_text("a")
    (headers / "module.map").write_text("m")
    values = {"--show-sdk-path": str(tmp_path), "--show-sdk-version": "27.0"}

    def run(args, **_):
        return subprocess.CompletedProcess(args, 0, values[args[-1]] + "\n", "")

    monkeypatch.setattr(subprocess, "run", run)
    pattern = "Metal.framework/Headers/*.h"
    files = {"Metal.framework/Headers/A.h": "a"}
    doc = SimpleNamespace(repo=None, sdk=[pattern])
    assert docs.fetch(doc) == ("macOS SDK 27.0", files)
    with pytest.raises(ValueError, match="no file matches"):
        docs.sdk_files([pattern, "Gone.framework/*.h"])
    failed = subprocess.CompletedProcess([], 1, "", "no tools")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: failed)
    with pytest.raises(ValueError, match="no tools"):
        docs.sdk_files([pattern])


def test_markdown():
    text = """---
title: "Name::F (d3d12.h)"
ms.date: 1
---

## -returns

See <a href="/x">the <b>F</b></a> and [**G**](/y(v=vs.85)), a<br/>b, `vector<float, 4>`, x &lt; y.
At most 2<sup>27</sup>, D3D12\\_HEAP, `F<DT>[[x]](y) \\_`, a&nbsp;b, a \\| b, \\# c.

<ul>
<li>One</li>
</ul>
<table>
<tr><th>A</th>
<th>B</th></tr>
<tr><td>1
 2</td><td></td></tr>
</table>

```cpp
#include <d3d12.h>
a<b>c; [x](y)


```
"""
    lines = markup.clean("f.md", text).splitlines()
    assert lines[:6] == [
        "# Name::F (d3d12.h)",
        "",
        "## -returns",
        "",
        "See the F and **G**, a b, `vector<float, 4>`, x < y.",
        r"At most 2^(27), D3D12_HEAP, `F<DT>[[x]](y) \_`, a b, a \| b, \# c.",
    ]
    assert lines[-4:] == ["a<b>c; [x](y)", "", "", "```"]
    for line in [" - One", "A | B", "1 2 | ", "#include <d3d12.h>", "a<b>c; [x](y)"]:
        assert line in lines, line
    # A text with its own title keeps it, and other kinds of file do not change.
    assert markup.clean("f.md", "---\ntitle: T\n---\n# Own\n") == "# Own\n"
    assert markup.clean("f.adoc", text) == text


def test_html():
    text = """<style>x</style><h1>Spec</h1><h3 id=a></h3><p>One
<a href=#b>two</a><sup>(3)</sup><br>three<ul><li>item</ul>
<pre>
op  dst
  x &lt; y
</pre>
<table><tr><td># a<td>b
<tr><td>c</td><td>d</table>
<h2>Next</h2>after<table><tr><td>e<h2>Last</h2>kept"""
    lines = [x for x in markup.clean("s.htm", text).splitlines() if x]
    assert lines == [
        *["# Spec", "One two^((3))", "three", "- item", "op  dst", "  x < y"],
        # A row or a table with no end tag keeps the text after it.
        *[" # a | b", "c | d", "## Next", "after", "e", "## Last", "kept"],
    ]
