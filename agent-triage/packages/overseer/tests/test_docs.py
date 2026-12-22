import contextlib
import io
import json
import sqlite3
import subprocess
import tarfile
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import httpx
import pytest

from triage_core.config import Doc
from triage_mcp import docs as mcp_docs
from triage_overseer import docs, markup, pdf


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


def test_build_fetches_only_the_docs_that_changed(tmp_path, monkeypatch):
    names = ["a", "b", "c"]
    cfg = SimpleNamespace(var=tmp_path, docs_hours=24, docs=[Doc(n, n) for n in names])
    states, fetched, down = dict.fromkeys(names, "1"), [], {"c"}

    def fetch(doc):
        fetched.append(doc.name)
        if doc.name in down:
            raise httpx.ConnectError("down")
        return f"v{states[doc.name]}", {"f.txt": f"{doc.name}{states[doc.name]}"}

    def texts():
        with contextlib.closing(mcp_docs.connect(docs.store_path(tmp_path))) as db:
            return docs.versions(db), [mcp_docs.read(db, n, "f.txt") for n in names]

    monkeypatch.setattr(docs, "_state", lambda doc: states[doc.name])
    monkeypatch.setattr(docs, "fetch", fetch)
    assert docs.stale(cfg, datetime.now(UTC))
    # A doc that fails does not stop the others.
    assert docs.build(cfg) == ["c"]
    assert texts() == ({"a": "v1", "b": "v1"}, ["a1", "b1", None])
    assert not docs.stale(cfg, datetime.now(UTC) + timedelta(hours=23))
    assert docs.stale(cfg, datetime.now(UTC) + timedelta(hours=25))
    fetched.clear()
    down.clear()
    states["a"] = "2"
    assert docs.build(cfg) == [] and fetched == ["a", "c"]
    assert texts() == ({"a": "v2", "b": "v1", "c": "v1"}, ["a2", "b1", "c1"])
    # A changed doc that fails keeps its old text, and the next build tries again.
    fetched.clear()
    down.add("b")
    states["b"] = "2"
    assert docs.build(cfg) == ["b"] and docs.build(cfg) == ["b"] and fetched == ["b", "b"]
    assert texts()[1] == ["a2", "b1", "c1"]
    # A doc that is not in the config is not in the store.
    cfg.docs.pop()
    docs.build(cfg)
    assert texts()[0] == {"a": "v2", "b": "v1"}
    assert mcp_docs.connect(tmp_path / "none.sqlite") is None and docs.versions(None) == {}


@pytest.mark.parametrize("bad", ["text", "table"])
def test_a_store_that_cannot_be_read_is_written_again(tmp_path, monkeypatch, bad):
    cfg = SimpleNamespace(var=tmp_path, docs_hours=24, docs=[Doc("a", "A")])
    monkeypatch.setattr(docs, "_state", lambda doc: "1")
    monkeypatch.setattr(docs, "fetch", lambda doc: ("v", {"f.txt": "x"}))
    path = docs.store_path(tmp_path)
    if bad == "text":
        path.write_text("not a database " * 99)
    else:
        with contextlib.closing(sqlite3.connect(path)) as db:
            db.execute("CREATE TABLE doc (name, version)")
    assert docs.stale(cfg, datetime.now(UTC))
    assert docs.build(cfg) == [] and not docs.stale(cfg, datetime.now(UTC))


def test_an_sdk_doc_needs_a_mac(tmp_path, monkeypatch):
    cfg = SimpleNamespace(var=tmp_path, docs=[Doc("a", "A"), Doc("m", "M", sdk=["A.h"])])
    monkeypatch.setattr(docs, "_state", lambda doc: "1")
    monkeypatch.setattr(docs, "fetch", lambda doc: ("v", {"f.txt": "x"}))
    for xcrun, names in ((None, ["a"]), ("/usr/bin/xcrun", ["a", "m"])):
        monkeypatch.setattr(docs.shutil, "which", lambda name, xcrun=xcrun: xcrun)
        assert docs.build(cfg) == []
        with contextlib.closing(mcp_docs.connect(docs.store_path(tmp_path))) as db:
            assert list(docs.versions(db)) == names


def test_state(monkeypatch):
    marks = {"etag": "1"}
    seen = []

    def head(url, **kw):
        seen.append(url)
        request = httpx.Request("HEAD", url)
        return httpx.Response(200, headers=marks, request=request)

    monkeypatch.setattr(httpx, "head", head)
    doc = Doc("a", "A", repo="o/r", ref="main")
    first = docs._state(doc)
    assert docs._state(doc) == first
    assert seen[0] == "https://codeload.github.com/o/r/tar.gz/refs/heads/main"
    marks["etag"] = "2"
    second = docs._state(doc)
    doc.paths = ["x/*"]
    assert len({first, second, docs._state(doc)}) == 3
    # An archived file has only the date of its original.
    marks.clear()
    marks["x-archive-orig-last-modified"] = "3"
    assert docs._state(doc) != second
    seen.clear()
    docs._state(Doc("a", "A", apple=["b/x", "a/y", "a/z"]))
    index = "https://developer.apple.com/tutorials/data/index/"
    assert seen == [f"{index}a", f"{index}b"]
    # With no mark, the fetch cannot be skipped.
    marks.clear()
    with pytest.raises(ValueError, match="no ETag"):
        docs._state(doc)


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


APPLE_PAGE = """<!--
{
  "availability" : [
    "iOS: 8.0.0 -",
    "macOS: 10.11.0 - 13.0.0",
    "tvOS: -"
  ],
  "identifier" : "/documentation/Metal/MTLDevice/makeBuffer(length:)",
  "symbol" : {
    "preciseIdentifier" : "c:objc(pl)MTLDevice(im)newBufferWithLength:"
  },
  "title" : "makeBuffer(length:)"
}
-->

# makeBuffer(length:)

Makes a [`MTLBuffer`](/documentation/Metal/MTLBuffer). See <doc://com.apple.documentation/documentation/MetalFX>.

    Set     `length`     to a multiple of     [`x(_:)`](/documentation/Metal/x(_:))     bytes.

```
a     = b<c>     [[x]]
```

|Type                                                              |
|------------------------------------------------------------------|
|``doc://com.apple.metal/documentation/Metal/MTLTextureType/type1D``|

---

Copyright &copy; 2026 Apple Inc. All rights reserved. | [Terms of Use](https://a.example)
"""


def test_apple_page():
    name, text = markup.from_apple(APPLE_PAGE)
    assert name == "Metal/MTLDevice/makeBuffer(length:).md"
    assert [x for x in text.splitlines() if x] == [
        "# makeBuffer(length:)",
        "Symbol: `c:objc(pl)MTLDevice(im)newBufferWithLength:`",
        "Availability: iOS 8.0.0, macOS 10.11.0 (deprecated in 13.0.0)",
        "Makes a `MTLBuffer`. See `MetalFX`.",
        "    Set `length` to a multiple of `x(_:)` bytes.",
        *["```", "a     = b<c>     [[x]]", "```"],
        *["|Type   |", "|---|", "|`MTLTextureType/type1D`|"],
    ]
    # An article has no symbol and no versions.
    article = (
        '<!--\n{"identifier": "/documentation/Metal/an-article"}\n-->\n\n# An article\n\nText.\n'
    )
    assert markup.from_apple(article) == ("Metal/an-article.md", "# An article\n\nText.\n")


def test_apple_files(monkeypatch):
    site = "https://developer.apple.com"
    makebuffer = "/documentation/metal/mtldevice/makebuffer(length:)"
    swift = [{"path": "/documentation/metal/mtldevice", "children": [{"path": makebuffer}]}]
    # A group has no path, and a framework can list a page of another one.
    objc = [
        {"children": [{"path": "/documentation/metal/mtlheap"}, {"path": "/documentation/x/y"}]}
    ]
    bodies = {
        f"{site}/tutorials/data/index/metal": json.dumps(
            {"interfaceLanguages": {"swift": swift, "occ": objc}}
        ),
        f"{site}/documentation/metal/mtldevice/makebuffer%28length%3A%29.md": APPLE_PAGE,
        f"{site}/documentation/metal/mtlheap.md": APPLE_PAGE.replace("MTLDevice", "MTLHeap"),
    }
    failures = {f"{site}/documentation/metal/mtlheap.md": 2}
    pauses = []

    def download(url, client):
        if failures.get(url):
            failures[url] -= 1
            raise httpx.ReadTimeout("slow")
        return bodies[url].encode()

    monkeypatch.setattr(docs, "download", download)
    monkeypatch.setattr(docs.time, "sleep", pauses.append)
    version, files = docs.apple_files(["metal/mtldevice/**", "metal/mtlheap"])
    assert len(version) == 12 and len(pauses) == 2
    assert set(files) == {
        *["Metal/MTLDevice/makeBuffer(length:).md", "Metal/MTLHeap/makeBuffer(length:).md"]
    }
    with pytest.raises(ValueError, match="no page matches .'metal/gone"):
        docs.apple_files(["metal/mtlheap", "metal/gone/**"])
    failures[f"{site}/documentation/metal/mtlheap.md"] = 3
    with pytest.raises(ValueError, match="mtlheap.md failed: ReadTimeout"):
        docs.apple_files(["metal/mtlheap"])


def test_markdown():
    text = """---
title: "Name::F (d3d12.h)"
ms.date: 1
---

## -returns

See <a href="/x">the <b>F</b></a> and [**G**](/y(v=vs.85)), a<br/>b, `vector<float, 4>`, x &lt; y.
At most 2<sup>27</sup>, D3D12\\_HEAP, `F<DT>[[x]](y) \\_`, a&nbsp;b, a \\| b, s\\#.
\\# d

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
    assert lines[:7] == [
        "# Name::F (d3d12.h)",
        "",
        "## -returns",
        "",
        "See the F and **G**, a b, `vector<float, 4>`, x < y.",
        r"At most 2^(27), D3D12_HEAP, `F<DT>[[x]](y) \_`, a b, a \| b, s#.",
        r"\# d",
    ]
    assert lines[-4:] == ["a<b>c; [x](y)", "", "", "```"]
    for line in [" - One", "A | B", "1 2 | ", "#include <d3d12.h>", "a<b>c; [x](y)"]:
        assert line in lines, line
    # A text with its own title keeps it, and other kinds of file do not change.
    assert markup.clean("f.md", "---\ntitle: T\n---\n# Own\n") == "# Own\n"
    assert markup.clean("f.adoc", text) == text


def test_html():
    text = """<style>x</style><h1>Spec</h1><h3 id=a></h3><p>One
<a href=#b>two</a><sup>(3)</sup><br>three<ul><li>item<li>
<div><p>in a block</p></div><ol><li><p>nested</p></ol><li><h4>head</h4></ul>
<pre>
op  dst
  x &lt; y
</pre>
<table><tr><td># a<td>b
<tr><td>c</td><td><p>d</p><p>e</p><ul><li>f</ul></table>
<h2>Next</h2>after<table><tr><td>e<h2>Last</h2>kept"""
    lines = [x for x in markup.clean("s.htm", text).splitlines() if x]
    assert lines == [
        *[
            "# Spec",
            "One two (3)",
            "three",
            "- item",
            "- in a block",
            "  - nested",
            "- #### head",
            "op  dst",
            "  x < y",
        ],
        # A row or a table with no end tag keeps the text after it.
        *[" # a | b", "c | d e - f", "## Next", "after", "e", "## Last", "kept"],
    ]


def test_html_cells_that_cover_more_than_one_column_or_row():
    text = """<table><tr><th colspan=3>All</th></tr>
<tr><th rowspan=2>F<th colspan=2>Uses<th>Note<tr><th>a<th>b<th>c
<tr><td>x<td rowspan=2>1<td>2<td>n<tr><td>y<td>3<td>m</table>
<table><tr><td>z<td>4</table>e<sup>(e-15)</sup><img src=a/b.png><img alt="A b">"""
    assert markup.clean("s.htm", text).splitlines() == [
        *["All", "F | Uses | Uses | Note", "F | a | b | c", "x | 1 | 2 | n", "y | 1 | 3 | m"],
        *["z | 4", "e^(e-15)[image: b.png][image: A b]"],
    ]


def test_html_rows_of_two_cells():
    row = "<table><tr><td colspan={}>{}<td colspan=2>{}</table>"
    # A value of two columns, two color channels, and the name of a row before an arrow.
    assert markup.from_html(row.format(1, "x + y", "exact")) == "x + y | exact | exact\n"
    assert markup.from_html(row.format(2, "R", "X")) == "R | R | X | X\n"
    assert markup.from_html(row.format(9, "A_BIT", "↓")) == "A_BIT | ↓ | ↓\n"
    assert markup.from_html(row.format(0, "a", "b")) == "a | b | b\n"


def test_html_scripts_and_formulas():
    text = "<p>128 <sup>2</sup>, 2<sup>27</sup>, x<sub>0</sub>, f<sub>max</sub>"
    assert markup.from_html(text) == "128 [^2], 2^(27), x_0, f_(max)\n"
    simple = '<span class="katex"><span class="mord">x</span><span>≤1</span></span>'
    # KaTeX puts the denominator first.
    fraction = '<span class="katex"><span class="vlist"><span>2</span><span>c</span></span></span>'
    text = f"<p>a <span>b</span> {simple} and {fraction} c"
    assert markup.from_html(text) == "a b x≤1 and [formula] c\n"


def pdf_chars(*runs):
    """Characters 5 wide on one line, from runs of `(text, size, raise, gap before, font)`."""
    out, x = [], 0.0
    for text, size, up, gap, font in runs:
        x += gap
        for c in text:
            at = {"x0": x, "x1": x + 5, "top": 90 - up, "bottom": 100 - up, "doctop": 90 - up}
            out.append(at | {"text": c, "size": size, "fontname": f"ABCDEF+{font}"})
            x += 5
    return out


@pytest.mark.parametrize(
    ("runs", "text"),
    [
        ([("2", 10, 0, 0, "CMR10"), ("27", 7, 4, 0, "CMR7")], "2^(27)"),
        ([("c", 10, 0, 0, "CMMI10"), ("s", 7, -2, 0, "CMMI7")], "c_s"),
        # The numerator of a fraction is no exponent.
        ([("(", 10, 0, 0, "CMR10"), ("a", 7, 4, 0, "CMMI7")], "(a"),
        ([("i", 10, 0, 0, "CMMI10"), ("2", 7, 4, 0, "NimbusRomNo9L")], "i[^2]"),
        # The footnote marks of Metal.
        ([("F", 16, 0, 0, "Helvetica"), ("1", 9, 7, 3.6, "Helvetica")], "F[^1]"),
        (
            [
                ("f", 10, 0, 0, "Helvetica"),
                ("2", 6, 4, 2, "Helvetica"),
                ("3", 6, 4, 2, "Helvetica"),
            ],
            "f[^2 3]",
        ),
    ],
)
def test_pdf_scripts(runs, text):
    chars = pdf_chars(*runs)
    pdf._scripts(chars)
    assert "".join(c["text"] for c in chars) == text


def test_pdf_hyphens():
    assert pdf._join("a trans-\nlated word, translated") == "a translated\nword, translated"
    assert pdf._join("MAX_TEXTURE-\nUNITS x") == "MAX_TEXTUREUNITS\nx"
    # The joined digits and letters are also in the text.
    for text in ("tables 8.10- 8.11 and 108", "f(x- 1) x1", "a- b ab", "A_EVALUA- 243, x"):
        assert pdf._join(text) == text


def test_markdown_tables():
    # The dashes and spaces that align a column go, but not a minus sign.
    assert markup.from_markdown("|     -2^31 | a      |\n|-------|") == "|   -2^31 | a   |\n|---|"
    text = "| a      | b |\n|--------|---|\n<table>x</p>y<tr><td>1</td></tr></table>\n"
    assert markup.clean("f.md", text) == "| a   | b |\n|---|---|\nx y1\n"


def test_valid_usage(monkeypatch):
    listed = "If:\n<ul><li>a</li><li>b</li></ul>\nthen c"
    rule = {"vuid": "VUID-vkCmdDraw-None-1", "text": "<code>a</code>\n<strong>must</strong> be 2"}
    monkeypatch.setattr(
        docs,
        "download",
        lambda url: json.dumps(
            {"validation": {"A": {"core": [{"vuid": "V", "text": listed}]}}}
        ).encode(),
    )
    _, files = docs.fetch(Doc("vuid", "V", urls=["https://a.example/r/validusage.json"]))
    assert files == {"validusage.md": "# A\n\nV: If: - a - b; then c\n"}
    text = json.dumps({"validation": {"vkCmdDraw": {"core": [rule]}, "B": {"core": [rule]}}})
    monkeypatch.setattr(docs, "download", lambda url: text.encode())
    _, files = docs.fetch(Doc("vuid", "V", urls=["https://a.example/r/validusage.json"]))
    line = "VUID-vkCmdDraw-None-1: a must be 2\n"
    assert files == {"validusage.md": f"# vkCmdDraw\n\n{line}\n# B\n\n{line}"}
