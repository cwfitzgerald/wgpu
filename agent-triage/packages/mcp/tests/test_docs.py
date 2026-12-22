import time
from types import SimpleNamespace

import pytest

from triage_mcp import docs
from triage_overseer import docs as builder


@pytest.fixture
def store(tmp_path, monkeypatch):
    files = {
        "a.txt": "one two two\r\nthree\r\n\r\nfour two\n\n",
        "dir/b.txt": "two" * 100,
        "empty.txt": "",
    }
    cfg = SimpleNamespace(var=tmp_path, docs=[SimpleNamespace(name="d")])
    monkeypatch.setattr(builder, "_state", lambda doc: "s")
    monkeypatch.setattr(builder, "fetch", lambda doc: ("v", files))
    builder.build(cfg)
    return docs.connect(builder.store_path(tmp_path))


def test_grep(store):
    def grep(pattern, path="", limit=100):
        return docs.grep(store, ["d"], path, pattern, limit, 10)

    # One result for each line, with the line numbers of `read`.
    assert grep("two") == ["d:a.txt:1:one two tw", "d:a.txt:4:four two", "d:dir/b.txt:1:twotwotwot"]
    assert docs.read(store, "d", "a.txt") == "one two two\nthree\n\nfour two\n"
    assert grep("^$") == ["d:a.txt:3:"]
    assert grep("e$") == ["d:a.txt:2:three"]
    assert grep("") == [
        "d:a.txt:1:one two tw",
        "d:a.txt:2:three",
        "d:a.txt:3:",
        "d:a.txt:4:four two",
        "d:dir/b.txt:1:twotwotwot",
    ]
    assert grep("two", path="dir") == ["d:dir/b.txt:1:twotwotwot"]
    assert grep("two", limit=2) == ["d:a.txt:1:one two tw", "d:a.txt:4:four two"]
    assert grep(r"o\sf") == []
    for bad in ["(", r"\C", r"\Qa)"]:
        with pytest.raises(ValueError, match="bad pattern"):
            grep(bad)


def test_grep_of_a_long_line_with_many_matches_is_fast(tmp_path, monkeypatch):
    cfg = SimpleNamespace(var=tmp_path, docs=[SimpleNamespace(name="d")])
    monkeypatch.setattr(builder, "WRAP", 3_000_000)
    monkeypatch.setattr(builder, "_state", lambda doc: "s")
    monkeypatch.setattr(builder, "fetch", lambda doc: ("v", {"x.svg": "a" * 2_000_000 + "\nb"}))
    builder.build(cfg)
    db = docs.connect(builder.store_path(tmp_path))
    start = time.monotonic()
    assert docs.grep(db, ["d"], "", ".", 100, 5) == ["d:x.svg:1:aaaaa", "d:x.svg:2:b"]
    assert time.monotonic() - start < 2


SPEC = """= Title

intro word
== One [[one]]
a
word
b
c
word
d
```
# not a heading
```
[[two]]
Two words
---------
word
"""


@pytest.fixture
def spec(tmp_path, monkeypatch):
    header = "/*!\n @abstract word\n */\n@interface A : B\n@protocol C;\n"
    pdf = "1.2 Types ......... 9\n1.2 Types . . . . 9\n1.2 Types\nword\n1.0 | X\n"
    files = {"s.adoc": SPEC, "a.h": header, "p.txt": pdf, "x.json": "# word"}
    cfg = SimpleNamespace(var=tmp_path, docs=[SimpleNamespace(name="d")])
    monkeypatch.setattr(builder, "_state", lambda doc: "s")
    monkeypatch.setattr(builder, "fetch", lambda doc: ("v", files))
    builder.build(cfg)
    return docs.connect(builder.store_path(tmp_path))


def test_outline(spec):
    found = ["1\t= Title", "4\t== One [[one]]", "15\tTwo words"]
    assert docs.outline(spec, "d", "s.adoc") == found
    assert docs.outline(spec, "d", "s.adoc", 5) == found[2:]
    assert docs.outline(spec, "d", "a.h") == ["4\t@interface A : B"]
    assert docs.outline(spec, "d", "p.txt") == ["3\t1.2 Types"]
    assert docs.outline(spec, "d", "x.json") == [] and docs.outline(spec, "d", "no") is None


def test_headings_of_a_pdf():
    text = "Chapter 21\nState Tables\nChapter 21 has\nA.1 Terms\nAppendix B\nMore"
    assert docs.headings("p.txt", text.splitlines()) == [
        (1, "Chapter 21 State Tables"),
        (4, "A.1 Terms"),
        (5, "Appendix B More"),
    ]


def test_headings_of_markdown():
    text = """# A
= not a heading
```cpp
# no
```cpp
# no
```
```x``` is code
# B"""
    assert docs.headings("f.md", text.splitlines()) == [(1, "# A"), (9, "# B")]


def test_grep_shows_the_section_and_the_context(spec):
    def grep(path, context=0, limit=100):
        return docs.grep(spec, ["d"], path, "^.*word$", limit, 80, context)

    assert grep("s.adoc") == [
        "[d:s.adoc, 1: = Title]",
        "d:s.adoc:3:intro word",
        "[d:s.adoc, 4: == One [[one]]]",
        "d:s.adoc:6:word",
        "d:s.adoc:9:word",
        "[d:s.adoc, 15: Two words]",
        "d:s.adoc:17:word",
    ]
    # Groups that touch are one group.
    assert grep("s.adoc", 1) == [
        *["[d:s.adoc, 1: = Title]", "d:s.adoc-2-", "d:s.adoc:3:intro word"],
        *["d:s.adoc-4-== One [[one]]", "d:s.adoc-5-a", "d:s.adoc:6:word", "d:s.adoc-7-b"],
        *["d:s.adoc-8-c", "d:s.adoc:9:word", "d:s.adoc-10-d", "--"],
        *["[d:s.adoc, 15: Two words]", "d:s.adoc-16----------", "d:s.adoc:17:word"],
    ]
    assert grep("s.adoc", limit=2) == ["[d:s.adoc, 1: = Title]", "d:s.adoc:3:intro word"]
    # The comment of a declaration comes before it, so a header shows no section.
    assert grep("a.h") == ["d:a.h:2: @abstract word"]
