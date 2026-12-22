import time

import pytest

from triage_mcp import docs


def write(root, files):
    """Write the doc `d` as `agent-docs` does."""
    for name, text in {**files, docs.STATE: '{"version": "two"}'}.items():
        file = root / "d" / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text)
    return root


@pytest.fixture
def store(tmp_path):
    files = {
        "a.txt": "one two two\nthree\n\nfour two\n",
        "dir/b.txt": "two" * 100 + "\n",
        "empty.txt": "",
    }
    return write(tmp_path, files)


def test_grep(store):
    def grep(pattern, path="", limit=100):
        return docs.grep(store, ["d"], path, pattern, limit, 10)

    # One result for each line, with the line numbers of `read`.
    assert grep("two") == ["d:a.txt", "1:one two tw", "4:four two", "d:dir/b.txt", "1:twotwotwot"]
    assert docs.read(store, "d", "a.txt") == "one two two\nthree\n\nfour two\n"
    assert grep("^$") == ["d:a.txt", "3:"]
    assert grep("e$") == ["d:a.txt", "2:three"]
    assert grep("") == [
        *["d:a.txt", "1:one two tw", "2:three", "3:", "4:four two"],
        *["d:dir/b.txt", "1:twotwotwot"],
    ]
    assert grep("two", path="dir") == ["d:dir/b.txt", "1:twotwotwot"]
    assert grep("two", limit=2) == ["d:a.txt", "1:one two tw"]
    assert grep(r"o\sf") == []
    for bad in ["(", r"\C", r"\Qa)"]:
        with pytest.raises(ValueError, match="bad pattern"):
            grep(bad)


def test_grep_of_a_long_line_with_many_matches_is_fast(tmp_path):
    store = write(tmp_path, {"x.svg": "a" * 2_000_000 + "\nb"})
    start = time.monotonic()
    assert docs.grep(store, ["d"], "", ".", 100, 5) == ["d:x.svg", "1:aaaaa", "2:b"]
    assert time.monotonic() - start < 2


@pytest.mark.parametrize(
    "name",
    [
        "../secret.txt",
        "dir/../../secret.txt",
        "{root}/secret.txt",
        "link.txt",
        "up/secret.txt",
        "../d2/x.txt",
        "x" * 300,
    ],
)
def test_a_read_stays_in_the_directory_of_the_doc(store, name):
    (store / "secret.txt").write_text("two")
    (store / "d" / "link.txt").symlink_to(store / "secret.txt")
    (store / "d" / "up").symlink_to(store)
    # The name of another doc can start with the name of this one.
    (store / "d2").mkdir()
    (store / "d2" / "x.txt").write_text("two")
    name = name.format(root=store)
    assert docs.read(store, "d", name) is None and docs.outline(store, "d", name) is None
    assert docs.grep(store, ["d"], name, "two", 9, 9) == [] and not docs.exists(store, "d", name)
    for path in ("..", "up", str(store)):
        assert docs.list_dir(store, "d", path) is None
        assert docs.grep(store, ["d"], path, "two", 9, 9) == []
    assert not any("link" in x or "up" in x for x in docs.grep(store, ["d"], "", "two", 99, 9))


def test_the_state_is_not_a_file_of_the_doc(store):
    assert docs.list_dir(store, "d", "") == ["a.txt", "dir/", "empty.txt"]
    for name in (docs.STATE, docs.STATE.upper()):
        assert docs.read(store, "d", name) is None
    assert docs.grep(store, ["d"], "", "version", 9, 9) == []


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
def spec(tmp_path):
    header = "/*!\n @abstract word\n */\n@interface A : B\n@protocol C;\n"
    pdf = "1.2 Types ......... 9\n1.2 Types . . . . 9\n1.2 Types\nword\n1.0 | X\n"
    files = {"s.adoc": SPEC, "a.h": header, "p.txt": pdf, "x.json": "# word"}
    return write(tmp_path, files)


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
        *["d:s.adoc", "[1: = Title]", "3:intro word", "[4: == One [[one]]]", "6:word", "9:word"],
        *["[15: Two words]", "17:word"],
    ]
    # Groups that touch are one group.
    assert grep("s.adoc", 1) == [
        *["d:s.adoc", "[1: = Title]", "2-", "3:intro word", "4-== One [[one]]", "5-a", "6:word"],
        *["7-b", "8-c", "9:word", "10-d", "--", "[15: Two words]", "16----------", "17:word"],
    ]
    assert grep("s.adoc", limit=2) == ["d:s.adoc", "[1: = Title]"]
    # The comment of a declaration comes before it, so a header shows no section.
    assert grep("a.h") == ["d:a.h", "2: @abstract word"]


def test_grep_text():
    # The line numbers are those of `splitlines`, also after a line break that is not `\\n`.
    text = "a\r\nb\x0cFAIL x\nc\n"
    assert docs.grep_text(text, "FAIL|c$", 9, 80) == ["3:FAIL x", "4:c"]
    assert docs.grep_text(text, "FAIL", 9, 80, 1) == ["2-b", "3:FAIL x", "4-c"]
    assert docs.grep_text(text, "", 2, 80) == ["1:a", "2:b"]
    with pytest.raises(ValueError, match="bad pattern"):
        docs.grep_text(text, "(", 9, 80)
