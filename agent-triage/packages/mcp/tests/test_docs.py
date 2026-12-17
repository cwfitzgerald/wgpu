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
    monkeypatch.setattr(builder, "fetch", lambda doc: ("v", {"x.svg": "a" * 2_000_000 + "\nb"}))
    builder.build(cfg)
    db = docs.connect(builder.store_path(tmp_path))
    start = time.monotonic()
    assert docs.grep(db, ["d"], "", ".", 100, 5) == ["d:x.svg:1:aaaaa", "d:x.svg:2:b"]
    assert time.monotonic() - start < 2
