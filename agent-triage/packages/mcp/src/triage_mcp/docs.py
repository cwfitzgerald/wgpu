"""The doc store reads of the tools.

The store is one SQLite file that `triage_overseer.docs.build` writes. It holds the text of each
file of each doc. A file name is a key in the store, never a path on the disk.
"""

import json
import sqlite3
import time
from pathlib import Path

import re2

# The RE2 memory for one pattern. A pattern that needs more is an error.
PATTERN_MEMORY = 8 * 1024 * 1024
# The time limit of one search, in seconds. The check runs between files.
SEARCH_TIME = 20


def connect(path: Path) -> sqlite3.Connection | None:
    """Open the store to read, or return None if there is none."""
    if not path.is_file():
        return None
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, check_same_thread=False)


def read(db: sqlite3.Connection, doc: str, name: str) -> str | None:
    row = db.execute("SELECT text FROM file WHERE doc = ? AND name = ?", (doc, name)).fetchone()
    return row[0] if row else None


def list_dir(db: sqlite3.Connection, doc: str, path: str) -> list[str] | None:
    """Return the entries of the directory `path` of `doc`, with `/` after a directory."""
    prefix = f"{path}/" if path else ""
    names = db.execute(
        "SELECT name FROM file WHERE doc = ? AND substr(name, 1, ?) = ?",
        (doc, len(prefix), prefix),
    )
    entries = set()
    for (name,) in names:
        first, slash, _ = name[len(prefix) :].partition("/")
        entries.add(first + slash)
    return sorted(entries) or None


def grep(
    db: sqlite3.Connection, names: list[str], path: str, pattern: str, limit: int, chars: int
) -> list[str]:
    """Return at most `limit` lines `doc:file:line:text` of the docs `names` that match the RE2
    `pattern`, each cut to `chars` characters of text. `path` limits the search to a file or a
    directory.
    """
    if r"\C" in pattern:
        # `\C` matches one byte, also a line break.
        raise ValueError(r"bad pattern: \C is not allowed")
    options = re2.Options()
    options.max_mem = PATTERN_MEMORY
    options.log_errors = False
    try:
        # Check the pattern alone, so that it cannot close the group around it.
        re2.compile(pattern, options)
        # One search of each file, faster than one of each line. A match cannot cross a line
        # break, and `^` and `$` match at each line.
        options.never_nl = True
        regex = re2.compile(f"(?m)(?:{pattern})".encode(), options)
    except re2.error as e:
        raise ValueError(f"bad pattern: {e}") from e
    rows = db.execute(
        "SELECT doc, name, text FROM file WHERE doc IN (SELECT value FROM json_each(?1))"
        " AND (?2 = '' OR name = ?2 OR substr(name, 1, length(?2) + 1) = ?2 || '/')"
        " ORDER BY doc, name",
        (json.dumps(names), path),
    )
    out, deadline = [], time.monotonic() + SEARCH_TIME
    for doc_name, name, text in rows:
        if time.monotonic() > deadline:
            raise ValueError(f"the search took more than {SEARCH_TIME} seconds; narrow it")
        # Bytes: a search from an offset in a str encodes all of the str again.
        data = text.encode()
        line, counted, pos = 1, 0, 0
        # `splitlines`, which `read_doc` uses, counts no line after a last line break.
        size = len(data) - data.endswith(b"\n")
        while pos < len(data) and (match := regex.search(data, pos, size)):
            start = data.rfind(b"\n", 0, match.start()) + 1
            end = data.find(b"\n", match.start())
            end = len(data) if end < 0 else end
            line += data.count(b"\n", counted, start)
            counted = start
            text = data[start:end].decode()[:chars]
            out.append(f"{doc_name}:{name}:{line}:{text}")
            if len(out) >= limit:
                return out
            # The next line: one result for each line.
            pos = end + 1
    return out
