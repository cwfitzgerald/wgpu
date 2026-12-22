"""The doc store reads of the tools.

The store is one SQLite file that `triage_overseer.docs.build` writes. It holds the text of each
file of each doc. A file name is a key in the store, never a path on the disk.
"""

import json
import re
import sqlite3
import time
from pathlib import Path

import re2

# The RE2 memory for one pattern. A pattern that needs more is an error.
PATTERN_MEMORY = 8 * 1024 * 1024
# The files that have headings, by suffix: markup, C headers and the text of PDFs.
MARKUP = (".md", ".adoc", ".asciidoc", ".bs", ".htm", ".html")
HEADING = re.compile(r"#{1,6}\s+\S|<h[1-6]\b", re.I)
ASCIIDOC_HEADING = re.compile(r"[#=]{1,6}\s+\S")
FENCE = re.compile(r"\s*```+([^`]*)$")
UNDERLINE = re.compile(r"([=~^-])\1{3,}")
HEADER = re.compile(
    r"@(interface|protocol)\b(?!.*;)|typedef (NS_(ERROR_)?ENUM|NS_OPTIONS|struct)\b"
)
# A line of a table of contents has a row of dots.
NUMBERED = re.compile(r"(\d+|[A-Z])(\.\d+)+ [A-Z](?!.*((\. ?){4}| \| ))")
# The title of a chapter is on the next line.
CHAPTER = re.compile(r"(Chapter \d+|Appendix [A-Z])$")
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


def headings(name: str, lines: list[str]) -> list[tuple[int, str]]:
    """Return the line number and the text of each heading of the file `name`."""
    if name.endswith(".h"):
        return [(n, x) for n, x in enumerate(lines, 1) if HEADER.match(x)]
    if name.endswith(".txt"):
        return [
            (n, " ".join(lines[n - 1 : n + 1]) if CHAPTER.match(x) else x)
            for n, x in enumerate(lines, 1)
            if NUMBERED.match(x) or CHAPTER.match(x)
        ]
    if not name.endswith(MARKUP):
        return []
    heading = ASCIIDOC_HEADING if name.endswith((".adoc", ".asciidoc")) else HEADING
    out, fence = [], False
    for n, line in enumerate(lines, 1):
        mark = FENCE.match(line)
        # A fence with text after it only starts a block.
        if mark and not (fence and mark[1].strip()):
            fence = not fence
        elif fence:
            continue
        elif heading.match(line):
            out.append((n, line))
        elif n > 1 and UNDERLINE.fullmatch(line.rstrip()):
            # A title with a line of the same length below it, after an empty line or an anchor.
            title, before = lines[n - 2].rstrip(), lines[n - 3] if n > 2 else ""
            near = abs(len(title) - len(line.rstrip())) <= 2
            if near and title[:1].isalnum() and (not before.strip() or before.startswith("[[")):
                out.append((n - 1, title))
    return out


def outline(db: sqlite3.Connection, doc: str, name: str, start: int = 1) -> list[str] | None:
    """Return `line<tab>heading` for each heading of a file from the line `start`, or None if there
    is no such file."""
    text = read(db, doc, name)
    if text is None:
        return None
    return [f"{n}\t{heading}" for n, heading in headings(name, text.splitlines()) if n >= start]


def grep(
    db: sqlite3.Connection,
    names: list[str],
    path: str,
    pattern: str,
    limit: int,
    chars: int,
    context: int = 0,
) -> list[str]:
    """Search the docs `names` for the RE2 `pattern`. Return at most `limit` lines.

    A match is `doc:file:line:text`, and each of the `context` lines around it is
    `doc:file-line-text`, with the text cut to `chars` characters. A line `[doc:file, line:
    heading]` comes before the first result below each heading. `path` limits the search to a file
    or a directory.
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
        out += _file(f"{doc_name}:{name}", name, text, regex, limit - len(out), chars, context)
        if len(out) >= limit:
            return out[:limit]
    return out


def _file(where: str, name: str, text: str, regex, limit: int, chars: int, context: int):
    """The result lines of `grep` for one file, named `where`. It stops soon after `limit`."""
    # Bytes: a search from an offset in a str encodes all of the str again.
    data = text.encode()
    matches, line, counted, pos = [], 1, 0, 0
    # `splitlines`, which `read_doc` uses, counts no line after a last line break.
    size = len(data) - data.endswith(b"\n")
    while pos < len(data) and len(matches) < limit and (match := regex.search(data, pos, size)):
        start = data.rfind(b"\n", 0, match.start()) + 1
        end = data.find(b"\n", match.start())
        end = len(data) if end < 0 else end
        line += data.count(b"\n", counted, start)
        counted = start
        matches.append(line)
        # The next line: one result for each line.
        pos = end + 1
    if not matches:
        return []
    lines = text.splitlines()
    # In a header, the comment of a declaration comes before it.
    heads = [] if name.endswith(".h") else headings(name, lines)
    shown = {
        n for m in matches for n in range(max(1, m - context), min(len(lines), m + context) + 1)
    }
    out, found, head, i, last = [], set(matches), None, 0, None
    for n in sorted(shown):
        old = head
        while i < len(heads) and heads[i][0] <= n:
            head, i = heads[i], i + 1
        if context and last is not None and n > last + 1:
            out.append("--")
        if head and head != old and head[0] != n:
            out.append(f"[{where}, {head[0]}: {head[1][:chars]}]")
        mark = ":" if n in found else "-"
        out.append(f"{where}{mark}{n}{mark}{lines[n - 1][:chars]}")
        last = n
    return out
