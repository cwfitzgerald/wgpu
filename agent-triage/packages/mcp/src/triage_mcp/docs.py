"""The doc store reads of the tools, and the RE2 search of a text.

The store is a directory that `agent-docs` writes: a directory of text files for each doc. The model
chooses the names of the files, so each read checks that the file is in the directory of its doc.
"""

import re
import time
from collections.abc import Iterator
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
# The file of a doc that holds its version. It is not a part of the doc.
STATE = ".state.json"


def _path(store: Path, doc: str, name: str) -> Path | None:
    """Return the path of `name` in `doc`, or None if there is none in the directory of the doc."""
    root = (store / doc).resolve()
    try:
        path = (root / name).resolve(strict=True)
    except OSError:
        return None
    # The file system can ignore case.
    return path if path.is_relative_to(root) and path.name.casefold() != STATE else None


def read(store: Path, doc: str, name: str) -> str | None:
    path = _path(store, doc, name)
    return path.read_text("utf-8") if path and path.is_file() else None


def list_dir(store: Path, doc: str, name: str) -> list[str] | None:
    """Return the entries of the directory `name` of `doc`, with `/` after a directory."""
    path = _path(store, doc, name)
    if not path or not path.is_dir():
        return None
    return sorted(p.name + "/" * p.is_dir() for p in path.iterdir() if p.name != STATE)


def _files(store: Path, doc: str, name: str) -> Iterator[tuple[str, Path]]:
    """Yield the name and the path of the file `name` of `doc`, or of each file below it."""
    path = _path(store, doc, name)
    if path and path.is_file():
        yield name, path
    elif path:
        root = (store / doc).resolve()
        for file in sorted(path.rglob("*")):
            if file.name != STATE and file.is_file() and not file.is_symlink():
                yield file.relative_to(root).as_posix(), file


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


def outline(store: Path, doc: str, name: str, start: int = 1) -> list[str] | None:
    """Return `line<tab>heading` for each heading of a file from the line `start`, or None if there
    is no such file."""
    text = read(store, doc, name)
    if text is None:
        return None
    return [f"{n}\t{heading}" for n, heading in headings(name, text.splitlines()) if n >= start]


def exists(store: Path, doc: str, name: str) -> bool:
    return _path(store, doc, name) is not None


def _compile(pattern: str):
    """Compile an RE2 pattern for a search of a whole file, which is faster than one of each line.
    A match cannot cross a line break, and `^` and `$` match at each line."""
    if r"\C" in pattern:
        # `\C` matches one byte, also a line break.
        raise ValueError(r"bad pattern: \C is not allowed")
    options = re2.Options()
    options.max_mem = PATTERN_MEMORY
    options.log_errors = False
    try:
        # Check the pattern alone, so that it cannot close the group around it.
        re2.compile(pattern, options)
        options.never_nl = True
        return re2.compile(f"(?m)(?:{pattern})".encode(), options)
    except re2.error as e:
        raise ValueError(f"bad pattern: {e}") from e


def grep_text(text: str, pattern: str, limit: int, chars: int, context: int = 0) -> list[str]:
    """Search `text` as `grep` searches a file. Return at most `limit` lines."""
    # One kind of line break, so that the lines have the numbers of `splitlines`.
    data = "\n".join(text.splitlines()).encode()
    return _file("", data, _compile(pattern), limit, chars, context)[:limit]


def grep(
    store: Path,
    names: list[str],
    path: str,
    pattern: str,
    limit: int,
    chars: int,
    context: int = 0,
) -> list[str]:
    """Search the docs `names` for the RE2 `pattern`. Return at most `limit` lines.

    A line `doc:file` comes before the results of a file. A match is `line:text`, and each of the
    `context` lines around it is `line-text`, with the text cut to `chars` characters. A line
    `[line: heading]` comes before the first result below each heading. `path` limits the search to
    a file or a directory.
    """
    regex = _compile(pattern)
    out, deadline = [], time.monotonic() + SEARCH_TIME
    for doc in names:
        for name, file in _files(store, doc, path):
            if time.monotonic() > deadline:
                raise ValueError(f"the search took more than {SEARCH_TIME} seconds; narrow it")
            found = _file(name, file.read_bytes(), regex, limit - len(out), chars, context)
            if found:
                out += [f"{doc}:{name}", *found]
            if len(out) >= limit:
                return out[:limit]
    return out


def _file(name: str, data: bytes, regex, limit: int, chars: int, context: int):
    """The result lines of `grep` for the file `name`. It stops soon after `limit`."""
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
    lines = data.decode().splitlines()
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
            out.append(f"[{head[0]}: {head[1][:chars]}]")
        mark = ":" if n in found else "-"
        out.append(f"{n}{mark}{lines[n - 1][:chars]}")
        last = n
    return out
