"""The docs that the model can read: their download, their conversion to text, and their store.

A doc is a GitHub repository, read from its tarball, or a list of PDFs. `triage-harness docs`
writes the text of each file of each doc to one SQLite file, the store. The doc tools of the model
read the store. A file name is a key in the store, never a path on the disk. pdfplumber parses
each PDF in the process of the harness, so each URL of the config must be a source that the
operator trusts.
"""

import contextlib
import hashlib
import io
import json
import os
import sqlite3
import tarfile
import textwrap
import time
from pathlib import Path

import httpx
import re2

from triage_overseer.config import Config, Doc

DOWNLOAD_LIMIT = 64 * 1024 * 1024
# The text of one doc stops at this size.
DOC_LIMIT = 512 * 1024 * 1024
# A larger file of a repository is not stored.
FILE_LIMIT = 8 * 1024 * 1024
# The tools cut a line at 300 characters, so the text of a PDF wraps at this width.
WRAP = 200
TARBALL = "https://codeload.github.com/{repo}/tar.gz/refs/heads/{ref}"
# The RE2 memory for one pattern. A pattern that needs more is an error.
PATTERN_MEMORY = 8 * 1024 * 1024
# The time limit of one search, in seconds. The check runs between files.
SEARCH_TIME = 20


def store_path(var: Path) -> Path:
    return var / "docs.sqlite"


def download(url: str) -> bytes:
    """Return the body at `url`. Stop at `DOWNLOAD_LIMIT` bytes."""
    data = bytearray()
    with httpx.stream("GET", url, timeout=60, follow_redirects=True) as resp:
        resp.raise_for_status()
        if resp.url.scheme != "https":
            raise ValueError(f"{url} is not on https")
        for chunk in resp.iter_bytes():
            data += chunk
            if len(data) > DOWNLOAD_LIMIT:
                raise ValueError(f"{url} is larger than {DOWNLOAD_LIMIT} bytes")
    return bytes(data)


def tarball_files(data: bytes) -> tuple[str, dict[str, str]]:
    """Return the commit of a GitHub tarball and the text of each of its text files, by path.

    A file with a NUL byte or of more than `FILE_LIMIT` bytes is not text.
    """
    files, total = {}, 0
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for member in tar:
            if not member.isfile() or member.size > FILE_LIMIT:
                continue
            total += member.size
            if total > DOC_LIMIT:
                raise ValueError(f"the tarball has more than {DOC_LIMIT} bytes of files")
            raw = tar.extractfile(member).read()
            if b"\0" not in raw:
                # GitHub puts each file under `<name>-<ref>/`.
                files[member.name.partition("/")[2]] = raw.decode(errors="replace")
        # GitHub puts the commit in the global header.
        commit = tar.pax_headers.get("comment", "")
    return commit, files


def _wrap(line: str) -> list[str]:
    if len(line) <= WRAP:
        return [line]
    return textwrap.wrap(line, WRAP, break_on_hyphens=False) or [""]


def pdf_text(data: bytes) -> str:
    """Return the text of a PDF, with a line `[page N]` before each page.

    Each row of a table is one line, with ` | ` between its cells.
    """
    import pdfplumber

    def text(page, top: float, bottom: float) -> list[str]:
        if bottom <= top:
            return []
        region = page.crop((0, top, page.width, bottom))
        return (region.extract_text() or "").splitlines()

    out = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for n, page in enumerate(pdf.pages, 1):
            # Some PDFs print bold text twice.
            page = page.dedupe_chars()
            out.append(f"[page {n}]")
            top = 0.0
            for table in sorted(page.find_tables(), key=lambda t: t.bbox[1]):
                table_top, table_bottom = max(table.bbox[1], top), min(table.bbox[3], page.height)
                out += text(page, top, table_top)
                for row in table.extract():
                    out.append(" | ".join(" ".join((cell or "").split()) for cell in row))
                top = max(top, table_bottom)
            out += text(page, top, page.height)
    return "\n".join(short for line in out for short in _wrap(line)) + "\n"


def fetch(doc: Doc) -> tuple[str, dict[str, str]]:
    """Return the version and the text of each file of `doc`, by name.

    The version is the commit of a repository, or the first 12 hex digits of the SHA-256 of
    each PDF.
    """
    if doc.repo:
        return tarball_files(download(TARBALL.format(repo=doc.repo, ref=doc.ref)))
    files, versions = {}, []
    for url, name in zip(doc.pdfs, doc.pdf_names(), strict=True):
        data = download(url)
        versions.append(hashlib.sha256(data).hexdigest()[:12])
        files[name] = pdf_text(data)
    return " ".join(versions), files


def build(cfg: Config) -> None:
    """Fetch each doc of the config and write the store. If a fetch fails, the old store stays."""
    path = store_path(cfg.var)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.unlink(missing_ok=True)
    try:
        with contextlib.closing(sqlite3.connect(temp)) as db, db:
            db.execute("CREATE TABLE doc (name TEXT PRIMARY KEY, version TEXT NOT NULL)")
            db.execute(
                "CREATE TABLE file (doc TEXT, name TEXT, text TEXT NOT NULL,"
                " PRIMARY KEY (doc, name))"
            )
            for doc in cfg.docs:
                version, files = fetch(doc)
                db.execute("INSERT INTO doc VALUES (?, ?)", (doc.name, version))
                # One line break, `\n`, so that `grep` and `read_doc` count the same lines.
                rows = ((doc.name, n, "\n".join(t.splitlines())) for n, t in files.items())
                db.executemany("INSERT INTO file VALUES (?, ?, ?)", rows)
                print(f"{doc.name}: {version}, {len(files)} files")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def connect(path: Path) -> sqlite3.Connection | None:
    """Open the store to read, or return None if there is none."""
    if not path.is_file():
        return None
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, check_same_thread=False)


def versions(db: sqlite3.Connection | None) -> dict[str, str]:
    """Return the version of each doc of the store, by name."""
    return dict(db.execute("SELECT name, version FROM doc ORDER BY name")) if db else {}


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
