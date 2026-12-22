"""The docs that the model can read: their download, their conversion to text, and their store.

A doc is a GitHub repository, read from its tarball, a list of files, or headers of the macOS SDK of
this computer. `build` writes the text of each file of each doc to one SQLite file, the store, and
fetches only the docs that changed. The doc tools of the model read the store with
`triage_mcp.docs`. A file name is a key in the store, never a path on the disk. pdfplumber parses
each PDF in the process of the overseer, so each URL of the config must be a source that the
operator trusts.
"""

import contextlib
import hashlib
import io
import json
import logging
import os
import sqlite3
import subprocess
import tarfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path, PurePosixPath

import httpx

from triage_core.config import Config, Doc
from triage_overseer import git, markup

log = logging.getLogger(__name__)

DOWNLOAD_LIMIT = 256 * 1024 * 1024
# The text of one doc stops at this size.
DOC_LIMIT = 512 * 1024 * 1024
# A larger file of a repository is not stored.
FILE_LIMIT = 8 * 1024 * 1024
# The tools cut a line at 300 characters, so a longer line wraps at this width.
WRAP = 300
# A gap of this part of the font size is a space. LaTeX puts narrow spaces in the PDFs of Khronos.
PDF_SPACE = 0.15
# The text of glyphs that a font of TeX gives no text, by the start of the font name and the glyph.
GLYPHS = {("wasy", "(cid:8)"): "yes", ("CMSY", "(cid:48)"): "′"}
GLYPHS |= {("CMSY", "(cid:98)"): "⌊", ("CMSY", "(cid:99)"): "⌋"}
GLYPHS |= {("CMSY", "(cid:100)"): "⌈", ("CMSY", "(cid:101)"): "⌉"}
TARBALL = "https://codeload.github.com/{repo}/tar.gz/refs/heads/{ref}"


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


def tarball_files(data: bytes, paths: list[str]) -> tuple[str, dict[str, str]]:
    """Return the commit of a GitHub tarball and the text of each of its text files, by path.

    With `paths`, only the files that match one of these globs. A file with a NUL byte or of more
    than `FILE_LIMIT` bytes is not text.
    """
    files, total, unmatched = {}, 0, set(paths)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for member in tar:
            # GitHub puts each file under `<name>-<ref>/`.
            name = member.name.partition("/")[2]
            if not member.isfile() or member.size > FILE_LIMIT:
                continue
            matches = {p for p in paths if PurePosixPath(name).full_match(p)}
            if paths and not matches:
                continue
            unmatched -= matches
            total += member.size
            if total > DOC_LIMIT:
                raise ValueError(f"the tarball has more than {DOC_LIMIT} bytes of files")
            raw = tar.extractfile(member).read()
            if b"\0" not in raw:
                files[name] = markup.clean(name, raw.decode(errors="replace"))
        # GitHub puts the commit in the global header.
        commit = tar.pax_headers.get("comment", "")
    if unmatched:
        raise ValueError(f"no file matches {sorted(unmatched)}")
    return commit, files


def _xcrun(arg: str) -> str:
    run = subprocess.run(["xcrun", "--sdk", "macosx", arg], capture_output=True, text=True)
    if run.returncode:
        raise ValueError(f"xcrun {arg} failed: {run.stderr.strip()}")
    return run.stdout.strip()


def sdk_files(patterns: list[str]) -> tuple[str, dict[str, str]]:
    """Return the version of the macOS SDK and the text of the headers that match the globs
    `patterns`, by path in the frameworks directory of the SDK."""

    root = Path(_xcrun("--show-sdk-path")) / "System/Library/Frameworks"
    files = {}
    for pattern in patterns:
        found = sorted(root.glob(pattern))
        if not found:
            raise ValueError(f"no file matches {[pattern]}")
        for path in found:
            files[path.relative_to(root).as_posix()] = path.read_text(errors="replace")
    return f"macOS SDK {_xcrun('--show-sdk-version')}", files


def _wrap(line: str) -> list[str]:
    """Cut a line at spaces into lines of at most `WRAP` characters."""
    out, start = [], 0
    while len(line) - start > WRAP:
        end = line.rfind(" ", start + 1, start + WRAP + 1)
        if end < 0:
            end = start + WRAP
        out.append(line[start:end])
        start = end + (line[end] == " ")
    return [*out, line[start:]]


def _repair(page):
    """Return a page of a PDF with the text that pdfplumber does not get from the PDFs of TeX: the
    text of a sideways page, a check mark, an underscore that is a line, and a superscript, which
    becomes `^(...)`."""
    from pdfplumber.page import Page

    if sum(c["upright"] for c in page.chars) * 2 < len(page.chars):
        page.page_obj.rotate = 90
        page = Page(page.pdf, page.page_obj, page.page_number, page.initial_doctop)
    # Some PDFs print bold text twice.
    page = page.dedupe_chars()
    chars = page.chars
    for c in chars:
        font = c["fontname"].rpartition("+")[2][:4]
        c["text"] = GLYPHS.get((font, c["text"]), c["text"])
        if font == "wasy":
            # The font gives a wrong height, which puts the mark in the next row.
            c["bottom"] = page.height - c["matrix"][5]
            c["top"] = c["bottom"] - c["size"]
    _superscripts(chars)
    ends = defaultdict(list)
    for c in chars:
        ends[int(c["x1"])].append(c)
    for line in page.lines:
        if line["height"] < 0.1 and line["width"] < 6:
            x = line["x0"]
            for c in ends[int(x - 0.5)] + ends[int(x + 0.5)]:
                if abs(c["x1"] - x) < 0.5 and 0 < c["bottom"] - line["top"] < 4:
                    chars.append(c | {"text": "_", "x0": x, "x1": line["x1"]})
                    break
    return page


def _superscripts(chars: list[dict]) -> None:
    """Put `^(` and `)` around each run of small raised characters after a larger one."""
    base = last = None
    run = []
    for c in [*chars, None]:
        if c and last and -1 < c["x0"] - last["x1"] < 3 and c["size"] < 0.85 * base["size"]:
            raised = 0.25 * c["size"] < base["bottom"] - c["bottom"] < base["size"]
        else:
            raised = False
        if raised:
            run.append(c)
        else:
            if run:
                run[0]["text"] = "^(" + run[0]["text"]
                run[-1]["text"] += ")"
            base, run = c, []
        last = c


def pdf_text(data: bytes) -> str:
    """Return the text of a PDF, with a line `[page N]` before each page.

    Each row of a table is one line, with ` | ` between its cells.
    """
    import pdfplumber

    def text(page, top: float, bottom: float) -> list[str]:
        if bottom <= top:
            return []
        region = page.crop((0, top, page.width, bottom))
        return (region.extract_text(x_tolerance_ratio=PDF_SPACE) or "").splitlines()

    out = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for n, original in enumerate(pdf.pages, 1):
            page = _repair(original)
            out.append(f"[page {n}]")
            top = 0.0
            for table in sorted(page.find_tables(), key=lambda t: t.bbox[1]):
                table_top, table_bottom = max(table.bbox[1], top), min(table.bbox[3], page.height)
                out += text(page, top, table_top)
                for row in table.extract(x_tolerance_ratio=PDF_SPACE):
                    out.append(" | ".join(" ".join((cell or "").split()) for cell in row))
                top = max(top, table_bottom)
            out += text(page, top, page.height)
            # Without this, pdfplumber keeps the objects of each page: 2.7 GB for the GL spec.
            original.close()
    return "\n".join(out) + "\n"


def fetch(doc: Doc) -> tuple[str, dict[str, str]]:
    """Return the version and the text of each file of `doc`, by name.

    The version is the commit of a repository, the first 12 hex digits of the SHA-256 of each file,
    or the version of the SDK.
    """
    if doc.repo:
        return tarball_files(download(TARBALL.format(repo=doc.repo, ref=doc.ref)), doc.paths)
    if doc.sdk:
        return sdk_files(doc.sdk)
    convert = {
        ".txt": pdf_text,
        ".html": lambda data: markup.from_html(data.decode()),
        ".md": markup.from_valid_usage,
    }
    files, versions = {}, []
    for url, name in zip(doc.urls, doc.url_names(), strict=True):
        data = download(url)
        versions.append(hashlib.sha256(data).hexdigest()[:12])
        files[name] = convert[PurePosixPath(name).suffix](data)
    return " ".join(versions), files


def _state(doc: Doc) -> str:
    """Return a hash that changes with the source of `doc`, its config, or the code of the
    conversion. It reads only the headers of a URL."""
    if doc.sdk:
        marks = [_xcrun("--show-sdk-build-version")]
    else:
        marks = []
        for url in [TARBALL.format(repo=doc.repo, ref=doc.ref)] if doc.repo else doc.urls:
            headers = httpx.head(url, timeout=60, follow_redirects=True).raise_for_status().headers
            marks.append(headers.get("etag") or headers["last-modified"])
    code = [Path(file).read_text() for file in (__file__, markup.__file__)]
    source = [doc.repo, doc.ref, doc.paths, doc.sdk, doc.urls]
    return hashlib.sha256(json.dumps([marks, source, code]).encode()).hexdigest()


def _readable(path: Path) -> bool:
    """True if `path` is a store with the tables of `build`."""
    if not path.exists():
        return False
    try:
        with contextlib.closing(sqlite3.connect(path)) as db:
            db.execute("SELECT name, version, state FROM doc").fetchall()
            db.execute("SELECT doc, name, text FROM file LIMIT 1").fetchall()
    except sqlite3.DatabaseError:
        return False
    return True


def stale(cfg: Config, now: datetime) -> bool:
    """True if there is no store that can be read, or `build` wrote it `docs_hours` or more ago."""
    path = store_path(cfg.var)
    return not _readable(path) or now.timestamp() - path.stat().st_mtime >= cfg.docs_hours * 3600


def build(cfg: Config) -> list[str]:
    """Write the store, and return the names of the docs that failed.

    A doc whose `_state` did not change, or that failed, keeps its text of the old store.
    """
    path = store_path(cfg.var)
    temp = path.with_suffix(".tmp")
    failed = []
    with git.locked(path):
        temp.unlink(missing_ok=True)
        try:
            with contextlib.closing(sqlite3.connect(temp)) as db:
                # With no old store, this attaches an empty database in memory.
                db.execute("ATTACH ? AS old", (str(path) if _readable(path) else ":memory:",))
                for name in ("old", "main"):
                    db.execute(
                        f"CREATE TABLE IF NOT EXISTS {name}.doc"
                        " (name TEXT PRIMARY KEY, version TEXT NOT NULL, state TEXT NOT NULL)"
                    )
                    db.execute(
                        f"CREATE TABLE IF NOT EXISTS {name}.file (doc TEXT, name TEXT,"
                        " text TEXT NOT NULL, PRIMARY KEY (doc, name))"
                    )
                with db:
                    for doc in cfg.docs:
                        if not _store(db, doc):
                            failed.append(doc.name)
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
    return failed


def _store(db: sqlite3.Connection, doc: Doc) -> bool:
    """Write `doc` to the new store. Return False if its fetch failed."""
    old = db.execute("SELECT state FROM old.doc WHERE name = ?", (doc.name,)).fetchone()
    fetched, ok = None, True
    try:
        state = _state(doc)
        if not old or old[0] != state:
            fetched = fetch(doc)
    except Exception as error:
        log.warning("doc %s: the fetch failed: %r", doc.name, error)
        ok = False
    if fetched:
        version, files = fetched
        db.execute("INSERT INTO main.doc VALUES (?, ?, ?)", (doc.name, version, state))
        # One line break, `\n`, so that `grep` and `read_doc` count the same lines.
        rows = (
            (doc.name, n, "\n".join(s for x in t.splitlines() for s in _wrap(x)))
            for n, t in files.items()
        )
        db.executemany("INSERT INTO main.file VALUES (?, ?, ?)", rows)
        log.info("doc %s: %s, %d files", doc.name, version, len(files))
    else:
        for table, key in (("doc", "name"), ("file", "doc")):
            query = f"INSERT INTO main.{table} SELECT * FROM old.{table} WHERE {key} = ?"
            db.execute(query, (doc.name,))
    return ok


def versions(db: sqlite3.Connection | None) -> dict[str, str]:
    """Return the version of each doc of the store, by name."""
    return dict(db.execute("SELECT name, version FROM doc ORDER BY name")) if db else {}
