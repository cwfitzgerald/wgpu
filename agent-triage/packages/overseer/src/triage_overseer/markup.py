"""The conversion of HTML, Markdown and Vulkan's valid usage rules to plain Markdown text.

It keeps the headings, the lists, the tables and the code, and drops what only a browser needs:
styles, link targets and metadata.
"""

import html
import json
import re
from html.parser import HTMLParser
from pathlib import PurePosixPath

# The HTML tags that Markdown files use for layout. Other text in `<>`, such as `<d3d12.h>` or the
# type of a template, is content.
LAYOUT = (
    "a|b|big|blockquote|br|center|code|col|colgroup|dd|details|div|dl|dt|em|font|h[1-6]|hr|i|img"
    "|li|ol|p|pre|small|span|strong|sub|summary|sup|table|tbody|td|tfoot|th|thead|tr|u|ul"
)
TAG = re.compile(rf"</?(?:{LAYOUT})(?:\s[^<>]*)?/?>", re.I)
ROW = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.I | re.S)
CELL = re.compile(r"<t[dh]\b[^>]*>", re.I)
LINK = re.compile(
    r"!?\[((?:[^\[\]]|\[[^\[\]]*\])*)\]\((?:[^()\s]|\([^()\s]*\))*(?:\s\"[^\"]*\")?\)"
)
FRONT_MATTER = re.compile(r"\A---\n(.*?)\n---\n", re.S)
FENCE = re.compile(r"(^[ \t]*```[^`\n]*\n.*?^[ \t]*```+[ \t]*$)", re.M | re.S)
# Inline code can hold text that looks like a tag, a link or an escape, so its special characters
# are private-use characters during the conversion.
INLINE = re.compile(r"``[^\n]+?``(?!`)|`[^`\n]+`")
HIDE = {ord(c): 0xE000 + ord(c) for c in "<>[]()&\\"}
SHOW = {hidden: c for c, hidden in HIDE.items()}
# `\|` stays, because it is inside a table row, and a `\#` that would become a heading.
ESCAPE = re.compile(r"\\([!\"$%&'()*+,\-./:;<=>?@\[\\\]^_`{}~]|(?<!^\\)#)", re.M)
# The end of a block, which can have text right after it.
BLOCK_END = re.compile(r"</(?:p|dt|dd|li|div)>(?=\S)", re.I)
# The spaces and dashes that align the columns of a table.
PADDING = re.compile(r"(?<= {3}) +|(?<=-{3})-+")
# A cell with more text than this does not repeat in each column that it covers.
SPAN_CHARS = 100
# A raised number after a space is a footnote mark, not an exponent.
FOOTNOTE = re.compile(r"(?<=\s)\^\((\d+(?:, ?\d+)*)\)")
# The start of a line that comes from a heading tag, until `from_html` returns.
HEAD = "\0"
ITEM = "- "
# A link of Apple's docs to another page: `doc://com.apple.metal/documentation/Metal/MTLHeap`.
APPLE_LINK = re.compile(r"(?:``|<)doc://[^/`>]+/documentation/(?:[^/`>]+/)?([^`>]+)(?:``|>)")
# The spaces that Apple's docs put around code and links in a note.
APPLE_GAP = re.compile(r"(?<=\S) {5}(?=`|\[(?!\[))|(?<=[`)]) {5}(?=\S)")
BLOCKS = {"p", "div", "table", "ul", "ol", "dl", "dt", "dd", "hr", "pre", "blockquote", "title"}


def clean(name: str, text: str) -> str:
    """Return the text of the file `name` as plain Markdown, or unchanged if it is of no kind that
    this module converts."""
    if name.endswith((".htm", ".html")):
        return from_html(text)
    if name.endswith(".md"):
        return from_markdown(text)
    return text


def from_markdown(text: str) -> str:
    """Drop the front matter, the link targets and the layout tags. Code blocks do not change.

    The `title` of the front matter becomes the first heading if the text has none.
    """
    text = text.replace("\r\n", "\n").removeprefix("\ufeff")
    title = None
    if front := FRONT_MATTER.match(text):
        text = text[front.end() :]
        title = re.search(r"^title:[ \t]*(.+)$", front[1], re.M)
    # The odd parts are the code blocks.
    parts = FENCE.split(text)
    parts[::2] = map(_plain, parts[::2])
    text = "".join(parts)
    if title and not re.search(r"^# ", text, re.M):
        text = f"# {title[1].strip(' "\'')}\n\n{text.lstrip()}"
    return text


def from_apple(text: str) -> tuple[str, str]:
    """Return the name and the text of a Markdown page of Apple's docs. The name is its path, for
    example `Metal/MTLDevice/name.md`.

    The JSON comment at the top becomes a line with the symbol, which holds the Objective-C name,
    and a line with the OS versions.
    """
    head, _, body = text.partition("\n-->\n")
    meta = json.loads(head.removeprefix("<!--"))
    facts = []
    if symbol := meta.get("symbol", {}).get("preciseIdentifier"):
        facts.append(f"Symbol: `{symbol}`\n")
    # `macOS: 10.11.0 - 13.0.0` is deprecated in 13.0.0, and `macOS: -` gives no version.
    systems = [re.sub(r": (\S+) -", r" \1", s) for s in meta.get("availability", [])]
    systems = [re.sub(r" (\S+) (\S+)$", r" \1 (deprecated in \2)", s) for s in systems]
    if systems := [s for s in systems if not s.endswith("-")]:
        facts.append(f"Availability: {', '.join(systems)}\n")
    title, _, body = body.strip().partition("\n")
    body = body.rpartition("\n---\n\nCopyright")[0] or body
    body = APPLE_GAP.sub(" ", APPLE_LINK.sub(r"`\1`", body))
    name = meta["identifier"].removeprefix("/documentation/")
    return f"{name}.md", from_markdown("\n".join([title, "", *facts, body.strip(), ""]))


def _plain(text: str) -> str:
    text = INLINE.sub(lambda m: m[0].translate(HIDE), text)
    text = re.sub(r"<sup\b[^>]*>(.*?)</sup>", r"^(\1)", text, flags=re.I)
    text = re.sub(r"<sub\b[^>]*>(.*?)</sub>", r"_(\1)", text, flags=re.I)
    text = ROW.sub(lambda m: _row(CELL.split(m[1])[1:]), text)
    text = re.sub(r"<br\s*/?>", " ", text, flags=re.I)
    text = re.sub(r"<li\b[^>]*>\s*", " - ", text, flags=re.I)
    text = BLOCK_END.sub(" ", text)
    text = re.sub(r"^\|.*", lambda m: PADDING.sub("", m[0]), text, flags=re.M)
    text = html.unescape(ESCAPE.sub(r"\1", TAG.sub("", LINK.sub(r"\1", text))))
    text = re.sub(r"\n{3,}", "\n\n", text.replace("\xa0", " "))
    return _scripts(text).translate(SHOW)


def _scripts(text: str) -> str:
    """Write a footnote mark as `[^1]`, and a subscript of one character as `_x`."""
    return re.sub(r"_\((\w)\)", r"_\1", FOOTNOTE.sub(r"[^\1]", text))


def _row(cells: list[str]) -> str:
    """A table row on one line, with ` | ` between its cells."""
    return " | ".join(" ".join(TAG.sub(" ", cell).split()) for cell in cells)


class _Text(HTMLParser):
    def __init__(self):
        super().__init__()
        self.out, self.cells = [], None
        # The columns and rows that each cell of the row covers, and the rows left and the text of
        # each cell of a row above that covers more rows, by its column.
        self.spans, self.above = [], {}
        self.pre = self.skip = self.lists = 0
        # The depth in the `span`s of a KaTeX formula, its text, and whether it is only one line.
        self.depth, self.formula, self.flat = 0, "", True

    def _line(self):
        """End the line, if it has text. The text of a list item can be in a block of its own."""
        if self.out and not self.out[-1].endswith("\n") and self.out[-1].lstrip() != ITEM:
            self.out.append("\n")

    def _end_row(self):
        """End the table row, if one is open. A page can leave out `</tr>`."""
        if self.cells:
            self.out.append(" | ".join(self._columns()) + "\n")
        self.cells = None

    def _columns(self) -> list[str]:
        """The text of each column of the open row. A cell that covers more than one column or row
        repeats in each, so that a value stays below its header. A long text does not, and the first
        of two cells only if it is as short as the name of a color channel."""
        row = []

        def add_above():
            while self.above.get(len(row), (0, ""))[0]:
                left, text = self.above[len(row)]
                self.above[len(row)] = left - 1, text
                row.append(text)

        for n, (cell, (columns, rows)) in enumerate(zip(self.cells, self.spans, strict=True), 1):
            add_above()
            text = " ".join(cell.split())
            # A cell across the whole table is a title.
            limit = SPAN_CHARS if len(self.cells) > 2 or n == 2 else 2
            for _ in range(columns if len(text) <= limit else 1):
                self.above[len(row)] = rows - 1, text
                row.append(text)
        add_above()
        return row

    def handle_starttag(self, tag, attrs):
        if tag == "span":
            name = dict(attrs).get("class") or ""
            if self.depth or name == "katex":
                self.depth += 1
                self.flat = self.flat and "vlist" not in name
        if tag in ("tr", "table", "hr") or re.fullmatch("h[1-6]", tag):
            self._end_row()
        if tag == "table":
            self.above = {}
        if tag in ("style", "script"):
            self.skip += 1
        elif tag == "sup":
            self.handle_data("^(")
        elif tag == "sub":
            self.handle_data("_(")
        elif tag == "tr":
            self._line()
            self.cells, self.spans = [], []
        elif tag in ("td", "th") and self.cells is not None:
            self.cells.append("")
            values = [dict(attrs).get(k) or "" for k in ("colspan", "rowspan")]
            self.spans.append([min(int(v[:3]), 100) or 1 if v.isdecimal() else 1 for v in values])
        elif tag == "img":
            image = dict(attrs)
            name = image.get("alt") or PurePosixPath(image.get("src") or "").name
            self.handle_data(f"[image: {name}]")
        elif self.cells is not None:
            if self.cells and (tag in ("br", "li") or tag in BLOCKS):
                self.cells[-1] += " - " if tag == "li" else " "
        elif re.fullmatch("h[1-6]", tag):
            self._line()
            self.out.append(HEAD + "#" * int(tag[1]) + " ")
        elif tag == "li":
            self._line()
            self.out.append("  " * (self.lists - 1) + ITEM)
        elif tag == "br" or tag in BLOCKS:
            self._line()
        self.pre += tag == "pre"
        self.lists += tag in ("ul", "ol")

    def handle_endtag(self, tag):
        if tag == "span" and self.depth:
            self.depth -= 1
            if not self.depth:
                # The order of the text of a fraction or an exponent is not its order on the page.
                self.handle_data(self.formula if self.flat else "[formula]")
                self.formula, self.flat = "", True
        if tag in ("style", "script"):
            self.skip = max(0, self.skip - 1)
        elif tag in ("sup", "sub"):
            self.handle_data(")")
        elif tag in ("tr", "table"):
            self._end_row()
        elif self.cells is None and (tag in BLOCKS or re.fullmatch("h[1-6]", tag)):
            self._line()
        if tag == "pre":
            self.pre = max(0, self.pre - 1)
        elif tag in ("ul", "ol"):
            self.lists = max(0, self.lists - 1)

    def handle_data(self, data):
        if self.skip:
            return
        if self.depth:
            self.formula += data
            return
        if self.cells is not None:
            if self.cells:
                self.cells[-1] += data
        elif self.pre:
            self.out.append(data)
        else:
            text = re.sub(r"\s+", " ", data)
            if not self.out or self.out[-1].endswith("\n") or self.out[-1].lstrip() == ITEM:
                text = text.lstrip()
            if text:
                self.out.append(text)


def from_html(text: str) -> str:
    """Return the text of an HTML page, with Markdown headings and list items."""
    parser = _Text()
    parser.feed(text)
    parser.close()
    out = []
    for line in "".join(parser.out).splitlines():
        if line.startswith("#"):
            # Text, not a heading.
            line = f" {line}"
        # A heading with no text is only an anchor.
        if not re.fullmatch(rf"{HEAD}#+\s*", line):
            out.append(line.replace(HEAD, "").rstrip())
    # A raised link to a section is no exponent.
    text = re.sub(r"\^\(\((\d+(?:\.\d+)*)\)\)", r" (\1)", "\n".join(out))
    return _scripts(re.sub(r"\^\((\([^()]*\))\)", r"^\1", text)) + "\n"


def from_valid_usage(text: bytes) -> str:
    """Return the rules of Vulkan's `validusage.json`: a heading for each command, struct or SPIR-V
    environment, and below it a line `VUID: text` for each rule."""

    def one_line(text: str) -> str:
        """The lines of `text` as one, with a `;` between a list and the text after it."""
        out, in_list = "", False
        for line in from_html(text).splitlines():
            item = line.lstrip().startswith(ITEM)
            out += f"; {line}" if in_list and not item and line.strip() else f" {line}"
            in_list = item or (in_list and not line.strip())
        return " ".join(out.split())

    out = []
    for name, groups in json.loads(text)["validation"].items():
        out.append(f"\n# {name}\n")
        for rule in (r for rules in groups.values() for r in rules):
            out.append(f"{rule['vuid']}: {one_line(rule['text'])}")
    return "\n".join(out).lstrip() + "\n"
