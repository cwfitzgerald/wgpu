"""The conversion of HTML, Markdown and Vulkan's valid usage rules to plain Markdown text.

It keeps the headings, the lists, the tables and the code, and drops what only a browser needs:
styles, link targets and metadata.
"""

import html
import json
import re
from html.parser import HTMLParser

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
# `\|` stays, because it is inside a table row, and `\#`, which would become a heading.
ESCAPE = re.compile(r"\\([!\"$%&'()*+,\-./:;<=>?@\[\\\]^_`{}~])")
# The start of a line that comes from a heading tag, until `from_html` returns.
HEAD = "\0"
ITEM = "- "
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


def _plain(text: str) -> str:
    text = INLINE.sub(lambda m: m[0].translate(HIDE), text)
    text = re.sub(r"<sup\b[^>]*>(.*?)</sup>", r"^(\1)", text, flags=re.I)
    text = ROW.sub(lambda m: _row(CELL.split(m[1])[1:]), text)
    text = re.sub(r"<br\s*/?>", " ", text, flags=re.I)
    text = re.sub(r"<li\b[^>]*>\s*", " - ", text, flags=re.I)
    text = html.unescape(ESCAPE.sub(r"\1", TAG.sub("", LINK.sub(r"\1", text))))
    return re.sub(r"\n{3,}", "\n\n", text.replace("\xa0", " ")).translate(SHOW)


def _row(cells: list[str]) -> str:
    """A table row on one line, with ` | ` between its cells."""
    return " | ".join(" ".join(TAG.sub(" ", cell).split()) for cell in cells)


class _Text(HTMLParser):
    def __init__(self):
        super().__init__()
        self.out, self.cells = [], None
        self.pre = self.skip = self.lists = 0

    def _line(self):
        """End the line, if it has text. The text of a list item can be in a block of its own."""
        if self.out and not self.out[-1].endswith("\n") and self.out[-1].lstrip() != ITEM:
            self.out.append("\n")

    def _end_row(self):
        """End the table row, if one is open. A page can leave out `</tr>`."""
        if self.cells:
            self.out.append(" | ".join(" ".join(c.split()) for c in self.cells) + "\n")
        self.cells = None

    def handle_starttag(self, tag, attrs):
        if tag in ("tr", "table", "hr") or re.fullmatch("h[1-6]", tag):
            self._end_row()
        if tag in ("style", "script"):
            self.skip += 1
        elif tag == "sup":
            self.handle_data("^(")
        elif tag == "tr":
            self._line()
            self.cells = []
        elif tag in ("td", "th") and self.cells is not None:
            self.cells.append("")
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
        if tag in ("style", "script"):
            self.skip = max(0, self.skip - 1)
        elif tag == "sup":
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
    return "\n".join(out) + "\n"


def from_valid_usage(text: bytes) -> str:
    """Return the rules of Vulkan's `validusage.json`: a heading for each command, struct or SPIR-V
    environment, and below it a line `VUID: text` for each rule."""
    out = []
    for name, groups in json.loads(text)["validation"].items():
        out.append(f"\n# {name}\n")
        for rule in (r for rules in groups.values() for r in rules):
            out.append(f"{rule['vuid']}: {' '.join(from_html(rule['text']).split())}")
    return "\n".join(out).lstrip() + "\n"
