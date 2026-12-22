"""The conversion of a PDF to text."""

import io
from collections import defaultdict

# A gap of this part of the font size is a space. LaTeX puts narrow spaces in the PDFs of Khronos.
PDF_SPACE = 0.15
# The text of glyphs that a font of TeX gives no text, by the start of the font name and the glyph.
GLYPHS = {("wasy", "(cid:8)"): "yes", ("CMSY", "(cid:48)"): "′"}
GLYPHS |= {("CMSY", "(cid:98)"): "⌊", ("CMSY", "(cid:99)"): "⌋"}
GLYPHS |= {("CMSY", "(cid:100)"): "⌈", ("CMSY", "(cid:101)"): "⌉"}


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


def text(data: bytes) -> str:
    """Return the text of a PDF, with a line `[page N]` before each page.

    Each row of a table is one line, with ` | ` between its cells.
    """
    import pdfplumber

    def region_text(page, top: float, bottom: float) -> list[str]:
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
                out += region_text(page, top, table_top)
                for row in table.extract(x_tolerance_ratio=PDF_SPACE):
                    out.append(" | ".join(" ".join((cell or "").split()) for cell in row))
                top = max(top, table_bottom)
            out += region_text(page, top, page.height)
            # Without this, pdfplumber keeps the objects of each page: 2.7 GB for the GL spec.
            original.close()
    return "\n".join(out) + "\n"
