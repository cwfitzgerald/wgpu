# /// script
# dependencies = ["pillow"]
# ///
"""Find the dominant hue of each avatar and write reviewers.json.

The hue is the mean of the pixels in the dominant hue bin. Saturation weights the
vote, so a small bright logo wins over a large grey background.
"""
import base64
import colorsys
import io
import json
import sys
from pathlib import Path

from PIL import Image

HERE = Path(__file__).parent
BINS = 12


def avatar_hue(img):
    """Dominant hue and its saturation, or (None, 0) for a greyscale avatar."""
    px = [colorsys.rgb_to_hls(r / 255, g / 255, b / 255) for r, g, b in img.resize((32, 32)).get_flattened_data()]
    votes = [0.0] * BINS
    for h, l, s in px:
        votes[int(h * BINS) % BINS] += s * (1 - abs(2 * l - 1))
    if sum(votes) / len(px) < 0.03:
        return None, 0.0
    best = votes.index(max(votes))
    sel = [(h, s) for h, l, s in px if int(h * BINS) % BINS == best and s > 0.15]
    return sum(h for h, _ in sel) / len(sel), sum(s for _, s in sel) / len(sel)


out = {}
for line in (HERE / "collaborators.jsonl").read_text().splitlines():
    c = json.loads(line)
    if c["permission"] in ("READ", "TRIAGE"):
        continue
    img = Image.open(Path(sys.argv[1]) / f"{c['login']}.img").convert("RGB")
    buf = io.BytesIO()
    img.resize((40, 40)).save(buf, "PNG")
    hue, sat = avatar_hue(img)
    out[c["login"]] = {"hue": hue, "sat": sat, "avatar": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}
    print(c["login"], hue, sat)
(HERE / "reviewers.json").write_text(json.dumps(out))
