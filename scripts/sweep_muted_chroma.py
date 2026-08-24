"""Render one month at several muted-chroma levels, composited on the train.

The muted families carry everything that is not a highlight, so their chroma
decides how much of the month is legible at all. Too low and only the two
highlights say anything; too high and blue-grey stops being dominant.

Highlight chroma is held fixed so the gap between "a family" and "a highlight"
can be judged at the same time.
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import palette
import propose_palette as P
import render_puff_plume as R
import preview_on_train as T

OUT = ROOT / "references" / "muted-chroma-sweep"
OUT.mkdir(exist_ok=True)

MUTED_L = 49.0
LEVELS = [11, 16, 21, 26]        # C*; 11 is the current value
MONTH = sys.argv[1] if len(sys.argv) > 1 else "2026-03"


def muted_at(chroma):
    out = {}
    for fams in P.BANDS.values():
        for fam, hue, dl in fams:
            out[fam] = P.hexa_lch(MUTED_L + dl * 22, chroma, hue)
    return out


def main():
    months = {m["month"]: m for m in R.DATA["months"]}
    mo = months[MONTH]
    panels = []
    for c in LEVELS:
        palette.MUTED.update(muted_at(c))
        im = R.render(mo, False, 41, hl="loud")
        path = OUT / f"plate-C{c}.png"
        im.plate.save(path)
        label = f"muted C*={c}" + ("   (current)" if c == LEVELS[0] else "")
        panels.append((label, T.composite(path, label).crop((1250, 120, 2500, 1010))))
        print(f"  C*={c}: {muted_at(c)['Entertainment']} Entertainment, "
              f"{muted_at(c)['Studying']} Studying")

    sc = 0.46
    ims = [(t, i.resize((int(i.width * sc), int(i.height * sc)), Image.LANCZOS))
           for t, i in panels]
    cw, ch = ims[0][1].size
    sh = Image.new("RGB", (24 + 2 * cw + 12, 46 + 2 * (ch + 24)), (26, 26, 28))
    d = ImageDraw.Draw(sh)
    d.text((14, 14), f"{MONTH}  muted chroma sweep   (highlights fixed at C*=30)",
           fill=(240, 240, 240))
    for i, (t, im) in enumerate(ims):
        cx = 12 + (i % 2) * (cw + 12)
        cy = 46 + (i // 2) * (ch + 24)
        sh.paste(im, (cx, cy + 16))
        d.text((cx, cy), t, fill=(226, 226, 226))
    sh.save(OUT / f"sweep-{MONTH}.png")
    print("wrote", (OUT / f"sweep-{MONTH}.png").relative_to(ROOT), sh.size)


if __name__ == "__main__":
    main()
