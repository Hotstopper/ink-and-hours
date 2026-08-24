"""Render the pigment palette as a swatch sheet.

Everything colour lives in scripts/palette.py. This draws what those numbers
actually look like - muted family colour, the bright highlight derived from it,
and the bright colour after the lift that the chosen highlight mode applies -
so the palette can be judged by eye rather than by hex code.

    python scripts/show_palette.py            # default 'loud' lift
    python scripts/show_palette.py --lift 0
"""
import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import palette
import render_puff_plume as R

OUT = ROOT / "references" / "palette-v1.png"

PAPER = (238, 228, 212)
ROW_H = 62
SW_W = 150
PAD = 26
LABEL_W = 190


def swatch(d, x, y, colour, caption, sub):
    d.rectangle([x, y, x + SW_W - 10, y + ROW_H - 14], fill=colour)
    d.text((x + 6, y + ROW_H - 12), caption, fill=(70, 70, 74))
    d.text((x + 6, y + 4), sub, fill=(255, 255, 255) if sum(colour) < 380
           else (40, 40, 44))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lift", type=float, default=None,
                    help="highlight lift; defaults to the 'loud' mode value")
    a = ap.parse_args()
    lift = R.HIGHLIGHT_MODES["loud"]["lift"] if a.lift is None else a.lift

    families = sorted(palette.MUTED)
    rows = len(families) + 2
    W = PAD * 2 + LABEL_W + SW_W * 3
    H = PAD * 2 + 54 + rows * ROW_H
    im = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(im)

    d.text((PAD, PAD), "PIGMENT PALETTE   scripts/palette.py", fill=(40, 48, 52))
    d.text((PAD, PAD + 16),
           f"highlight lift = {lift:g}  (HIGHLIGHT_MODES in render_puff_plume.py)",
           fill=(110, 112, 116))
    y = PAD + 54
    for i, head in enumerate(["muted (family)", "bright (highlight)", "bright + lift"]):
        d.text((PAD + LABEL_W + i * SW_W + 6, y - 16), head, fill=(90, 92, 96))

    # background family first - it is most of the plume
    d.text((PAD, y + 18), "BACKGROUND", fill=(40, 48, 52))
    d.text((PAD, y + 32), "Sleeping/Transport/", fill=(120, 122, 126))
    d.text((PAD, y + 44), "Eating/Personal Hygiene", fill=(120, 122, 126))
    bg = palette.rgb(palette.BACKGROUND_INK)
    swatch(d, PAD + LABEL_W, y, bg, palette.BACKGROUND_INK, "body")
    for j, name in enumerate(["Sleeping", "Eating"]):
        c = palette.background(name)
        swatch(d, PAD + LABEL_W + SW_W * (j + 1), y, c,
               "#%02x%02x%02x" % c, f"{name} variation")
    y += ROW_H + 10

    for fam in families:
        d.text((PAD, y + 20), fam, fill=(40, 48, 52))
        m = palette.muted(fam)
        b = palette.bright(fam)
        l = palette.bright(fam, lift)
        swatch(d, PAD + LABEL_W, y, m, "#%02x%02x%02x" % m, "")
        swatch(d, PAD + LABEL_W + SW_W, y, b, "#%02x%02x%02x" % b, "")
        swatch(d, PAD + LABEL_W + SW_W * 2, y, l, "#%02x%02x%02x" % l, "")
        y += ROW_H

    im.save(OUT)
    print(f"wrote {OUT.relative_to(ROOT)}  ({im.width}x{im.height})")
    print("\nedit colours in scripts/palette.py:")
    print("  MUTED[...]        one colour per project family")
    print("  BRIGHT[...]       highlight colour, derived per family")
    print("  BACKGROUND_INK    the blue-grey body")
    print("then: python scripts/build_month_plates.py --highlight loud")


if __name__ == "__main__":
    main()
