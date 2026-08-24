"""Render a month at several chroma levels, holding the background constant.

Families and highlights are raised together so the hierarchy between them is
preserved; only their absolute chroma changes.

BACKGROUND_INK is never touched. It is roughly half of every plume, so giving
it chroma would tint the whole picture and lose blue-grey dominance - the one
thing the design is supposed to protect.

    python scripts/sweep_chroma.py 2026-03

Achieved chroma is reported per level, because high targets fall outside sRGB
for some hues and get reduced to fit rather than clipped.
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

OUT = ROOT / "references" / "chroma-sweep"
OUT.mkdir(exist_ok=True)

MUTED_L, BRIGHT_L = 49.0, 62.0
# (muted C*, highlight C*) - the first is what is currently applied
LEVELS = [(21, 30), (27, 38), (33, 46), (40, 54)]
MONTH = sys.argv[1] if len(sys.argv) > 1 else "2026-03"


def lab_chroma(hexs):
    r, g, b = (v / 255 for v in palette.rgb(hexs))
    f = lambda c: c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = f(r), f(g), f(b)
    X = 0.4124 * r + 0.3576 * g + 0.1805 * b
    Y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    Z = 0.0193 * r + 0.1192 * g + 0.9505 * b
    d = 6 / 29
    q = lambda t: t ** (1 / 3) if t > d ** 3 else t / (3 * d * d) + 4 / 29
    fx, fy, fz = q(X / 0.95047), q(Y), q(Z / 1.08883)
    a, bb = 500 * (fx - fy), 200 * (fy - fz)
    return (a * a + bb * bb) ** 0.5


def build(L, C, dl_scale):
    out = {}
    for fams in P.BANDS.values():
        for fam, hue, dl in fams:
            out[fam] = P.hexa_lch(L + dl * dl_scale, C, hue)
    return out


def main():
    months = {m["month"]: m for m in R.DATA["months"]}
    mo = months[MONTH]
    keep_bg = palette.BACKGROUND_INK
    panels = []

    for mc, bc in LEVELS:
        muted, bright = build(MUTED_L, mc, 22), build(BRIGHT_L, bc, 26)
        palette.MUTED.update(muted)
        palette.BRIGHT.update(bright)
        palette.BACKGROUND_INK = keep_bg          # never raised
        got_m = sum(lab_chroma(v) for v in muted.values()) / len(muted)
        got_b = sum(lab_chroma(v) for v in bright.values()) / len(bright)
        print(f"  target {mc:2d}/{bc:2d}  ->  achieved {got_m:.1f}/{got_b:.1f}"
              f"   background {lab_chroma(keep_bg):.1f} (held)")

        im = R.render(mo, False, 41, hl="loud")
        path = OUT / f"plate-{mc}-{bc}.png"
        im.plate.save(path)
        label = f"families C*{mc}  highlights C*{bc}" + ("   (current)" if (mc, bc) == LEVELS[0] else "")
        panels.append((label, T.composite(path, label).crop((1250, 120, 2500, 1010))))

    sc = 0.46
    ims = [(t, i.resize((int(i.width * sc), int(i.height * sc)), Image.LANCZOS))
           for t, i in panels]
    cw, ch = ims[0][1].size
    sh = Image.new("RGB", (24 + 2 * cw + 12, 46 + 2 * (ch + 24)), (26, 26, 28))
    d = ImageDraw.Draw(sh)
    d.text((14, 14), f"{MONTH}  chroma sweep - background held at C*5 throughout",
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
