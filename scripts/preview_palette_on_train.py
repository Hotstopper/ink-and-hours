"""Render the current palette against an ink-calibrated one, on the train.

The chroma target is not taste - it is measured from the reference painting:

    smoke plume        C* median 3.4, p90 7.3, p99 10.4   (nearly neutral)
    train livery       C* median 21, max 24               (loudest large area)
    the red seal       C* 47                              (one tiny accent)
    plume lightness    L* 29-53, median 42                (mid-dark, not light)

So an ink-like palette lives at roughly C* 7 for family colours and C* 18 for
highlights - the livery level - with lightness in the plume's own mid-dark
band. The earlier proposal used C* 11 and 30 at L* 62, which is more saturated
than anything in the painting except the seal, and too light for ink.

Nothing is written to palette.py; the values are patched in at runtime.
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

OUT = ROOT / "references" / "palette-ink-v1"
OUT.mkdir(exist_ok=True)

# Measured from the painting; see the module docstring.
MUTED_LC = (43.0, 7.0)
BRIGHT_LC = (52.0, 18.0)
BACKGROUND_LC = (44.0, 3.5, 250)

MONTHS = ["2026-03", "2026-04"]


def ink_palette():
    muted, bright = {}, {}
    for fams in P.BANDS.values():
        for fam, hue, dl in fams:
            muted[fam] = P.hexa_lch(MUTED_LC[0] + dl * 18, MUTED_LC[1], hue)
            bright[fam] = P.hexa_lch(BRIGHT_LC[0] + dl * 22, BRIGHT_LC[1], hue)
    return muted, bright, P.hexa_lch(*BACKGROUND_LC)


def render_set(tag):
    months = {m["month"]: m for m in R.DATA["months"]}
    out = []
    for key in MONTHS:
        im = R.render(months[key], False, 41, hl="loud")
        path = OUT / f"plate-{key}-{tag}.png"
        im.plate.save(path)
        out.append((key, path))
    return out


def main():
    before = render_set("current")

    muted, bright, bg = ink_palette()
    palette.MUTED.update(muted)
    palette.BRIGHT.update(bright)
    palette.BACKGROUND_INK = bg
    print("\nink-calibrated palette:")
    for fam in sorted(muted):
        print(f"  {fam:15s} muted {muted[fam]}   bright {bright[fam]}")
    print(f"  {'BACKGROUND':15s} {bg}")

    after = render_set("ink")

    rows = []
    for (k, a), (_, b) in zip(before, after):
        for label, path in ((f"{k}  current", a), (f"{k}  ink-calibrated", b)):
            rows.append((label, T.composite(path, label).crop((1250, 120, 2500, 1010))))
    sc = 0.46
    ims = [(t, i.resize((int(i.width * sc), int(i.height * sc)), Image.LANCZOS))
           for t, i in rows]
    cw, ch = ims[0][1].size
    sh = Image.new("RGB", (24 + 2 * cw + 12, 44 + 2 * (ch + 24)), (26, 26, 28))
    d = ImageDraw.Draw(sh)
    d.text((14, 14), "current palette (left)  vs  ink-calibrated (right)", fill=(240, 240, 240))
    for i, (t, im) in enumerate(ims):
        cx = 12 + (i % 2) * (cw + 12)
        cy = 44 + (i // 2) * (ch + 24)
        sh.paste(im, (cx, cy + 16))
        d.text((cx, cy), t, fill=(226, 226, 226))
    sh.save(OUT / "compare-on-train.png")
    print("wrote", (OUT / "compare-on-train.png").relative_to(ROOT), sh.size)


if __name__ == "__main__":
    main()
