"""Sweep pastel highlight settings - high lightness, low chroma - on the train.

Pastel is high L* and LOW C*. The 'loud' mode's lift does the opposite: it
raises lightness and saturation together (Studying went 50% -> 79% HLS
saturation), which is what made the highlights look cartoonish. This sweep
turns the lift off and generates the highlight colours directly at a pastel
target instead.

Families and background are held fixed throughout.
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

OUT = ROOT / "references" / "pastel-sweep"
OUT.mkdir(exist_ok=True)

# (L*, C*) for highlights. Current 'loud' lands near L*76 C*33 after the lift.
LEVELS = [(70, 26), (76, 20), (82, 14)]
MONTH = sys.argv[1] if len(sys.argv) > 1 else "2026-05"


def build_bright(L, C):
    out = {}
    for fams in P.BANDS.values():
        for fam, hue, dl in fams:
            out[fam] = P.hexa_lch(L + dl * 18, C, hue)
    return out


def main():
    months = {m["month"]: m for m in R.DATA["months"]}
    mo = months[MONTH]
    panels = [("current  'loud'  (L*76 C*33 after lift)",
               T.composite(ROOT / "assets" / "smoke-plates-v1" / f"smoke-{MONTH}.png",
                           "current").crop((1250, 120, 2500, 1010)))]
    for L, C in LEVELS:
        palette.BRIGHT.update(build_bright(L, C))
        im = R.render(mo, False, 41, hl="pastel")
        path = OUT / f"plate-L{L}-C{C}.png"
        im.plate.save(path)
        label = f"pastel  L*{L}  C*{C}"
        panels.append((label, T.composite(path, label).crop((1250, 120, 2500, 1010))))
        print(f"  L*{L} C*{C}: Studying {build_bright(L,C)['Studying']}, "
              f"Social {build_bright(L,C)['Social']}")

    sc = 0.46
    ims = [(t, i.resize((int(i.width * sc), int(i.height * sc)), Image.LANCZOS))
           for t, i in panels]
    cw, ch = ims[0][1].size
    sh = Image.new("RGB", (24 + 2 * cw + 12, 46 + 2 * (ch + 24)), (26, 26, 28))
    d = ImageDraw.Draw(sh)
    d.text((14, 14), f"{MONTH}  pastel highlight sweep - families held fixed",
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
