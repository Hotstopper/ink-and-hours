"""Side-by-side: the original hand-tuned palette against the current one.

Only the palette differs. Geometry, seed, proportional ink, haze, emphasis and
highlight mode are all held constant, so any difference in these images is
colour and nothing else.
"""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import palette
import render_puff_plume as R
import preview_on_train as T

OUT = ROOT / "references" / "scheme-compare"
OUT.mkdir(exist_ok=True)
CROP = (1150, 100, 2500, 900)
SC = 0.34
MODE = "pastel"          # lift off for both, so the raw palettes are compared


def use(scheme):
    palette.MUTED = dict(palette._MUTED[scheme])
    palette.BRIGHT = dict(palette._BRIGHT[scheme])
    palette.BACKGROUND_INK = palette._BACKGROUND[scheme]


def render_all(scheme, tag):
    use(scheme)
    months = {m["month"]: m for m in R.DATA["months"]}
    out = {}
    for key in sorted(months):
        im = R.render(months[key], False, 41, hl=MODE)
        p = OUT / f"{tag}-{key}.png"
        im.plate.save(p)
        out[key] = p
    return out


def main():
    man = json.loads((ROOT / "data" / "smoke-plates-v1.json").read_text())
    labels = {e["month"]: e for e in man["months"]}

    cols = [("ORIGINAL hand-tuned", render_all("handtuned", "handtuned")),
            ("THREE-BAND (current)", render_all("three-band", "threeband")),
            ("THREE-BAND warm-rotated", render_all("three-band-warm", "warm"))]

    keys = sorted(cols[0][1])
    scale = lambda im: im.resize((int(im.width * SC), int(im.height * SC)), Image.LANCZOS)
    cells = [(k, [scale(T.composite(c[1][k], "").crop(CROP)) for c in cols]) for k in keys]

    n = len(cols)
    cw, ch = cells[0][1][0].size
    PAD, HDR, CAP = 12, 62, 34
    sh = Image.new("RGB", (PAD * (n + 1) + cw * n, HDR + len(cells) * (ch + CAP)),
                   (24, 24, 26))
    d = ImageDraw.Draw(sh)
    d.text((PAD, 12), "identical geometry, seed and ink proportions - only the palette differs",
           fill=(140, 142, 146))
    for j, (title, _) in enumerate(cols):
        d.text((PAD * (j + 1) + cw * j, 32), title, fill=(242, 242, 242))
    for i, (k, ims) in enumerate(cells):
        y = HDR + i * (ch + CAP)
        for j, im in enumerate(ims):
            sh.paste(im, (PAD * (j + 1) + cw * j, y))
        e = labels[k]
        d.text((PAD, y + ch + 4), e["label"].upper(), fill=(236, 236, 236))
        d.text((PAD + 120, y + ch + 4),
               "  ·  ".join(f"{t['description']} {t['share']*100:.1f}%" for t in e["top2"]),
               fill=(168, 170, 174))
    sh.save(OUT / "three-way.png")
    print("wrote", (OUT / "three-way.png").relative_to(ROOT), sh.size)


if __name__ == "__main__":
    main()
