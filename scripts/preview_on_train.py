"""Plausibility check: does the plate read as steam leaving THIS funnel?

Composites a rendered plume plate onto the approved train asset, with the
plume's throat placed on the funnel tip, at the same plume-to-train scale as
the reference painting. Judging the plate on its own is misleading - what
matters is whether it looks attached to a chimney.
"""
import json, sys
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
FRAME = json.loads((ROOT / "data" / "plume-frame-v1.json").read_text())
OUT = ROOT / "references" / "on-train-v1"
OUT.mkdir(exist_ok=True)

from render_puff_plume import MARGIN

FUNNEL = (2035, 281)          # tip of the funnel in train-complete-v1.png
TRAIN_AT = (120, 430)
CANVAS = (2500, 1230)
PLUME_TO_TRAIN = 0.62         # plume width / train width, measured off the reference


def composite(plate_path, label):
    bx0, by0, bx1, by1 = FRAME["bbox"]
    ox, oy = bx0 - MARGIN, by0 - MARGIN
    chim = (FRAME["chimney"][0] - ox, FRAME["chimney"][1] - oy)

    bg = Image.open(ROOT / "assets" / "background-distant-loop-v5.png").convert("RGBA")
    train = Image.open(ROOT / "assets" / "train-complete-v1.png").convert("RGBA")
    plate = Image.open(plate_path).convert("RGBA")

    canvas = Image.new("RGBA", CANVAS, (238, 230, 214, 255))
    k = max(CANVAS[0] / bg.width, CANVAS[1] / bg.height)
    bgs = bg.resize((int(bg.width * k), int(bg.height * k)), Image.LANCZOS)
    canvas.alpha_composite(bgs, (0, 0))

    scale = (train.width * PLUME_TO_TRAIN) / plate.width
    ps = plate.resize((int(plate.width * scale), int(plate.height * scale)),
                      Image.LANCZOS)
    fx, fy = TRAIN_AT[0] + FUNNEL[0], TRAIN_AT[1] + FUNNEL[1]
    canvas.alpha_composite(ps, (int(fx - chim[0] * scale), int(fy - chim[1] * scale)))
    canvas.alpha_composite(train, TRAIN_AT)

    d = ImageDraw.Draw(canvas)
    d.text((24, 20), label, fill=(40, 40, 46, 255))
    return canvas.convert("RGB")


def main():
    keys = sys.argv[1:] or ["2026-03", "2026-04"]
    # the built colour plates, not the old monochrome studies
    src = ROOT / "assets" / "smoke-plates-v1"
    outs = []
    for k in keys:
        p = src / f"smoke-{k}.png"
        im = composite(p, f"{k}  steam on the approved train")
        im.save(OUT / f"on-train-{k}.png")
        outs.append((k, im))
        print("wrote", (OUT / f"on-train-{k}.png").relative_to(ROOT))
    sc = 0.42
    ims = [(t, i.resize((int(i.width*sc), int(i.height*sc)), Image.LANCZOS)) for t, i in outs]
    w = 24 + max(i.width for _, i in ims)
    h = 24 + sum(i.height + 12 for _, i in ims)
    sh = Image.new("RGB", (w, h), (26, 26, 28)); y = 12
    for t, i in ims:
        sh.paste(i, (12, y)); y += i.height + 12
    sh.save(OUT / "on-train-compare.png")
    print("wrote", (OUT / "on-train-compare.png").relative_to(ROOT), sh.size)


if __name__ == "__main__":
    main()
