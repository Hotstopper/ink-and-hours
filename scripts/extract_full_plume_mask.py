"""Isolate the train's smoke plume in the FULL reference painting.

The sky also contains clouds and distant mountains in the same blue-grey ink,
so a global threshold is not enough. We threshold, then keep only what is
connected to a seed placed at the chimney, inside a sky ROI.
"""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "ink-train-data-smoke-reference-v1.png"
OUT = ROOT / "references" / "plume-full-v1"
OUT.mkdir(exist_ok=True)

CHIMNEY = (1090, 512)          # (x, y) top of the funnel, full-res px
ROI = dict(x0=180, x1=1448, y0=40, y1=560)   # sky band above the train


def inkness(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    luma = 0.299*r + 0.587*g + 0.114*b
    v = 0.55*(1.0 - luma) + 1.35*np.clip(b - r, 0, None)
    return (v - v.min()) / (v.max() - v.min() + 1e-9)


def main():
    img = Image.open(SRC).convert("RGB")
    W, H = img.size
    ink = inkness(np.asarray(img, float) / 255.0)

    roi = np.zeros((H, W), bool)
    roi[ROI["y0"]:ROI["y1"], ROI["x0"]:ROI["x1"]] = True

    rows = []
    for q in (0.86, 0.90, 0.93, 0.95):
        th = float(np.quantile(ink[roi], q))
        m = (ink > th) & roi
        m = ndimage.binary_closing(m, np.ones((3, 3)))
        lab, n = ndimage.label(m)
        sid = lab[CHIMNEY[1], CHIMNEY[0]]
        if sid == 0:                      # seed landed on paper; take nearest blob
            ys, xs = np.nonzero(m)
            k = np.argmin((xs-CHIMNEY[0])**2 + (ys-CHIMNEY[1])**2)
            sid = lab[ys[k], xs[k]]
        plume = lab == sid
        ys, xs = np.nonzero(plume)
        rows.append((q, th, plume, plume.sum(), xs.min(), xs.max(), ys.min(), ys.max()))
        print(f"q={q}  thresh={th:.3f}  seeded area={plume.sum():7d}  "
              f"x[{xs.min()}-{xs.max()}] y[{ys.min()}-{ys.max()}]  "
              f"({100*plume.sum()/roi.sum():.1f}% of ROI)")

    for q, th, plume, *_ in rows:
        vis = img.copy()
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        px = np.zeros((H, W, 4), np.uint8)
        px[plume] = (255, 40, 40, 110)
        ov = Image.fromarray(px)
        vis = Image.alpha_composite(vis.convert("RGBA"), ov).convert("RGB")
        d = ImageDraw.Draw(vis)
        d.ellipse([CHIMNEY[0]-7, CHIMNEY[1]-7, CHIMNEY[0]+7, CHIMNEY[1]+7],
                  outline=(0, 255, 0), width=3)
        d.rectangle([ROI["x0"], ROI["y0"], ROI["x1"]-1, ROI["y1"]],
                    outline=(0, 200, 255), width=2)
        vis.resize((W//2, H//2), Image.LANCZOS).save(OUT / f"seed-q{int(q*100)}.png")
        np.save(OUT / f"plume-q{int(q*100)}.npy", plume)


if __name__ == "__main__":
    main()
