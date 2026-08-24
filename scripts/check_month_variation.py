"""Does the plume actually change shape from month to month?

Two panels that separate the two possible sources of difference:

  A  every month rendered with the SAME seed  -> all difference is DATA
  B  one month rendered with DIFFERENT seeds  -> all difference is NOISE

If B looks as different as A, then the month-to-month variation a viewer sees
is mostly random, not a reading of the data.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import render_puff_plume as R

OUT = ROOT / "references" / "month-variation-v2"
OUT.mkdir(exist_ok=True)
SEED = 41


def sheet(panels, path, cols, scale, title):
    ims = [(t, im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS))
           for t, im in panels]
    cw, ch = ims[0][1].size
    rows = (len(ims) + cols - 1) // cols
    w = 24 + cols * cw + 14 * (cols - 1)
    h = 46 + rows * (ch + 24)
    sh = Image.new("RGB", (w, h), (26, 26, 28))
    d = ImageDraw.Draw(sh)
    d.text((14, 14), title, fill=(240, 240, 240))
    for i, (t, im) in enumerate(ims):
        cx = 12 + (i % cols) * (cw + 14)
        cy = 46 + (i // cols) * (ch + 24)
        sh.paste(im, (cx, cy + 16))
        d.text((cx, cy), t, fill=(226, 226, 226))
    sh.save(path)
    print("wrote", path.relative_to(ROOT), sh.size)


def ink_mask(im):
    a = np.asarray(im.convert("L"), float) / 255.0
    return a < 0.86


def main():
    months = {m["month"]: m for m in R.DATA["months"]}
    keys = sorted(months)

    # A - same seed for every month: any difference is the data talking
    a_panels, masks = [], {}
    for k in keys:
        im = R.render(months[k], True, SEED, filaments=True, hl="base")
        im.save(OUT / f"month-{k}.png")
        a_panels.append((f"{k}  {months[k]['descriptions']} descs", im))
        masks[k] = ink_mask(im)
    sheet(a_panels, OUT / "A-all-months-same-seed.png", 4, 0.40,
          "A - every month, SAME seed, per-month frame noise ON.")

    # B - one month, different seeds: any difference is noise
    b_panels, nmasks = [], []
    for i, sd in enumerate((41, 77, 113, 205)):
        im = R.render(months["2026-03"], True, sd, filaments=True, hl="base")
        b_panels.append((f"2026-03  seed {sd}", im))
        nmasks.append(ink_mask(im))
    sheet(b_panels, OUT / "B-one-month-different-seeds.png", 4, 0.40,
          "B - March only, DIFFERENT seeds. All difference here is noise.")

    def iou(p, q):
        return (p & q).sum() / max((p | q).sum(), 1)

    ks = list(masks)
    data_pairs = [iou(masks[a], masks[b])
                  for i, a in enumerate(ks) for b in ks[i+1:]]
    noise_pairs = [iou(nmasks[i], nmasks[j])
                   for i in range(len(nmasks)) for j in range(i+1, len(nmasks))]
    print(f"\nsilhouette overlap (IoU, 1.0 = identical shape)")
    print(f"  between MONTHS (same seed): {np.mean(data_pairs):.3f} "
          f"[{min(data_pairs):.3f}-{max(data_pairs):.3f}]")
    print(f"  between SEEDS (same month): {np.mean(noise_pairs):.3f} "
          f"[{min(noise_pairs):.3f}-{max(noise_pairs):.3f}]")
    print(f"\ncoverage by month (same seed):")
    for k in ks:
        print(f"  {k}  {100*masks[k].mean():5.2f}%   "
              f"{months[k]['descriptions']:2d} descriptions, "
              f"routine {months[k]['routine_share']*100:.1f}%")


if __name__ == "__main__":
    main()
