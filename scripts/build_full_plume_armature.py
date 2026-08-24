"""Stage 1 (final): armature for the FULL plume, traced from the whole painting.

Geometry only - a centreline polyline plus asymmetric half-widths. Defines the
curvilinear (s, t) space every later stage draws into:

    s = 0.0  far-left dissolve into cloud   (early in the month)
    s = 1.0  chimney throat                 (late in the month)
    t = -1   upper boundary ... +1 lower boundary
"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from extract_plume_armature import dijkstra, backtrack, resample, smooth

SRC = ROOT / "ink-train-data-smoke-reference-v1.png"
MASK = ROOT / "references" / "plume-full-v1" / "plume-q885.npy"
OUT_DATA = ROOT / "data" / "plume-armature-full-v1.json"
OUT = ROOT / "references" / "plume-full-v1"

CHIMNEY = (1090, 512)      # a point safely INSIDE the smoke, used to seed the trace
# The real funnel tip, read off references/on-train-v1/ref-funnel-zoom.png.
# The traced mask stops short of it, so the armature is extended down to meet
# it - otherwise s=1 sits in mid-air above the chimney and the plume reads as
# a detached cloud rather than as steam leaving the funnel.
FUNNEL = (1102, 570)
# Run the column a little INTO the stack. Steam emerges from inside the
# chimney, and the locomotive is drawn over the plume, so the overshoot is
# hidden while guaranteeing the smoke is planted on the funnel rather than
# fading out just above it.
FUNNEL_OVERSHOOT = 11.0
FUNNEL_MIN_HW = 10.0
X_MIN = 300              # trim where the plume dissolves into the mountains
N = 320
MAX_HW = 190.0
GAP_TOL = 22
CORRIDOR = 230.0      # px around the spine that the soft billow may occupy
SOFT_Q = 0.74         # looser threshold that includes the porous outer body


def half_widths(mask, pts, normals):
    h, w = mask.shape
    out = np.zeros((len(pts), 2))
    for i, (p, nv) in enumerate(zip(pts, normals)):
        for side, sign in ((0, -1.0), (1, +1.0)):
            last, gap, r = 0.0, 0, 0.5
            while r <= MAX_HW:
                x, y = int(round(p[0] + sign*nv[0]*r)), int(round(p[1] + sign*nv[1]*r))
                if x < 0 or y < 0 or x >= w or y >= h:
                    break
                if mask[y, x]:
                    last, gap = r, 0
                else:
                    gap += 1
                    if gap > GAP_TOL:
                        break
                r += 0.5
            out[i, side] = last
    return out


def main():
    img = Image.open(SRC).convert("RGB")
    W, H = img.size
    m = np.load(MASK)
    m[:, :X_MIN] = False
    lab, n = ndimage.label(m)
    sizes = ndimage.sum(m, lab, range(1, n+1))
    m = lab == (1 + int(np.argmax(sizes)))
    m = ndimage.binary_closing(m, np.ones((7, 7)))
    env = ndimage.binary_fill_holes(m)

    edt = ndimage.distance_transform_edt(env)
    ys, xs = np.nonzero(env)
    k = np.argmin((xs-CHIMNEY[0])**2 + (ys-CHIMNEY[1])**2)
    throat = (int(ys[k]), int(xs[k]))

    flat = np.where(env, 1.0, np.inf)
    dA, _ = dijkstra(flat, throat)
    d = np.where(env & np.isfinite(dA), dA, -np.inf)
    tip = np.unravel_index(int(np.argmax(d)), d.shape)

    cost = np.where(env, 1.0/(edt + 0.6)**2.0, np.inf)
    _, par = dijkstra(cost, throat)
    raw = backtrack(par, tip, W)[::-1]          # tip (s=0) -> throat (s=1)

    # Extend the last stretch down to the funnel tip so the plume is attached.
    tail = np.array(raw[-1], float)
    end = np.array([FUNNEL[0], FUNNEL[1] + FUNNEL_OVERSHOOT], float)
    steps = max(2, int(np.hypot(*(end - tail)) / 2.0))
    raw = raw + [tuple(tail + (end - tail) * (i / steps))
                 for i in range(1, steps + 1)]

    pts = smooth(resample(raw, N), 5.0)
    tang = np.gradient(pts, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True) + 1e-9
    norm = np.stack([-tang[:, 1], tang[:, 0]], 1)
    # The tight mask found the dense ridge; the plume's soft billow needs a
    # looser threshold. Confine it to a corridor around the spine so it cannot
    # leak into the surrounding cloud bank.
    spine = np.zeros((H, W), bool)
    for x, y in pts:
        spine[int(round(y)), int(round(x))] = True
    corridor = ndimage.distance_transform_edt(~spine) < CORRIDOR

    rgb = np.asarray(img, float) / 255.0
    r_, g_, b_ = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    lum = .299*r_ + .587*g_ + .114*b_
    v = .55*(1 - lum) + 1.35*np.clip(b_ - r_, 0, None)
    ink = (v - v.min()) / (v.max() - v.min() + 1e-9)
    roi = np.zeros((H, W), bool); roi[40:560, X_MIN:1448] = True

    soft = (ink > float(np.quantile(ink[corridor & roi], SOFT_Q))) & corridor & roi
    soft = ndimage.binary_closing(soft, np.ones((9, 9)))
    soft |= env
    lab2, n2 = ndimage.label(soft)
    sid = lab2[throat[0], throat[1]]
    soft = (lab2 == sid) if sid else soft
    soft = ndimage.binary_fill_holes(soft)
    print(f"soft body {soft.sum()} px vs dense ridge {env.sum()} px")

    hw = smooth(half_widths(soft, pts, norm), 7.0)

    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    length = float(seg.sum())
    s = np.concatenate([[0.0], np.cumsum(seg)]) / length
    bx0, bx1, by0, by1 = xs.min(), xs.max(), ys.min(), ys.max()

    OUT_DATA.write_text(json.dumps({
        "version": "plume-armature-full-v1",
        "source": "traced geometry from ink-train-data-smoke-reference-v1.png",
        "note": "geometry only - centreline + asymmetric half-widths, no pixels",
        "image_size": [W, H], "chimney": list(FUNNEL),
        "bbox": [int(bx0), int(by0), int(bx1), int(by1)],
        "arc_length_px": round(length, 2),
        "s": [round(v, 5) for v in s],
        "centreline": [[round(x, 2), round(y, 2)] for x, y in pts],
        "tangent": [[round(x, 4), round(y, 4)] for x, y in tang],
        "normal": [[round(x, 4), round(y, 4)] for x, y in norm],
        "half_width": [[round(a, 2), round(b, 2)] for a, b in hw],
    }, indent=1), encoding="utf-8")

    print(f"throat={throat[::-1]} tip={tip[::-1]} arc={length:.0f}px "
          f"bbox=({bx0},{by0})-({bx1},{by1}) {bx1-bx0}x{by1-by0} "
          f"aspect={(bx1-bx0)/(by1-by0):.2f}")
    print(f"half-width upper {hw[:,0].min():.0f}-{hw[:,0].max():.0f}  "
          f"lower {hw[:,1].min():.0f}-{hw[:,1].max():.0f}")

    ov = img.copy(); dd = ImageDraw.Draw(ov, "RGBA")
    up = [(p[0]-nv[0]*a, p[1]-nv[1]*a) for p, nv, (a, _) in zip(pts, norm, hw)]
    lo = [(p[0]+nv[0]*b, p[1]+nv[1]*b) for p, nv, (_, b) in zip(pts, norm, hw)]
    dd.polygon(up + lo[::-1], outline=(0, 220, 120, 220))
    for i in range(0, N, 8):
        dd.line([up[i], lo[i]], fill=(0, 220, 120, 90), width=1)
    dd.line([tuple(p) for p in pts], fill=(230, 30, 30, 255), width=3)
    for i in range(0, N, 32):
        dd.text((pts[i][0]+4, pts[i][1]-8), f"{s[i]:.2f}", fill=(255, 235, 0, 255))
    ov.crop((bx0-40, by0-40, bx1+40, by1+40)).save(OUT / "10-armature-overlay.png")

    sil = Image.new("RGB", (W, H), (238, 228, 212))
    ImageDraw.Draw(sil).polygon(up + lo[::-1], fill=(58, 74, 96))
    sil.crop((bx0-40, by0-40, bx1+40, by1+40)).save(OUT / "11-silhouette.png")
    Image.fromarray((soft*255).astype(np.uint8)).crop(
        (bx0-40, by0-40, bx1+40, by1+40)).save(OUT / "13-soft-mask.png")
    img.crop((bx0-40, by0-40, bx1+40, by1+40)).save(OUT / "12-goal-fullplume.png")
    print("wrote", OUT_DATA.relative_to(ROOT))


if __name__ == "__main__":
    main()
