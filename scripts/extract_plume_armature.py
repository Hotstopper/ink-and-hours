"""Stage 1: extract the plume armature (centreline + width profile) from the
reference crop.

Exports GEOMETRY ONLY - a polyline and two half-width arrays. No reference
pixels reach the output. The armature defines a curvilinear (s, t) coordinate
system used by every later stage:

    s = 0.0  far upper-left tip   (early in the month)
    s = 1.0  chimney throat       (late in the month)
    t = -1   left/upper boundary ... +1 right/lower boundary
"""
import json, heapq, math
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
REF = ROOT / "references" / "smoke-shape-goal.png"
OUT_DATA = ROOT / "data" / "plume-armature-v1.json"
OUT_DIR = ROOT / "references" / "armature-v1"
OUT_DIR.mkdir(exist_ok=True)

N_SAMPLES = 240
MAX_HALFWIDTH = 170.0
GAP_TOL = 6            # px of paper we tolerate inside the plume body


def inkness(rgb):
    """Ink is blue-grey and dark; paper is warm and light."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    dark = 1.0 - luma
    cool = b - r                      # positive for the indigo ink
    v = 0.55 * dark + 1.35 * np.clip(cool, 0, None)
    return (v - v.min()) / (v.max() - v.min() + 1e-9)


def build_mask(ink, thresh):
    m = ink > thresh
    m = ndimage.binary_closing(m, np.ones((5, 5)))
    hollow = m.copy()
    m = ndimage.binary_fill_holes(m)
    lab, n = ndimage.label(m)
    if n == 0:
        raise SystemExit("empty mask")
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    m = lab == (1 + int(np.argmax(sizes)))
    m = ndimage.binary_opening(m, np.ones((3, 3)))
    return m, (hollow & m)


def dijkstra(cost, start):
    """Shortest path over 8-neighbourhood; returns dist grid + parent grid."""
    h, w = cost.shape
    INF = np.inf
    dist = np.full((h, w), INF)
    par = np.full((h, w), -1, dtype=np.int64)
    sy, sx = start
    dist[sy, sx] = 0.0
    pq = [(0.0, sy * w + sx)]
    nbrs = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142)]
    while pq:
        d, idx = heapq.heappop(pq)
        y, x = divmod(idx, w)
        if d > dist[y, x]:
            continue
        cxy = cost[y, x]
        for dy, dx, step in nbrs:
            ny, nx = y + dy, x + dx
            if ny < 0 or nx < 0 or ny >= h or nx >= w:
                continue
            c = cost[ny, nx]
            if not np.isfinite(c):
                continue
            nd = d + step * 0.5 * (cxy + c)
            if nd < dist[ny, nx]:
                dist[ny, nx] = nd
                par[ny, nx] = idx
                heapq.heappush(pq, (nd, ny * w + nx))
    return dist, par


def backtrack(par, end, w):
    pts, idx = [], end[0] * w + end[1]
    while idx != -1:
        y, x = divmod(idx, w)
        pts.append((x, y))
        idx = par[y, x]
    return pts[::-1]


def resample(pts, n):
    p = np.asarray(pts, float)
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.linspace(0, cum[-1], n)
    return np.stack([np.interp(t, cum, p[:, 0]), np.interp(t, cum, p[:, 1])], 1)


def smooth(a, sigma, axis=0):
    return ndimage.gaussian_filter1d(a, sigma, axis=axis, mode="nearest")


def half_widths(mask, pts, normals):
    h, w = mask.shape
    out = np.zeros((len(pts), 2))
    for i, (p, nv) in enumerate(zip(pts, normals)):
        for side, sign in ((0, -1.0), (1, +1.0)):
            last, gap = 0.0, 0
            r = 0.5
            while r <= MAX_HALFWIDTH:
                x = int(round(p[0] + sign * nv[0] * r))
                y = int(round(p[1] + sign * nv[1] * r))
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


def envelope_polygon(pts, norm, hw):
    left = [(p[0] - n[0] * a, p[1] - n[1] * a) for p, n, (a, _) in zip(pts, norm, hw)]
    right = [(p[0] + n[0] * b, p[1] + n[1] * b) for p, n, (_, b) in zip(pts, norm, hw)]
    return left + right[::-1]


def draw_overlay(img, pts, norm, hw, path):
    from PIL import ImageDraw
    im = img.convert("RGB").copy()
    d = ImageDraw.Draw(im, "RGBA")
    d.polygon(envelope_polygon(pts, norm, hw), outline=(0, 170, 90, 255))
    for i in range(0, len(pts), 12):
        p, n, (a, b) = pts[i], norm[i], hw[i]
        d.line([(p[0] - n[0] * a, p[1] - n[1] * a),
                (p[0] + n[0] * b, p[1] + n[1] * b)], fill=(0, 170, 90, 130), width=1)
    d.line([tuple(p) for p in pts], fill=(220, 30, 30, 255), width=2)
    d.ellipse([pts[0][0] - 4, pts[0][1] - 4, pts[0][0] + 4, pts[0][1] + 4],
              fill=(255, 220, 0, 255))
    d.ellipse([pts[-1][0] - 4, pts[-1][1] - 4, pts[-1][0] + 4, pts[-1][1] + 4],
              fill=(0, 120, 255, 255))
    im.save(path)


def draw_silhouette(W, H, pts, norm, hw, path):
    from PIL import ImageDraw
    im = Image.new("RGB", (W, H), (238, 228, 212))
    ImageDraw.Draw(im).polygon(envelope_polygon(pts, norm, hw), fill=(58, 74, 96))
    im.save(path)


def main():
    img = Image.open(REF).convert("RGB")
    W, H = img.size
    rgb = np.asarray(img, float) / 255.0
    ink = inkness(rgb)

    thresh = float(np.quantile(ink, 0.72))
    mask, hollow = build_mask(ink, thresh)
    print(f"reference {W}x{H}  ink threshold {thresh:.3f}  "
          f"mask covers {100*mask.mean():.1f}%")

    edt = ndimage.distance_transform_edt(mask)

    # Throat seed: mask pixel nearest the bottom-right corner.
    ys, xs = np.nonzero(mask)
    score = (xs / W) + (ys / H)
    throat = (int(ys[np.argmax(score)]), int(xs[np.argmax(score)]))

    # Pass A - uniform cost measures TRUE path length, so the geodesically
    # farthest pixel is the real far end of the plume. (A ridge-hugging cost
    # here would instead find the thinnest place, not the furthest.)
    flat = np.where(mask, 1.0, np.inf)
    distA, _ = dijkstra(flat, throat)
    dA = np.where(mask & np.isfinite(distA), distA, -np.inf)
    tip = np.unravel_index(int(np.argmax(dA)), dA.shape)

    # Pass B - now walk throat -> tip along the medial ridge, staying as deep
    # inside the ink as possible.
    cost = np.where(mask, 1.0 / (edt + 0.6) ** 2.2, np.inf)
    dist, par = dijkstra(cost, throat)
    print(f"throat (x,y)=({throat[1]},{throat[0]})   tip (x,y)=({tip[1]},{tip[0]})"
          f"   geodesic extent {dA[tip]:.0f}px")

    raw = backtrack(par, tip, W)            # throat -> tip
    raw = raw[::-1]                         # tip (s=0) -> throat (s=1)
    pts = smooth(resample(raw, N_SAMPLES), 6.0)

    tang = np.gradient(pts, axis=0)
    tang /= (np.linalg.norm(tang, axis=1, keepdims=True) + 1e-9)
    norm = np.stack([-tang[:, 1], tang[:, 0]], 1)

    hw = smooth(half_widths(mask, pts, norm), 3.0)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    length = float(seg.sum())
    s = np.concatenate([[0.0], np.cumsum(seg)]) / length

    OUT_DATA.write_text(json.dumps({
        "version": "plume-armature-v1",
        "source": "traced geometry from references/smoke-shape-goal.png",
        "note": "geometry only - centreline polyline and half-width profile",
        "ref_size": [W, H],
        "arc_length_px": round(length, 2),
        "s": [round(v, 5) for v in s],
        "centreline": [[round(x, 2), round(y, 2)] for x, y in pts],
        "normal": [[round(x, 4), round(y, 4)] for x, y in norm],
        "half_width": [[round(a, 2), round(b, 2)] for a, b in hw],
    }, indent=1), encoding="utf-8")

    print(f"arc length {length:.0f}px   half-width min {hw.min():.1f} "
          f"max {hw.max():.1f} mean {hw.mean():.1f}")
    print(f"wrote {OUT_DATA.relative_to(ROOT)}")

    Image.fromarray((mask * 255).astype(np.uint8)).save(OUT_DIR / "01-mask.png")
    np.save(OUT_DIR / "mask.npy", mask)
    np.save(OUT_DIR / "hollow.npy", hollow)
    draw_overlay(img, pts, norm, hw, OUT_DIR / "02-armature-overlay.png")
    draw_silhouette(W, H, pts, norm, hw, OUT_DIR / "03-silhouette.png")


if __name__ == "__main__":
    main()
