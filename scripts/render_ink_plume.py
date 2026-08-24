"""Stage 3: fold + dry-brush ink render.

Two things happen here, and both exist to stop the stacked lanes of Stage 2
reading as a bundle chart:

FOLD    A swirl displacement placed at eddy centres read off the reference's
        visible rolls (see references/plume-full-v1/60-grid.png). Authored
        geometry, not a noise field or a fluid solve - the centres, radii and
        senses are fixed numbers traced from the painting.

BRUSH   Lanes are never filled as bands. They are filled with many SHORT
        dry-brush marks, each a bundle of bristles with persistent gaps and a
        loaded-to-dry ink profile. Mark length is a few percent of the plume,
        so overlapping marks accumulate into a mass instead of reading as long
        parallel strokes - that is the single biggest lever against the
        spaghetti failure mode.

Tone is quantised to a handful of levels; smooth gradients read as fog.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import palette
from render_stream_partition import frame, lane_weights, order_items, HIGHLIGHT_FLOOR

FRAME = json.loads((ROOT / "data" / "plume-frame-v1.json").read_text())
DATA = json.loads((ROOT / "data" / "description-daily-2026.json").read_text())
OUT = ROOT / "references" / "ink-plume-v1"
OUT.mkdir(exist_ok=True)

PAPER = np.array([238, 228, 212], float)
INK_MONO = np.array([52, 66, 84], float)

# (x, y, radius, sense) traced from the reference's visible rolls
EDDIES = [
    (1078, 468, 72, +1.00), (1012, 404, 86, -0.85), (900, 352, 92, +0.90),
    (802, 300, 96, -0.70), (662, 330, 104, +0.85), (546, 286, 112, -0.95),
    (396, 250, 106, +0.80), (312, 332, 92, -0.60),
]
SWIRL = 0.85               # global multiplier on eddy rotation

# Smoke reads as smoke because its boundary bulges into rounded billow lobes.
# The traced envelope is smooth, which is why the plume kept reading as fabric
# however the ink was brushed. Lobes are placed at the eddy centres, so they
# sit where the reference actually rolls.
LOBE_UP = 0.96             # bulge added to the upper edge, x local half-width
LOBE_LO = 0.20             # the lower spine stays comparatively tight
LOBE_W = 0.115             # lobe half-extent along s
SUBLOBE = (0.34, 0.045)    # secondary bulges, giving a cauliflower edge

# A stacked partition tiles the cross-section with no overlap, and a smooth
# warp cannot make lanes cross - so nothing ever occludes anything and the
# plume reads as a flat sheet. Two fixes: bands are wider than their share so
# they overlap their neighbours, and each band sits at a DEPTH that scales how
# strongly the traced eddies fold it. Different depths fold differently, so
# bands genuinely cross. Share still sets ink weight, so the data is unchanged.
OVERLAP = 3.1              # band half-extent relative to the share it owns
MIN_HALF = 0.022           # smallest renderable band half-extent, in t
DEPTH_SWIRL = (0.45, 1.65)  # eddy response from the back layer to the front
DEPTH_SHIFT = 26.0         # px of parallax between back and front layers
SS = 2                     # supersample factor
MARK_LEN = (0.012, 0.045)  # mark length as a fraction of plume arc length
BRISTLES = (4, 9)
PX_PER_MARK = 46.0         # ink area each mark is expected to cover
MARK_BLUR = 1.5            # supersampled px; a stroke has WIDTH, not hairlines.
                           # Without this the bristle bundles read as wire gauze.
POINTS = 72                # samples along a mark; must be >= its pixel length
INK_GAIN = 0.62            # deposit per accumulated sample

# The reference is not uniformly inked: it has a dense spine low in the section
# and a porous, broken upper edge. Without this the plume reads as flat silk.
CORE_T = 0.30              # where the dense spine sits across the section
CORE_SIGMA = 0.70
CORE_FLOOR = 0.16          # ink still reaches the porous edges, faintly

DRIFT = 0.30               # marks wander across their lane instead of tracking it
CURVE = 0.35
DEPOSIT_RATE = 0.07        # fraction of marks that are short heavy ink blots
DEPOSIT_GAIN = 3.2

# Ink painting is wash first, brush on top. Marks alone gave a translucent
# ribbon with no body; the wash supplies the mass the strokes then sit on.
WASH_DENSITY = 1.15        # samples per supersampled pixel of lane area
WASH_GAIN = 0.62           # wash strength relative to marks
WASH_BLUR = 2.6            # supersampled px
WASH_MOTTLE = 0.45         # slow variation so the wash is not a flat fill
TAPER_S = 0.13             # the tail dissolves rather than stopping flat
LEVELS = 5                 # quantised tone steps


def swirl(x, y, mult=1.0, shift=0.0):
    for cx, cy, rad, sense in EDDIES:
        dx, dy = x - cx, y - cy
        w = np.exp(-(dx * dx + dy * dy) / (2.0 * rad * rad))
        a = sense * SWIRL * mult * w
        ca, sa = np.cos(a), np.sin(a)
        x, y = cx + dx * ca - dy * sa, cy + dx * sa + dy * ca
    return x, y + shift


def add_lobes(axis, env, s):
    """Bulge the envelope into billow lobes at the traced eddy centres."""
    env = env.copy()
    up = np.zeros_like(s)
    lo = np.zeros_like(s)
    for cx, cy, rad, sense in EDDIES:
        se = s[int(np.argmin((axis[:, 0] - cx) ** 2 + (axis[:, 1] - cy) ** 2))]
        for amp, wid, phase in ((1.0, LOBE_W, 0.0),
                                (SUBLOBE[0], SUBLOBE[1], +SUBLOBE[1] * 1.7),
                                (SUBLOBE[0], SUBLOBE[1], -SUBLOBE[1] * 1.7)):
            d = (s - (se + phase)) / wid
            # cosine, not sqrt: a sqrt bulge has vertical tangents at its
            # rim, so adjacent lobes meet in spikes and read as torn cloth
            bump = amp * 0.5 * (1.0 + np.cos(np.pi * np.clip(d, -1, 1)))
            up += bump
            lo += bump * (LOBE_LO / LOBE_UP)
    env[:, 0] = env[:, 0] * (1.0 + LOBE_UP * up)
    env[:, 1] = env[:, 1] * (1.0 + LOBE_UP * lo)
    return env


def build_lanes(month, s):
    """Cumulative lane boundaries in t, ordered lower edge -> upper edge."""
    items, top2 = month["items"], month["top2"]
    W = lane_weights(month, s)
    for n in top2:
        k = next(i for i, it in enumerate(items) if it["description"] == n)
        W[k] = np.maximum(W[k], HIGHLIGHT_FLOOR * W.sum(0))
    frac = W / np.maximum(W.sum(0), 1e-9)
    order = order_items(month)
    lanes, cum = [], np.zeros_like(s)
    n = len(order)
    for rank, k in enumerate(order):
        lo = cum.copy()
        cum = cum + frac[k]
        centre = 1.0 - (lo + cum)                       # midpoint in t
        half = np.maximum(frac[k] * OVERLAP, MIN_HALF)  # deliberately overlaps
        depth = rank / max(n - 1, 1)
        lanes.append((k, centre - half, centre + half, depth))
    return lanes, frac


def marks_for_lane(rng, s_grid, t_lo, t_hi, axis, an, env, tc, arc):
    """Sample short dry-brush marks filling one lane."""
    half = np.where(t_lo >= 0, env[:, 1], env[:, 0])
    thick_px = np.abs(t_hi - t_lo) * half
    taper = np.clip(s_grid / TAPER_S, 0, 1) ** 1.4
    tmid = 0.5 * (t_lo + t_hi)
    core = CORE_FLOOR + (1 - CORE_FLOOR) * np.exp(
        -((tmid - CORE_T) / CORE_SIGMA) ** 2)
    area = float(np.trapezoid(thick_px * taper * np.sqrt(core), s_grid) * arc)
    n = int(area / PX_PER_MARK)
    if n < 1:
        return None

    w = np.maximum(thick_px * taper, 0)
    if w.sum() <= 0:
        return None
    s0 = rng.choice(s_grid, size=n, p=w / w.sum())
    length = rng.uniform(MARK_LEN[0], MARK_LEN[1], size=n)
    rel0 = rng.uniform(0.02, 0.98, size=n)

    P = POINTS
    u = np.linspace(0, 1, P)[None, None, :]
    B = int(rng.integers(BRISTLES[0], BRISTLES[1] + 1))
    spread = rng.uniform(0.10, 0.55, size=n)[:, None, None]
    dr = (np.linspace(-0.5, 0.5, B)[None, :, None]
          + rng.normal(0, 0.045, size=(n, B, 1))) * spread

    ss = np.clip(s0[:, None, None] + u * length[:, None, None], 0, 1)
    # a mark drifts and curves across its lane rather than tracking it exactly,
    # so neighbouring marks interleave instead of combing into parallel bands
    drift = rng.normal(0, DRIFT, size=(n, 1, 1)) * u
    curve = rng.normal(0, CURVE, size=(n, 1, 1)) * (u * u - u)
    rel = np.clip(rel0[:, None, None] + dr + drift + curve, -0.15, 1.15)

    lo = np.interp(ss, s_grid, t_lo)
    hi = np.interp(ss, s_grid, t_hi)
    tt = lo + rel * (hi - lo)

    # loaded -> dry along the mark, with persistent per-bristle gaps
    load = (1.0 - u) ** rng.uniform(0.5, 1.8, size=(n, 1, 1))
    load = load * rng.uniform(0.35, 1.0, size=(n, B, 1))
    gaps = (rng.random((n, B, 1)) > 0.22).astype(float)
    dry = (rng.random((n, B, P)) > 0.12).astype(float)
    blot = np.where(rng.random((n, 1, 1)) < DEPOSIT_RATE, DEPOSIT_GAIN, 1.0)
    wgt = load * gaps * dry * blot * np.clip(np.interp(ss, s_grid, taper), 0, 1)
    wgt = wgt * np.interp(ss, s_grid, core)

    ax0 = np.interp(ss, s_grid, axis[:, 0])
    ax1 = np.interp(ss, s_grid, axis[:, 1])
    nv0 = np.interp(ss, s_grid, an[:, 0])
    nv1 = np.interp(ss, s_grid, an[:, 1])
    tcc = np.interp(ss, s_grid, tc)
    t2 = np.clip(tt + tcc * (1.0 - tt * tt), -1, 1)
    hw = np.where(t2 >= 0, np.interp(ss, s_grid, env[:, 1]),
                  np.interp(ss, s_grid, env[:, 0]))
    d = t2 * hw
    x = np.broadcast_to(ax0, t2.shape) + np.broadcast_to(nv0, t2.shape) * d
    y = np.broadcast_to(ax1, t2.shape) + np.broadcast_to(nv1, t2.shape) * d
    return x, y, np.broadcast_to(wgt, t2.shape)


def wash_for_lane(rng, s_grid, t_lo, t_hi, axis, an, env, tc, arc):
    """A broad, mottled ink wash filling the lane - the plume's body."""
    half = np.where(t_lo >= 0, env[:, 1], env[:, 0])
    thick_px = np.abs(t_hi - t_lo) * half
    taper = np.clip(s_grid / TAPER_S, 0, 1) ** 1.4
    tmid = 0.5 * (t_lo + t_hi)
    core = CORE_FLOOR + (1 - CORE_FLOOR) * np.exp(
        -((tmid - CORE_T) / CORE_SIGMA) ** 2)
    area = float(np.trapezoid(thick_px * taper, s_grid) * arc)
    n = int(area * SS * SS * WASH_DENSITY)
    if n < 8:
        return None

    w = np.maximum(thick_px * taper, 0)
    if w.sum() <= 0:
        return None
    ss = rng.choice(s_grid, size=n, p=w / w.sum())
    rel = rng.uniform(-0.02, 1.02, size=n)

    mot = ndimage.gaussian_filter1d(rng.normal(0, 1, len(s_grid)), 9.0, mode="wrap")
    mot = 1.0 + WASH_MOTTLE * mot / (np.abs(mot).max() + 1e-9)

    lo = np.interp(ss, s_grid, t_lo)
    hi = np.interp(ss, s_grid, t_hi)
    tt = lo + rel * (hi - lo)
    tcc = np.interp(ss, s_grid, tc)
    t2 = np.clip(tt + tcc * (1.0 - tt * tt), -1, 1)
    hw = np.where(t2 >= 0, np.interp(ss, s_grid, env[:, 1]),
                  np.interp(ss, s_grid, env[:, 0]))
    d = t2 * hw
    x = np.interp(ss, s_grid, axis[:, 0]) + np.interp(ss, s_grid, an[:, 0]) * d
    y = np.interp(ss, s_grid, axis[:, 1]) + np.interp(ss, s_grid, an[:, 1]) * d
    wgt = (np.interp(ss, s_grid, core) * np.interp(ss, s_grid, taper)
           * np.interp(ss, s_grid, mot) * WASH_GAIN)
    return x, y, np.maximum(wgt, 0)


def splat(buf, x, y, w, ox, oy):
    xs = (x - ox) * SS
    ys = (y - oy) * SS
    H, W = buf.shape
    x0 = np.floor(xs).astype(np.int64)
    y0 = np.floor(ys).astype(np.int64)
    fx = xs - x0
    fy = ys - y0
    for dx in (0, 1):
        for dy in (0, 1):
            xi, yi = x0 + dx, y0 + dy
            ww = w * (fx if dx else 1 - fx) * (fy if dy else 1 - fy)
            ok = (xi >= 0) & (yi >= 0) & (xi < W) & (yi < H) & (ww > 0)
            np.add.at(buf, (yi[ok], xi[ok]), ww[ok])


def render(month, mono, seed):
    axis, an, env, tc, s = frame()
    env = add_lobes(axis, env, s)
    arc = FRAME["arc_length_px"]
    bx0, by0, bx1, by1 = FRAME["bbox"]
    ox, oy = bx0 - 40, by0 - 40
    W = (bx1 + 40 - ox) * SS
    H = (by1 + 40 - oy) * SS

    items, top2 = month["items"], month["top2"]
    lanes, frac = build_lanes(month, s)
    rng = np.random.default_rng(seed)

    layers = []
    total_marks = 0
    for k, t_lo, t_hi, depth in lanes:
        m = marks_for_lane(rng, s, t_lo, t_hi, axis, an, env, tc, arc)
        if m is None:
            continue
        mult = DEPTH_SWIRL[0] + (DEPTH_SWIRL[1] - DEPTH_SWIRL[0]) * depth
        shift = (depth - 0.5) * DEPTH_SHIFT
        buf = np.zeros((H, W), np.float32)
        wsh = wash_for_lane(rng, s, t_lo, t_hi, axis, an, env, tc, arc)
        if wsh is not None:
            wx, wy = swirl(wsh[0], wsh[1], mult, shift)
            ww = wsh[2]
            wbuf = np.zeros((H, W), np.float32)
            splat(wbuf, wx, wy, ww.astype(np.float32), ox, oy)
            buf += ndimage.gaussian_filter(wbuf, WASH_BLUR)
        x, y, w = m
        x, y = swirl(x, y, mult, shift)
        mbuf = np.zeros((H, W), np.float32)
        splat(mbuf, np.ravel(x), np.ravel(y), np.ravel(w).astype(np.float32), ox, oy)
        buf += ndimage.gaussian_filter(mbuf, MARK_BLUR)
        it = items[k]
        col = INK_MONO if mono else np.array(palette.for_item(it, top2), float)
        boost = 1.45 if it["description"] in top2 else 1.0
        # composite back to front: body, then muted families, then highlights
        z = 2 if it["description"] in top2 else (0 if it["routine"] else 1)
        layers.append((z, buf, col, boost))
        total_marks += int(w.shape[0])

    dens = np.zeros((H, W), np.float32)
    acc = np.zeros((H, W, 3), np.float32)
    layers.sort(key=lambda L: L[0])
    for _z, buf, col, boost in layers:
        a = 1.0 - np.exp(-buf * (INK_GAIN * boost))
        q = np.floor(a * LEVELS) / LEVELS
        a = q + (a - q) * 0.35
        acc = acc * (1 - a[..., None]) + col[None, None, :] * a[..., None]
        dens = dens + a
    cover = np.clip(dens, 0, 1)
    img = PAPER[None, None, :] * (1 - cover[..., None]) + acc * cover[..., None]

    out = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    out = out.resize((W // SS, H // SS), Image.LANCZOS)
    print(f"  {month['month']}: {len(layers)} lanes, {total_marks} marks, "
          f"ink covers {100 * (cover > 0.04).mean():.1f}%")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("months", nargs="*", default=["2026-03", "2026-04"])
    ap.add_argument("--colour", action="store_true")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    months = {m["month"]: m for m in DATA["months"]}
    tag = "colour" if a.colour else "mono"
    outs = []
    for key in a.months:
        im = render(months[key], not a.colour, a.seed + int(key[5:]))
        im.save(OUT / f"ink-{key}-{tag}.png")
        outs.append((key, im))

    goal = Image.open(ROOT / "references" / "plume-full-v1" / "12-goal-fullplume.png")
    for name, sc in ((f"70-{tag}-full.png", 0.62), (f"71-{tag}-thumb.png", 0.26)):
        panels = [("GOAL", goal)] + [(f"{k}  ink {tag}", i) for k, i in outs]
        ims = [(t, i.resize((int(i.width * sc), int(i.height * sc)), Image.LANCZOS))
               for t, i in panels]
        w = 32 + sum(i.width for _, i in ims) + 14 * (len(ims) - 1)
        h = 32 + 22 + max(i.height for _, i in ims)
        sh = Image.new("RGB", (w, h), (26, 26, 28))
        d = ImageDraw.Draw(sh)
        x = 16
        for t, i in ims:
            sh.paste(i, (x, 38))
            d.text((x, 21), t, fill=(230, 230, 230))
            x += i.width + 14
        sh.save(OUT / name)
        print("wrote", (OUT / name).relative_to(ROOT))


if __name__ == "__main__":
    main()
