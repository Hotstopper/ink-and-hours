"""Stage 3b: the plume built from PUFFS.

Every previous attempt in this project - ribbons, snakes, hair, spaghetti, the
silk-scarf renderer in render_ink_plume.py - used a 1D path as its unit of
construction, and so produced path-like things. Smoke's unit is a 2D rounded
mass. A plume is the union of many overlapping puffs at several scales; that
union is what makes the silhouette cauliflower rather than scalloped.

    PUFFS      supply mass, volume and the lumpy silhouette
    FILAMENTS  the longitudinal strokes, kept as a secondary layer, are what
               make it read as smoke streaming rather than as cumulus
    BREAKUP    rims are dry and broken, and fragments detach downstream

The data mapping is unchanged from Stage 2. A description owns a lane; its
share and smoothed daily hours set how many puffs it gets and how large they
are at each point along the plume, instead of setting a band's thickness.

Geometry comes from data/plume-frame-v1.json (traced) and the eddy centres in
render_ink_plume.EDDIES (traced). Nothing is copied from reference pixels.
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
import plume_noise
from render_ink_plume import (EDDIES, SWIRL, LOBE_UP, LOBE_LO, LOBE_W, SUBLOBE,
                             swirl, add_lobes)

FRAME = json.loads((ROOT / "data" / "plume-frame-v1.json").read_text())
DATA = json.loads((ROOT / "data" / "description-daily-2026.json").read_text())
OUT = ROOT / "references" / "puff-plume-v1"
OUT.mkdir(exist_ok=True)

_LAST_LAYERS = None
PAPER = np.array([238, 228, 212], float)
INK_MONO = np.array([48, 62, 82], float)

SS = 2
TAPER_S = 0.085

# --- puff population -------------------------------------------------------
R_BASE = 0.94          # puff radius as a fraction of the lane's half-extent
R_JITTER = (0.55, 1.55)
PACKING = 7.2          # puff area laid down per unit of lane area (overlap)
CHILD_N = (3, 6)       # smaller puffs riding each puff's rim
CHILD_R = (0.34, 0.52)
LEVELS_DEEP = 2        # how many times to subdivide
R_MIN_PX = 4.0

# --- puff appearance -------------------------------------------------------
BODY_PTS = 110         # fallback; real counts scale with puff area
RIM_PTS = 90
BODY_DENSITY = 3.2     # interior samples per px^2 of puff
RIM_DENSITY = 13.0     # rim samples per px of radius
BODY_FALLOFF = 1.7
RIM_BAND = (0.72, 1.04)
RIM_ARC = 2.05         # radians of rim that actually carries dark ink
RIM_GAIN = 3.5         # the rim is the drawn edge; the interior is wash
RIM_BREAK = 0.38       # fraction of rim samples dropped - dry brush
# A puff drawn as a true circle reads as a soap bubble. Each puff gets its own
# harmonic wobble so its outline is a lumpy blob, never a circle.
WOBBLE_HARMONICS = (2, 3, 5)
WOBBLE_AMP = (0.16, 0.13, 0.09)
BODY_GAIN = 0.88

INK_GAIN = 0.108
LEVELS = 5
BLUR = 1.5

# The reference is not uniformly inked: a dense dark spine sits low in the
# section and the upper edge is porous. Without this the puffs average out
# into flat grey fog.
CORE_T = 0.30
CORE_SIGMA = 0.48
CORE_FLOOR = 0.23
# Smoke is densest where it leaves the funnel and dilutes as it travels, so
# ink weight rises toward s=1 even though the envelope narrows there.
SOURCE_DENSITY = (0.70, 2.60)   # ink multiplier at the tail -> at the throat

# Highlight ink is pinned to a share of the whole plume's ink, so it cannot
# drift with the colour mode or with how much the flanks happen to carry.
# The RATIO between the two highlights is linear in share; this constant only
# sets how loud both are together. Too high and they saturate into smooth
# ribbons that swamp the puff texture - the plume stops reading as steam.
HIGHLIGHT_EMPHASIS = 0.42

# Steam leaves a funnel as a fast, narrow, near-vertical column and only
# breaks up once it has slowed. Rotating it right at the source produced a
# hook that read as a tail rather than as smoke rising from a chimney.
SOURCE_CALM_PX = 105.0     # no eddy rotation within this radius of the funnel

# At the funnel the section is only a few px across, so every lane is squeezed
# into a sub-pixel band and the column renders as faint speckle. Physically the
# smoke has not separated into strands yet there - it is one dense column that
# differentiates as it travels. So near s=1 the lane structure is blended away:
# puffs from every description spread across the whole section and are sized to
# it. The data mapping is untouched downstream, where it is legible anyway.
MERGE_S0 = 0.86            # lane structure fades out above this s
MERGE_POW = 1.6
MERGE_RADIUS = 0.62        # puff radius as a fraction of the column half-width
SOURCE_INK = 2.2           # extra ink in the merged column
SOURCE_SEED = 7.0          # puff seeding weight at the base, where the tiny
                           # section would otherwise attract almost no puffs
# The handoff asks for the two highlights to be HARDER, not merely brighter.
# Stronger, less broken rims give them a defined edge so they read as strands
# rather than as coloured fog.
HIGHLIGHT_RIM = 1.9
HIGHLIGHT_BREAK = 0.62

# --- proportional ink, and a hazy body ------------------------------------
# Measured before this existed: the background projects are ~50% of recorded
# time but only 11-22% of the VISIBLE ink, because they are drawn first and
# everything composites over them. PROPORTIONAL_INK solves a gain per group so
# visible ink tracks share of time instead.
#
# BODY_HAZE keeps that larger grey mass reading as steam rather than as a solid
# slab: the background's puffs are bigger, softer, and nearly rimless, so it
# gains area and loses hardness. Rims are what make a puff look solid.
#
# Set either to False to get the previous behaviour back.
PROPORTIONAL_INK = True
PROPORTION_ITERS = 4       # visibility couples the groups, so the fit iterates
FIT_STRIDE = 4             # decimation used only while fitting
BODY_HAZE = True

# First attempt at the haze took rims off and blurred hard, which produced big
# amorphous blobs - spilled ink, not steam. Steam needs TEXTURE, not softness:
# many overlapping puffs with faint broken rims and cauliflower edges. So the
# body keeps its rims (quietly), blurs far less, and subdivides one level
# deeper with more puffs, while staying broad and soft-edged overall.
HAZE_RADIUS = 1.18         # broader than a family strand, not enormous
HAZE_RIM = 0.60            # rims kept, but soft - they are what give structure
HAZE_BREAK = 1.55          # and heavily broken, so no hard outline forms
HAZE_BLUR = 1.9            # vs BLUR elsewhere; 3.6 dissolved all the detail
HAZE_LEVELS = 3            # one more subdivision -> cauliflower at the edges
HAZE_PACKING = 1.7         # more overlapping puffs for internal structure
HAZE_FILAMENTS = 2.1       # streaming strokes through the body, so it moves

ROOT_S = 0.955             # the root: a deterministic stack of puffs plugging
ROOT_N = 30                # the column into the funnel. Random seeding cannot
ROOT_R = 0.95              # guarantee ink at one specific point, and the plume
ROOT_INK = 2.6             # must be attached to the chimney in EVERY month.

# The funnel sits near the bbox corner, so a tight crop puts the plume's most
# important pixels under the border feather. The margin must clear it.
MARGIN = 100
ALPHA_FLOOR = 0.045    # coverage below this is noise, not ink
FEATHER = 18.0         # px of alpha falloff at the plate border

FILAMENT_GAIN = 0.42   # streaming strokes, kept from the previous renderer
OVERLAP = 3.1
MIN_HALF = 0.022
DEPTH_SWIRL = (0.45, 1.65)
DEPTH_SHIFT = 26.0


def alpha_of(buf, gain):
    """Deposited ink -> coverage. Quantised: smooth gradients read as fog."""
    a = 1.0 - np.exp(-buf * gain)
    q = np.floor(a * LEVELS) / LEVELS
    return q + (a - q) * 0.4


def solve_gain(buf, target, lo=0.002, hi=60.0, iters=34):
    """Find the gain whose total coverage equals target. Monotone in gain."""
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if alpha_of(buf, mid).sum() < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


CHIMNEY = np.array(FRAME["chimney"], float)


def source_calm(x, y):
    """1 far from the funnel, 0 at it. Smoke is coherent where it is fastest."""
    d = np.sqrt((x - CHIMNEY[0]) ** 2 + (y - CHIMNEY[1]) ** 2)
    u = np.clip(d / SOURCE_CALM_PX, 0, 1)
    return u * u * (3 - 2 * u)


def swirl_e(eddies, x, y, mult=1.0, shift=0.0):
    """As render_ink_plume.swirl, but with this month's perturbed eddies."""
    calm = source_calm(x, y)
    mult = mult * calm
    shift = shift * calm
    for cx, cy, rad, sense in eddies:
        dx, dy = x - cx, y - cy
        w = np.exp(-(dx * dx + dy * dy) / (2.0 * rad * rad))
        a = sense * SWIRL * mult * w
        ca, sa = np.cos(a), np.sin(a)
        x, y = cx + dx * ca - dy * sa, cy + dx * sa + dy * ca
    return x, y + shift


def add_lobes_e(eddies, axis, env, s, phase=0.0):
    """Billow lobes at this month's eddy positions, slid along s by phase."""
    env = env.copy()
    up = np.zeros_like(s)
    lo = np.zeros_like(s)
    for cx, cy, rad, sense in eddies:
        se = s[int(np.argmin((axis[:, 0] - cx) ** 2 + (axis[:, 1] - cy) ** 2))]
        se = se + phase
        for amp, wid, ph in ((1.0, LOBE_W, 0.0),
                             (SUBLOBE[0], SUBLOBE[1], +SUBLOBE[1] * 1.7),
                             (SUBLOBE[0], SUBLOBE[1], -SUBLOBE[1] * 1.7)):
            d = (s - (se + ph)) / wid
            bump = amp * 0.5 * (1.0 + np.cos(np.pi * np.clip(d, -1, 1)))
            up += bump
            lo += bump * (LOBE_LO / LOBE_UP)
    env[:, 0] = env[:, 0] * (1.0 + LOBE_UP * up)
    env[:, 1] = env[:, 1] * (1.0 + LOBE_UP * lo)
    return env


def eddy_sense(x, y, eddies=EDDIES):
    """Roll direction at a point, from the traced eddies."""
    tot = np.zeros_like(x)
    wsum = np.zeros_like(x) + 1e-9
    for cx, cy, rad, sense in eddies:
        w = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2.0 * (rad * 1.8) ** 2))
        tot += sense * w
        wsum += w
    return tot / wsum


def build_lanes(month, s):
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
        centre = 1.0 - (lo + cum)
        half = np.maximum(frac[k] * OVERLAP, MIN_HALF)
        # Bands must stay inside the envelope. A band reaching past |t|=1 has
        # its samples CLIPPED to the boundary, and they pile up there into a
        # smooth hairline tracing the plume's edge - the stray-curve artifact.
        half = np.minimum(half, 1.0 - np.abs(np.clip(centre, -1, 1)) * 0.35)
        centre = np.clip(centre, -1.0, 1.0)
        lanes.append((k, centre, half, frac[k], rank / max(n - 1, 1)))
    return lanes


def seed_puffs(rng, s_grid, centre, half, frac, axis, an, env, tc, arc, depth,
               eddies=EDDIES, core_t=None, flat_core=False, packing=1.0):
    """Place puff centres along one description's lane."""
    hw = np.where(centre >= 0, env[:, 1], env[:, 0])
    taper = np.clip(s_grid / TAPER_S, 0, 1) ** 1.3
    band_px = 2.0 * half * hw
    area = float(np.trapezoid(band_px * taper, s_grid) * arc)

    radius_s = R_BASE * half * hw * (0.40 + 1.05 * np.sqrt(np.maximum(frac, 0) * 6.0))
    radius_s = np.maximum(radius_s, R_MIN_PX)
    rmean = float(np.mean(radius_s))
    n = int(PACKING * packing * area / (np.pi * rmean * rmean + 1e-6))
    if n < 1:
        return None

    merge_g = np.clip((s_grid - MERGE_S0) / (1.0 - MERGE_S0), 0, 1) ** MERGE_POW
    w = np.maximum(band_px * taper, 0) * (1.0 + SOURCE_SEED * merge_g)
    if w.sum() <= 0:
        return None
    ss = rng.choice(s_grid, size=n, p=w / w.sum())
    off = rng.uniform(-1.0, 1.0, size=n)

    tt = np.interp(ss, s_grid, centre) + off * np.interp(ss, s_grid, half)
    merge = np.clip((ss - MERGE_S0) / (1.0 - MERGE_S0), 0, 1) ** MERGE_POW
    tt = tt * (1.0 - merge) + (off * 0.92) * merge
    tcc = np.interp(ss, s_grid, tc)
    t2 = np.clip(tt + tcc * (1.0 - tt * tt), -1.2, 1.2)
    hh = np.where(t2 >= 0, np.interp(ss, s_grid, env[:, 1]),
                  np.interp(ss, s_grid, env[:, 0]))
    d = t2 * hh
    x = np.interp(ss, s_grid, axis[:, 0]) + np.interp(ss, s_grid, an[:, 0]) * d
    y = np.interp(ss, s_grid, axis[:, 1]) + np.interp(ss, s_grid, an[:, 1]) * d

    mult = DEPTH_SWIRL[0] + (DEPTH_SWIRL[1] - DEPTH_SWIRL[0]) * depth
    x, y = swirl_e(eddies, x, y, mult, (depth - 0.5) * DEPTH_SHIFT)

    r = np.interp(ss, s_grid, radius_s) * rng.uniform(*R_JITTER, size=n)
    r = r * np.interp(ss, s_grid, taper) ** 0.5
    r = r * (1.0 - merge) + (hh * MERGE_RADIUS
                             * rng.uniform(0.7, 1.35, size=n)) * merge
    # outward normal, turned by the local roll: where the dark rim sits
    ax = np.interp(ss, s_grid, axis[:, 0])
    ay = np.interp(ss, s_grid, axis[:, 1])
    ang = np.arctan2(y - ay, x - ax)
    ang = ang + eddy_sense(x, y, eddies) * 0.85
    ct = CORE_T if core_t is None else core_t
    if flat_core:
        # Measured from the highlight's OWN band, not from the global spine,
        # so both highlights are treated identically whichever edge they sit
        # on - while still fading at their edges rather than filling flat.
        core = CORE_FLOOR + (1 - CORE_FLOOR) * np.exp(-(off / 0.62) ** 2)
    else:
        core = CORE_FLOOR + (1 - CORE_FLOOR) * np.exp(
            -((t2 - ct) / CORE_SIGMA) ** 2)
    core = core * (1.0 - merge) + merge          # undivided at the source
    core = core * (SOURCE_DENSITY[0]
                   + (SOURCE_DENSITY[1] - SOURCE_DENSITY[0]) * ss ** 1.15)
    core = core * (1.0 + (SOURCE_INK - 1.0) * merge)
    return x, y, np.maximum(r, R_MIN_PX), ang, core


def subdivide(rng, x, y, r, ang, core, levels):
    """Each puff carries smaller puffs on its rim - the scale hierarchy that
    stops a plume looking like a balloon."""
    xs, ys, rs, as_, cs = [x], [y], [r], [ang], [core]
    cx, cy, cr, ca, cc = x, y, r, ang, core
    for _ in range(levels):
        k = int(rng.integers(CHILD_N[0], CHILD_N[1] + 1))
        nx, ny, nr, na, nc = [], [], [], [], []
        for _i in range(k):
            th = ca + rng.uniform(-1.5, 1.5, size=len(cx))
            rr = cr * rng.uniform(CHILD_R[0], CHILD_R[1], size=len(cx))
            px = cx + np.cos(th) * (cr - rr * 0.45)
            py = cy + np.sin(th) * (cr - rr * 0.45)
            keep = rr > R_MIN_PX
            nx.append(px[keep]); ny.append(py[keep])
            nr.append(rr[keep]); na.append(th[keep]); nc.append(cc[keep])
        if not nx:
            break
        cx, cy = np.concatenate(nx), np.concatenate(ny)
        cr, ca, cc = np.concatenate(nr), np.concatenate(na), np.concatenate(nc)
        if len(cx) == 0:
            break
        xs.append(cx); ys.append(cy); rs.append(cr); as_.append(ca); cs.append(cc)
    return (np.concatenate(xs), np.concatenate(ys), np.concatenate(rs),
            np.concatenate(as_), np.concatenate(cs))


def puff_samples(rng, x, y, r, ang, core, body_pts=None, rim_pts=None,
                 rim_boost=1.0, break_scale=1.0):
    """Interior wash plus a dry, broken rim arc, for every puff at once."""
    n = len(x)
    BODY_PTS = body_pts or globals()["BODY_PTS"]
    RIM_PTS = rim_pts or globals()["RIM_PTS"]
    phase = rng.uniform(0, 2 * np.pi, size=(n, len(WOBBLE_HARMONICS)))
    amp = np.array(WOBBLE_AMP)[None, :] * rng.uniform(0.4, 1.6, size=(n, len(WOBBLE_AMP)))

    def wobble(a):
        """Per-puff radial modulation - turns each circle into a lumpy blob."""
        out = np.ones_like(a)
        for j, k in enumerate(WOBBLE_HARMONICS):
            out = out + amp[:, j][:, None] * np.sin(k * a + phase[:, j][:, None])
        return out
    # interior: uniform in the disc, weight falling off toward the edge
    u = rng.random((n, BODY_PTS))
    th = rng.uniform(0, 2 * np.pi, size=(n, BODY_PTS))
    rad = np.sqrt(u)
    rw_b = wobble(th)
    bx = x[:, None] + np.cos(th) * rad * r[:, None] * rw_b
    by = y[:, None] + np.sin(th) * rad * r[:, None] * rw_b
    bw = (1.0 - rad ** 2) ** BODY_FALLOFF * BODY_GAIN
    bw = bw * rng.uniform(0.55, 1.45, size=(n, 1)) * core[:, None]

    # rim: an arc, not a full circle, broken into dry-brush fragments
    a = ang[:, None] + rng.uniform(-RIM_ARC / 2, RIM_ARC / 2, size=(n, RIM_PTS))
    rr = rng.uniform(RIM_BAND[0], RIM_BAND[1], size=(n, RIM_PTS)) * wobble(a)
    rx = x[:, None] + np.cos(a) * rr * r[:, None]
    ry = y[:, None] + np.sin(a) * rr * r[:, None]
    keep = (rng.random((n, RIM_PTS)) > RIM_BREAK * break_scale).astype(float)
    rw = keep * RIM_GAIN * rim_boost * rng.uniform(0.5, 1.5, size=(n, 1))
    rw = rw * (r[:, None] / (r[:, None] + 2.0))       # tiny puffs stay faint
    rw = rw * (0.35 + 0.65 * core[:, None]) ** 1.5   # hard rims only near the spine

    return (np.concatenate([bx.ravel(), rx.ravel()]),
            np.concatenate([by.ravel(), ry.ravel()]),
            np.concatenate([bw.ravel(), rw.ravel()]))


def splat(buf, x, y, w, ox, oy):
    xs = (x - ox) * SS
    ys = (y - oy) * SS
    H, W = buf.shape
    x0 = np.floor(xs).astype(np.int64)
    y0 = np.floor(ys).astype(np.int64)
    fx, fy = xs - x0, ys - y0
    for dx in (0, 1):
        for dy in (0, 1):
            xi, yi = x0 + dx, y0 + dy
            ww = w * (fx if dx else 1 - fx) * (fy if dy else 1 - fy)
            ok = (xi >= 0) & (yi >= 0) & (xi < W) & (yi < H) & (ww > 0)
            np.add.at(buf, (yi[ok], xi[ok]), ww[ok])


# Two ways to stop the highlights being swallowed by the heavy blue-grey body.
# Highlight gains are solved for linear encoding, so an opacity multiplier no
# longer does anything - it is overwritten. What is left to choose is how much
# ink the pair gets (emphasis) and how far their colour is pushed off the
# blue-grey body (lift).
HIGHLIGHT_MODES = {
    "quiet": dict(alpha=1.0, lift=0.00, emphasis=0.42),
    "lift":  dict(alpha=1.0, lift=0.85, emphasis=0.42),
    "loud":  dict(alpha=1.0, lift=0.55, emphasis=0.70),
    # Pastel: prominence comes from ink quantity and from lightness, NOT from
    # saturation. The lift is off because it raises saturation as well as
    # lightness, which is the opposite of pastel.
    "pastel": dict(alpha=1.0, lift=0.00, emphasis=0.70),
    "base":  dict(alpha=1.0, lift=0.00, emphasis=0.42),
}


MONTH_KEYS = [m["month"] for m in DATA["months"]]
NOISE_STRENGTH = 1.0
_S_GRID = frame()[4]
NOISE = plume_noise.build(MONTH_KEYS, _S_GRID, EDDIES, NOISE_STRENGTH)


def render(month, mono, seed, filaments=True, hl="base", noise=True,
           return_stats=False):
    axis, an, env, tc, s = frame()

    # Deform the traced frame for this month. This reaches the CORE of the
    # plume - the flow axis, the dense spine's position across the section,
    # the envelope and the eddies - not just the fluffy periphery.
    nz = NOISE[month["month"]] if noise else None
    eddies, core_t, lobe_phase = EDDIES, CORE_T, 0.0
    if nz is not None:
        axis = axis + an * nz.axis_off[:, None]
        tc = np.clip(tc + nz.spine_off, -0.9, 0.9)
        env = env.copy()
        env[:, 0] *= nz.env_up
        env[:, 1] *= nz.env_lo
        eddies, core_t, lobe_phase = nz.eddies, CORE_T + nz.core_t_shift, nz.lobe_phase
    env = add_lobes_e(eddies, axis, env, s, lobe_phase)
    arc = FRAME["arc_length_px"]
    bx0, by0, bx1, by1 = FRAME["bbox"]
    ox, oy = bx0 - MARGIN, by0 - MARGIN
    W = (bx1 + MARGIN - ox) * SS
    H = (by1 + MARGIN - oy) * SS

    items, top2 = month["items"], month["top2"]
    mode = HIGHLIGHT_MODES[hl]
    rng = np.random.default_rng(seed)
    layers = []
    n_puffs = 0

    for k, centre, half, frac, depth in build_lanes(month, s):
        is_hl = items[k]["description"] in top2
        is_bg = items[k]["routine"]
        haze = is_bg and BODY_HAZE
        seeded = seed_puffs(rng, s, centre, half, frac, axis, an, env, tc, arc,
                            depth, eddies, core_t, flat_core=is_hl,
                            packing=HAZE_PACKING if haze else 1.0)
        if seeded is None:
            continue
        x, y, r, ang, core = subdivide(
            rng, *seeded, HAZE_LEVELS if haze else LEVELS_DEEP)
        if haze:
            r = r * HAZE_RADIUS
        n_puffs += len(x)
        buf = np.zeros((H, W), np.float32)
        # big puffs first so smaller ones sit in front of them
        # Sample count must scale with puff AREA - a fixed count leaves big
        # puffs hollow and speckled while over-inking small ones.
        for lo, hi in ((0.55, 1.0), (0.28, 0.55), (0.0, 0.28)):
            qlo = np.quantile(r, lo)
            qhi = np.quantile(r, hi)
            m = (r >= qlo) & (r <= qhi) if hi < 1.0 else (r >= qlo)
            if m.sum() == 0:
                continue
            rm = float(np.mean(r[m]))
            bp = int(np.clip(BODY_DENSITY * rm * rm, 48, 1600))
            rp = int(np.clip(RIM_DENSITY * rm, 40, 700))
            px, py, pw = puff_samples(rng, x[m], y[m], r[m], ang[m], core[m], bp, rp,
                                      rim_boost=(HIGHLIGHT_RIM if is_hl else
                                                 HAZE_RIM if haze else 1.0),
                                      break_scale=(HIGHLIGHT_BREAK if is_hl else
                                                   HAZE_BREAK if haze else 1.0))
            splat(buf, px, py, pw.astype(np.float32), ox, oy)
        buf = ndimage.gaussian_filter(buf, HAZE_BLUR if haze else BLUR)

        it = items[k]
        col = (INK_MONO if mono
               else np.array(palette.for_item(it, top2, mode["lift"]), float))
        boost = mode["alpha"] if it["description"] in top2 else 1.0
        z = 2 if it["description"] in top2 else (0 if it["routine"] else 1)
        layers.append((z, depth, buf, col, boost, it["description"]))

    # Root: always plant the column on the funnel.
    rs = np.linspace(ROOT_S, 1.0, ROOT_N)
    rxa = np.interp(rs, s, axis[:, 0])
    rya = np.interp(rs, s, axis[:, 1])
    rtc = np.interp(rs, s, tc)
    rhh = np.where(rtc >= 0, np.interp(rs, s, env[:, 1]), np.interp(rs, s, env[:, 0]))
    rx = rxa + np.interp(rs, s, an[:, 0]) * rtc * rhh
    ry = rya + np.interp(rs, s, an[:, 1]) * rtc * rhh
    rr = np.maximum(rhh * ROOT_R, 7.0)
    rang = np.arctan2(np.gradient(ry), np.gradient(rx)) + np.pi / 2
    rbuf = np.zeros((H, W), np.float32)
    rpx, rpy, rpw = puff_samples(rng, rx, ry, rr, rang,
                                 np.full(len(rx), ROOT_INK),
                                 int(np.clip(BODY_DENSITY * rr.mean() ** 2, 60, 1600)),
                                 int(np.clip(RIM_DENSITY * rr.mean(), 40, 700)))
    splat(rbuf, rpx, rpy, rpw.astype(np.float32), ox, oy)
    layers.append((0, -1.0, ndimage.gaussian_filter(rbuf, BLUR),
                   INK_MONO if mono else np.array(palette.background("root"), float),
                   1.0, "__root__"))

    if filaments:
        import render_ink_plume as RIP
        for k, centre, half, frac, depth in build_lanes(month, s):
            if float(np.mean(frac)) < 0.018:   # thin lanes degenerate into stray hairlines
                continue
            m = RIP.marks_for_lane(rng, s,
                                   np.clip(centre - half, -1, 1),
                                   np.clip(centre + half, -1, 1),
                                   axis, an, env, tc, arc)
            if m is None:
                continue
            # A lane with only a handful of long marks reads as a stray hair
            # across the plume rather than as streaming texture.
            if m[0].shape[0] < 45:
                continue
            fx, fy, fw = m
            mult = DEPTH_SWIRL[0] + (DEPTH_SWIRL[1] - DEPTH_SWIRL[0]) * depth
            fx, fy = swirl_e(eddies, fx, fy, mult, (depth - 0.5) * DEPTH_SHIFT)
            buf = np.zeros((H, W), np.float32)
            fg = FILAMENT_GAIN * (HAZE_FILAMENTS
                                  if (items[k]["routine"] and BODY_HAZE) else 1.0)
            splat(buf, np.ravel(fx), np.ravel(fy),
                  np.ravel(fw).astype(np.float32) * fg, ox, oy)
            buf = ndimage.gaussian_filter(buf, 1.2)
            it = items[k]
            col = (INK_MONO if mono
                   else np.array(palette.for_item(it, top2, mode["lift"]), float))
            z = 2 if it["description"] in top2 else (0 if it["routine"] else 1)
            layers.append((z, depth + 0.01, buf, col,
                           mode["alpha"] if it["description"] in top2 else 1.0,
                           it["description"]))

    # LINEAR HIGHLIGHT ENCODING
    # Geometry alone cannot deliver it: the two highlights sit on opposite
    # edges where the envelope half-width differs, so equal shares deposit
    # unequal ink. Solve each highlight's gain so its total COVERAGE is
    # proportional to its share, keeping their combined ink where it was.
    hl_idx = [i for i, L in enumerate(layers) if L[5] in top2]
    if hl_idx:
        share = {i["description"]: i["share"] for i in month["items"]}
        body = sum(alpha_of(L[2], INK_GAIN * L[4]).sum()
                   for j, L in enumerate(layers) if j not in hl_idx)
        for i in hl_idx:
            tgt = body * share[layers[i][5]] * mode["emphasis"]
            g = solve_gain(layers[i][2], tgt)
            L = layers[i]
            layers[i] = (L[0], L[1], L[2], L[3], g / INK_GAIN, L[5])

    # PROPORTIONAL INK
    # Solve one gain multiplier per group so each group's visible ink matches
    # its share of recorded time. The highlight ratio solved above survives,
    # because scaling the whole group leaves the ratio inside it untouched.
    if PROPORTIONAL_INK:
        routine = {i["description"] for i in month["items"] if i["routine"]}
        share = {i["description"]: i["share"] for i in month["items"]}

        def group_of(name):
            if name == "__root__":
                return None
            return "hi" if name in top2 else ("bg" if name in routine else "fam")

        want = {"bg": 0.0, "fam": 0.0, "hi": 0.0}
        for name, sh in share.items():
            want[group_of(name)] += sh
        idx = {"bg": [], "fam": [], "hi": []}
        for j, L in enumerate(layers):
            g = group_of(L[5])
            if g:
                idx[g].append(j)

        # Fit against VISIBLE ink, not deposited ink. The background sits at the
        # back, so most of what it deposits is hidden; equalising deposits left
        # it at ~37% against a 50% target. Visibility couples the groups - more
        # colour in front means less grey showing - so this iterates.
        # The fit only needs ratios, so it runs on a decimated copy - full
        # resolution here cost minutes per month for no extra accuracy.
        d = FIT_STRIDE
        small = [L[2][::d, ::d] for L in layers]

        def visible_by_group(order):
            trans = np.ones(small[0].shape, np.float32)
            got = {"bg": 0.0, "fam": 0.0, "hi": 0.0}
            for j in reversed(order):
                L = layers[j]
                a = alpha_of(small[j], INK_GAIN * L[4]).astype(np.float32)
                g = group_of(L[5])
                if g:
                    got[g] += float((a * trans).sum())
                trans *= (1.0 - a)
            return got

        for _ in range(PROPORTION_ITERS):
            order = sorted(range(len(layers)), key=lambda j: (layers[j][0], layers[j][1]))
            got = visible_by_group(order)
            total = sum(got.values()) or 1.0
            for g, js in idx.items():
                if not js or want[g] <= 0 or got[g] <= 0:
                    continue
                ratio = (want[g] * total / got[g]) ** 0.75
                k = float(np.clip(ratio, 0.35, 3.0))
                for j in js:
                    L = layers[j]
                    layers[j] = (L[0], L[1], L[2], L[3], L[4] * k, L[5])

    # Debug hook: lets tooling inspect the per-description coverage buffers
    # that the composite is built from. Costs nothing when unused.
    global _LAST_LAYERS
    _LAST_LAYERS = layers

    layers.sort(key=lambda L: (L[0], L[1]))
    dens = np.zeros((H, W), np.float32)
    acc = np.zeros((H, W, 3), np.float32)
    for _z, _d, buf, col, boost, _n in layers:
        a = alpha_of(buf, INK_GAIN * boost)
        acc = acc * (1 - a[..., None]) + col[None, None, :] * a[..., None]
        dens = dens + a
    cover = np.clip(dens, 0, 1)
    img = PAPER[None, None, :] * (1 - cover[..., None]) + acc * cover[..., None]

    stats = None
    if return_stats:
        # Visible ink per description: a layer's alpha times the transmittance
        # of everything drawn in front of it. This is what the eye actually
        # receives, not what was deposited.
        stats = {}
        trans = np.ones((H, W), np.float32)
        for _z, _d, buf, _c, boost, name in reversed(layers):
            a = alpha_of(buf, INK_GAIN * boost).astype(np.float32)
            stats[name] = stats.get(name, 0.0) + float((a * trans).sum())
            trans *= (1.0 - a)

    out = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    out = out.resize((W // SS, H // SS), Image.LANCZOS)

    # RGBA plate: the train page needs the sky to show through, so alpha comes
    # from coverage and the colour is un-premultiplied. Two corrections, both
    # visible as a grey rectangle over the sky without them: a floor, because
    # near-zero coverage carries meaningless colour, and a border feather, so
    # the plate does not end on a hard edge.
    a = np.clip((cover - ALPHA_FLOOR) / (1.0 - ALPHA_FLOOR), 0, 1)
    fy = np.clip(np.minimum(np.arange(H), H - 1 - np.arange(H)) / (FEATHER * SS), 0, 1)
    fx = np.clip(np.minimum(np.arange(W), W - 1 - np.arange(W)) / (FEATHER * SS), 0, 1)
    a = a * fy[:, None] * fx[None, :]
    straight = acc / np.maximum(cover, 1e-6)[..., None]
    rgba = np.concatenate([np.clip(straight, 0, 255),
                           np.clip(a * 255.0, 0, 255)[..., None]], -1)
    plate = Image.fromarray(rgba.astype(np.uint8), "RGBA").resize(
        (W // SS, H // SS), Image.LANCZOS)
    out.plate = plate
    print(f"  {month['month']}: {n_puffs} puffs, {len(layers)} layers, "
          f"ink covers {100 * (cover > 0.04).mean():.1f}%")
    return (out, stats) if return_stats else out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("months", nargs="*", default=["2026-03", "2026-04"])
    ap.add_argument("--colour", action="store_true")
    ap.add_argument("--no-filaments", action="store_true")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--highlight", choices=list(HIGHLIGHT_MODES), default="pastel")
    ap.add_argument("--no-noise", action="store_true",
                    help="render the untouched traced frame for every month")
    a = ap.parse_args()
    months = {m["month"]: m for m in DATA["months"]}
    tag = "colour" if a.colour else "mono"
    outs = []
    for key in a.months:
        im = render(months[key], not a.colour, a.seed + int(key[5:]),
                    filaments=not a.no_filaments, hl=a.highlight,
                    noise=not a.no_noise)
        im.save(OUT / f"puff-{key}-{tag}-{a.highlight}.png")
        im.plate.save(OUT / f"plate-{key}-{tag}-{a.highlight}.png")
        outs.append((key, im))

    goal = Image.open(ROOT / "references" / "plume-full-v1" / "12-goal-fullplume.png")
    for name, sc in ((f"80-{tag}-{a.highlight}-full.png", 0.62),
                     (f"81-{tag}-{a.highlight}-thumb.png", 0.26)):
        panels = [("GOAL", goal)] + [(f"{k}  puff {tag}", i) for k, i in outs]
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
