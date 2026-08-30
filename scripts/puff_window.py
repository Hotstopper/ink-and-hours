"""The (day, t) -> screen mapping, in one place.

This is the contract between the Python field and the GPU renderer. Every line
here has a counterpart in the vertex shader, and preview_puff_field.py exists
to prove the two agree. Change one, change both.

A puff is stored as a DATE and a lane offset. What it looks like on screen
depends entirely on where the window currently puts it:

    s = 1 - (window_end - day) / WINDOW_DAYS

s = 1 is the chimney (the newest day in view), s = 0 the tail (the oldest,
where TAPER_S fades it out). Scrolling moves window_end, which slides every
puff down the plume. Slowly, that is drift; quickly, that is the scroll.
"""
import numpy as np

import puff_field as PF

# All mirrored from render_puff_plume so the two renderers stay comparable.
TAPER_S = 0.085
MERGE_S0 = 0.86
MERGE_POW = 1.6
MERGE_RADIUS = 0.62
SOURCE_INK = 2.2
SOURCE_DENSITY = (0.70, 2.60)
CORE_T = 0.30
CORE_SIGMA = 0.48
CORE_FLOOR = 0.23
R_MIN_PX = 4.0
SOURCE_CALM_PX = 105.0

# Render-side calibration on puff radius.
#
# The field's geometry matches the month renderer exactly - half, frac and the
# size term g all agree to three decimals, and Sleeping draws 2,158 puffs
# against the reference's 2,090. What does NOT match is deposited area: 11.2
# Mpx against 30.9. The reference gets its bulk from evaluating radius at the
# LOCAL envelope all the way down the subdivision tree, so a puff in a wide
# section spawns a wide lineage; the field subdivides once, in (day, t), and
# scales at draw time, which loses that compounding.
#
# Scaling RADIUS rather than COUNT closes the 2.76x area gap while keeping the
# wire format at 11 MB and the instance count at ~76k - matching the reference
# on ink without paying 2.5M puffs for it.
R_SCALE = 1.66
SWIRL = None          # filled from render_ink_plume on first use

# --- mirrored from prototypes/webgl/config.js -------------------------------
# These describe what TRAVEL TIME does to a parcel of smoke. They have no
# counterpart in the month renderer - a plate is a still, and a still can end
# at a traced boundary. A sliding window cannot: the far end of the plume is
# the oldest smoke in view, and smoke that old has spread, thinned, and come
# apart. Keeping them here is what lets preview_puff_field.py still be a
# faithful picture of what the GPU draws.
DISPERSE_S0 = 0.55       # where dissipation starts, toward the tail
DISPERSE_SPREAD = 0.62   # lateral wander, in half-width units
DISPERSE_GROW = 1.10     # parcels expand
DISPERSE_FADE = 0.42     # and dilute
TAIL_DISSOLVE = 0.30     # length of the fade-out at the far end, in s units
BREAKUP_S0 = 0.85        # where the sheet stops being connected
BREAKUP_AMT = 0.45       # fraction of the field torn away at the tail
BREAKUP_DAY = 0.45       # hole size along the plume, in noise cells
BREAKUP_T = 2.5          # and across it

# Quantisation scales, from build_puff_table. The shader hashes the PACKED
# integers, so reproducing a puff's pseudo-random draw here means packing the
# same way first.
Q_DAY, Q_T, Q_RFRAC, Q_OFF = 160.0, 6000.0, 16000.0, 90.0


def _fract(x):
    """GLSL fract: x - floor(x), so it stays in [0,1) for negative x too.

    np.modf does NOT do this - it keeps the sign - and t runs negative across
    half the plume, so using it would mirror the noise field about the
    centreline and hash the two halves identically.
    """
    return x - np.floor(x)


def _smoothstep(e0, e1, x):
    u = np.clip((x - e0) / np.maximum(np.asarray(e1) - np.asarray(e0), 1e-9), 0, 1)
    return u * u * (3 - 2 * u)


def _hash21(px, py):
    """GLSL hash21, term for term."""
    px, py = _fract(px * 123.34), _fract(py * 456.21)
    d = px * (px + 45.32) + py * (py + 45.32)
    px, py = px + d, py + d
    return _fract(px * py)


def _vnoise(px, py):
    """GLSL vnoise: bilinear value noise on a unit grid."""
    ix, iy = np.floor(px), np.floor(py)
    fx, fy = px - ix, py - iy
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    a = _hash21(ix, iy)
    b = _hash21(ix + 1, iy)
    c = _hash21(ix, iy + 1)
    d = _hash21(ix + 1, iy + 1)
    return (a + (b - a) * fx) + ((c + (d - c) * fx) - (a + (b - a) * fx)) * fy


def breakup_weights(px, py, p, sel, day_px, body_pts, rim_pts):
    """Mirror of the fragment shader's break-up, per SAMPLE.

    One noise field in (day, t); every sample of every puff reads it at the
    point it actually covers. Doing it per puff does not work - a whole-puff
    dropout cannot make a hole smaller than a puff, and near the tail one haze
    puff is 150-400 px across; and a per-puff pattern averages away where a
    dozen puffs overlap every pixel.

    A sample's offset from its puff's centre is converted back into (day, t)
    through the local plume frame, so overlapping puffs agree by construction:
    a puff one day further along sits one day's worth of pixels further down
    the plume, and the two offsets cancel.
    """
    cx, cy = p["x"][sel], p["y"][sel]
    n = len(cx)
    idx = np.concatenate([np.repeat(np.arange(n), body_pts),
                          np.repeat(np.arange(n), rim_pts)])
    dx, dy = px - cx[idx], py - cy[idx]
    nx, ny = p["nx"][sel][idx], p["ny"][sel][idx]
    dt = (dx * nx + dy * ny) / np.maximum(p["hw"][sel][idx], 1.0)
    dd = (dx * ny - dy * nx) / max(day_px, 1.0)
    qx = (p["day"][sel][idx] + dd) * BREAKUP_DAY
    qy = (p["t2"][sel][idx] + dt) * BREAKUP_T
    # two octaves: one alone gives smooth oval holes that read as bites taken
    # out of a sheet, the second roughens their boundaries into something torn
    nz = _vnoise(qx, qy) * 0.66 + _vnoise(qx * 2.3 + 11.7, qy * 2.3 + 11.7) * 0.34
    b = p["brk"][sel][idx]
    cut = BREAKUP_AMT * b
    w = _smoothstep(cut - 0.16, cut + 0.16, nz)
    return (1.0 - b) + b * w / np.maximum(1.0 - cut, 0.25)


def s_of_day(day, window_end, window_days=PF.WINDOW_DAYS):
    return 1.0 - (window_end - day) / window_days


def keep_fraction(hw, surplus=PF.SURPLUS, hw_ref=PF.HW_REF):
    """How much of the shipped population a section this wide actually needs.

    The reference's puff count goes as 1/envelope_half - narrow sections need
    many small puffs, wide ones few large ones. A day visits every width as it
    travels, so the field carries SURPLUS x the mid-plume count and the tail of
    the population is faded out where the plume is broad. This is the whole
    reason packing stays constant along a plume the day is moving through.
    """
    return np.clip((hw_ref / np.maximum(hw, 1e-6)) / surplus, 0.0, 1.0)


def place(field, window_end, frame, eddies, swirl_fn, eddy_sense_fn,
          window_days=PF.WINDOW_DAYS, arc=None):
    """(day, t) -> pixel position, radius, ink weight and rim angle.

    Returns a dict of arrays for the puffs currently inside the plume, plus the
    index that selects them out of the field.
    """
    axis, an, env, tc, sg = frame
    s = s_of_day(field["day"], window_end, window_days)
    live = (s >= 0.0) & (s <= 1.0)
    s = s[live]
    day = field["day"][live]
    t = field["t"][live]
    off = field["off"][live]
    rfrac = field["rfrac"][live]
    em = field["em"][live]
    lane = field["lane"][live]
    angoff = field["angoff"][live]
    rank01 = field["rank01"][live]

    ip = lambda col: np.interp(s, sg, col)

    # merge: near the funnel the section is a few px across and the smoke has
    # not separated into strands yet, so lane structure is blended away. A puff
    # is BORN in that merged column and differentiates as it travels out.
    merge = np.clip((s - MERGE_S0) / (1.0 - MERGE_S0), 0, 1) ** MERGE_POW
    tt = t * (1.0 - merge) + (off * 0.92) * merge

    # DISPERSION. s is a date, so 1-s is how long this parcel has been out.
    disp = 1.0 - _smoothstep(0.0, DISPERSE_S0, s)

    # How torn this parcel is. The tearing itself is per SAMPLE, in
    # breakup_weights - see the note there for why it cannot be per puff.
    brk = 1.0 - _smoothstep(0.0, BREAKUP_S0, s)

    # the shader's per-puff draw, on the packed integers it actually hashes
    a_day = np.clip(day * Q_DAY, 0, 65535).astype(np.float64)
    a_ang = np.clip(angoff / np.pi * 127 + 128, 0, 255).astype(np.uint8).astype(np.float64)
    a_rank = np.clip(rank01 * 255, 0, 255).astype(np.uint8).astype(np.float64)
    phash = _fract(np.sin(a_day * 0.0173 + a_ang * 0.3110
                          + a_rank * 0.0771) * 43758.5453)
    # biased toward the extremes, so a few parcels detach instead of the whole
    # population fanning out evenly
    w = phash * 2.0 - 1.0
    w = np.sign(w) * np.abs(w) ** 0.65
    tt = tt + w * DISPERSE_SPREAD * disp

    # dispersed smoke is entitled to sit outside a boundary traced for coherent
    # smoke, so the clamp opens up as the plume ages
    lim = 1.2 + disp * DISPERSE_SPREAD * 1.4
    t2 = np.clip(tt + ip(tc) * (1.0 - tt * tt), -lim, lim)
    hw = np.where(t2 >= 0, ip(env[:, 1]), ip(env[:, 0]))
    d = t2 * hw
    x = ip(axis[:, 0]) + ip(an[:, 0]) * d
    y = ip(axis[:, 1]) + ip(an[:, 1]) * d
    ax, ay = ip(axis[:, 0]), ip(axis[:, 1])
    x, y = swirl_fn(eddies, x, y, 1.0, 0.0)

    taper = np.clip(s / TAPER_S, 0, 1) ** 1.3
    r = np.maximum(rfrac * hw * R_SCALE, R_MIN_PX) * np.sqrt(np.maximum(taper, 1e-6))
    r = r * (1.0 - merge) + (hw * MERGE_RADIUS) * merge
    r = r * (1.0 + DISPERSE_GROW * disp)        # a parcel expands as it travels

    # core: the dense dark spine low in the section. A day's leaders get a flat
    # profile across their own band instead, so they read hard-edged wherever
    # they sit - this is what replaces the month renderer's top2-to-the-edges.
    core_g = CORE_FLOOR + (1 - CORE_FLOOR) * np.exp(-((t2 - CORE_T) / CORE_SIGMA) ** 2)
    core_f = CORE_FLOOR + (1 - CORE_FLOOR) * np.exp(-(off / 0.62) ** 2)
    core = core_g * (1 - em) + core_f * em
    core = core * (1.0 - merge) + merge
    core = core * (SOURCE_DENSITY[0]
                   + (SOURCE_DENSITY[1] - SOURCE_DENSITY[0]) * s ** 1.15)
    core = core * (1.0 + (SOURCE_INK - 1.0) * merge)
    core = core * taper
    core = core * (1.0 - DISPERSE_FADE * disp)  # spread over more area = thinner
    # the tail dissolves over a long run rather than being cut at TAPER_S
    core = core * np.clip(s / max(TAIL_DISSOLVE, 1e-4), 0, 1) ** 0.75

    # rim direction: outward from the axis, turned by the local roll, plus the
    # puff's own offset from its parent - the cauliflower hierarchy
    ang = np.arctan2(y - ay, x - ax) + eddy_sense_fn(x, y, eddies) * 0.85 + angoff

    keep = rank01 < keep_fraction(hw)
    return dict(x=x, y=y, r=r, ang=ang, core=core, lane=lane, em=em,
                s=s, hw=hw, keep=keep, live=live, merge=merge,
                brk=brk, day=day, t2=t2,
                nx=ip(an[:, 0]), ny=ip(an[:, 1]))
