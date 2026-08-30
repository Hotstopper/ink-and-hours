"""Puffs that belong to DAYS, not to windows.

render_puff_plume.seed_puffs draws a lane's whole population in one go, from a
single RNG shared across every lane in the month, with a count derived from the
lane's integrated pixel area. Both of those couple every puff to every other
puff: perturbing ONE day of ONE description by 1% changes the puff count, which
shifts the RNG stream, which re-rolls the entire month (measured: 71,465 puffs
-> 64,748, mean per-lane pixel correlation 0.64, only 1 lane of 37 above 0.9).

That is invisible behind a 900ms crossfade and fatal to anything continuous - a
window sliding one day at a time would boil rather than flow.

Here a day is a closed unit. Its puffs come from default_rng(DAY_SEED + day),
so they depend on that day's data and nothing else, and they are stored in
(day, t): position ALONG the plume is a date, position ACROSS it is the lane.
Sliding the window then TRANSLATES puffs down the plume instead of re-rolling
them, which is both the scroll and - run slowly - the drift of real smoke.

What is deliberately NOT baked in, because it depends on where a day currently
sits in the window and therefore changes every frame:

    pixel radius      r = rfrac * envelope_half(s)
    the dense spine   core is a function of t2, which needs the spine at s
    the merged column near the funnel  (MERGE_S0)
    the source-density ramp along s

Those are shipped as per-puff SHAPE parameters and evaluated at draw time.
"""
import numpy as np

import lane_layout

# The plume holds this many days end to end. It fixes the conversion between a
# pixel offset and a day offset, which the child-puff placement needs, so a
# different window means a rebuild.
WINDOW_DAYS = 30

DAY_SEED = 90210

# Mirrors render_puff_plume, so the two renderers stay comparable.
R_BASE = 0.94
R_JITTER = (0.55, 1.55)
PACKING = 7.2
CHILD_N = (3, 6)
CHILD_R = (0.34, 0.52)
LEVELS_DEEP = 2
HAZE_LEVELS = 3
HAZE_PACKING = 1.7
HAZE_RADIUS = 1.18
MIN_HALF = 0.022

# Puff COUNT in the reference scales as 1/envelope_half - a narrow section
# needs many small puffs, a wide one few large ones. A day travels through
# every section width as the window slides, so no single count is right for it.
# The field therefore carries a surplus and each puff a rank in [0,1]; the
# renderer fades out the tail of the population where the plume is wide. This
# is what keeps packing constant along a plume the day is moving through.
SURPLUS = 1.8



R_MIN_PX = 4.0       # a puff below this never gets drawn, so never gets born

# Envelope half-width the build-time numbers are quoted against. This is NOT
# the arc-weighted mean of the traced envelope (46.3) - it is the width puffs
# actually experience once add_lobes_e has billowed the envelope out, measured
# over a live window at 78.0. Quoting the count against the traced value made
# keep_fraction cull to 33% instead of 56% and the plume came out half-inked.
HW_REF = 78.0

# Straight multiplier on the puff count. The count formula is self-consistent
# in hw (area goes as hw, radius squared as hw squared, so n goes as 1/hw) but
# its absolute scale still has to be pinned against the reference renderer.
# Calibrated so a 30-day window draws about as many puffs as the month
# renderer's 66,235.
PUFF_CAL = 1.0


def _r_px(rfrac, hw=HW_REF):
    """Pixel radius at a given section width, with the reference's floor."""
    return np.maximum(rfrac * hw, R_MIN_PX)


def _sub_st(rng, day, t, rfrac, off, em, lane, angoff, levels,
            day_per_px):
    """Subdivision, in (day, t) rather than in pixels.

    Same shape as render_puff_plume.subdivide: children ride the parent's rim,
    biased around its outward angle, each 0.34-0.52 of the parent, and - the
    part that bounds the whole thing - a child smaller than R_MIN_PX is never
    created. Without that cutoff the population grows by up to 259x per lane
    instead of the reference's 2.2x, which is an out-of-memory kill, not a
    slow build.

    A child has to be an independent (day, t) puff or it could not travel with
    its parent when the window slides, so the pixel offsets are converted using
    the reference envelope. Getting that aspect slightly wrong in the very
    widest and narrowest sections only makes a cluster marginally elliptical.

    angoff is the puff's rim direction measured RELATIVE to the local outward
    normal. The renderer adds the runtime normal back, so the cauliflower
    hierarchy survives while the rims still turn with the eddies.
    """
    D, T, R, O, E, L, A = [day], [t], [rfrac], [off], [em], [lane], [angoff]
    cd, ct, cr, co, ce, cl, ca = day, t, rfrac, off, em, lane, angoff
    for _ in range(levels):
        k = int(rng.integers(CHILD_N[0], CHILD_N[1] + 1))
        acc = [[] for _ in range(7)]
        for _i in range(k):
            th = ca + rng.uniform(-1.5, 1.5, size=len(cd))
            rr = cr * rng.uniform(CHILD_R[0], CHILD_R[1], size=len(cd))
            keep = _r_px(rr) > R_MIN_PX          # the bound
            if not keep.any():
                continue
            # Sit on the parent's rim, slightly inside it. rfrac is ALREADY a
            # fraction of the local half-width and t is normalised to that same
            # half-width, so the across-plume step is envelope-free and stays
            # correct at every section width. Only the along-plume step needs a
            # px conversion, and there a reference width is harmless.
            step = cr - rr * 0.45
            pd = cd + np.cos(th) * step * HW_REF * day_per_px
            pt = ct + np.sin(th) * step
            for lst, v in zip(acc, (pd, pt, rr, co, ce, cl, th)):
                lst.append(v[keep])
        if not acc[0]:
            break
        cd, ct, cr, co, ce, cl, ca = (np.concatenate(v) for v in acc)
        if len(cd) == 0:
            break
        for lst, v in zip((D, T, R, O, E, L, A), (cd, ct, cr, co, ce, cl, ca)):
            lst.append(v)
    return [np.concatenate(v) for v in (D, T, R, O, E, L, A)]


def build(arc_px, verbose=True):
    """Generate the whole year's puffs. Returns a dict of flat arrays."""
    ys, order, em, frac, centre, half = lane_layout.build()
    n_days = ys.n_days
    rank_of = {k: r for r, k in enumerate(order)}
    n_lanes = len(order)

    # a day is this many px along the plume, at the reference window
    px_per_day = arc_px / WINDOW_DAYS
    day_per_px = 1.0 / px_per_day

    out = {n: [] for n in ("day", "t", "rfrac", "off", "em", "lane",
                           "rank01", "angoff")}
    per_day = np.zeros(n_days, int)

    for d in range(n_days):
        rng = np.random.default_rng(DAY_SEED + d)
        for k in order:
            f = frac[k, d]
            if f <= 1e-6:
                continue
            h = half[k, d]
            e = em[k, d]
            haze = bool(ys.routine[k])

            # radius as a FRACTION of the local envelope half-width, so the
            # puff grows as it drifts into the wide part of the plume
            g = 0.40 + 1.05 * np.sqrt(max(f, 0) * 6.0)
            rf = R_BASE * h * g * (HAZE_RADIUS if haze else 1.0)

            # reference count, evaluated at HW_REF, then the surplus
            band_px = 2.0 * h * HW_REF
            area = band_px * px_per_day
            # render_puff_plume floors radius at R_MIN_PX *before* taking the
            # mean that sets the count. Skipping it makes a narrow lane divide
            # by a sub-pixel radius and ask for ~64x the puffs it needs.
            rmean = max(rf * HW_REF, R_MIN_PX)
            pack = PACKING * (HAZE_PACKING if haze else 1.0)
            n = int(PUFF_CAL * SURPLUS * pack * area / (np.pi * rmean * rmean + 1e-9))
            if n < 1:
                continue

            u = rng.uniform(0.0, 1.0, size=n)          # position within the day
            off = rng.uniform(-1.0, 1.0, size=n)
            # interpolate the band between this day and the next so a lane's
            # centre moves smoothly across a day boundary
            d1 = min(d + 1, n_days - 1)
            c_u = centre[k, d] * (1 - u) + centre[k, d1] * u
            h_u = half[k, d] * (1 - u) + half[k, d1] * u
            t = c_u + off * h_u

            rr = rf * rng.uniform(*R_JITTER, size=n)
            day = d + u
            lane = np.full(n, rank_of[k], np.int32)
            emv = np.full(n, e)

            # base puffs face straight out of the plume; the runtime normal
            # and the eddy roll are added back at draw time
            ang0 = np.where(t >= 0, np.pi / 2, -np.pi / 2)
            sd = _sub_st(rng, day, t, rr, off, emv, lane, ang0,
                         HAZE_LEVELS if haze else LEVELS_DEEP,
                         day_per_px)
            dd, tt, rrr, oo, ee, ll, aa = sd
            outward = np.where(tt >= 0, np.pi / 2, -np.pi / 2)
            angoff = (aa - outward + np.pi) % (2 * np.pi) - np.pi
            # rank01 must be assigned across the FULL subdivided population, so
            # fading the tail thins every scale evenly rather than beheading
            # the children
            rank01 = rng.uniform(0.0, 1.0, size=len(dd))

            out["day"].append(dd.astype(np.float32))
            out["t"].append(tt.astype(np.float32))
            out["rfrac"].append(rrr.astype(np.float32))
            out["off"].append(oo.astype(np.float32))
            out["em"].append(ee.astype(np.float32))
            out["lane"].append(ll)
            out["rank01"].append(rank01.astype(np.float32))
            out["angoff"].append(angoff.astype(np.float32))
            per_day[d] += len(dd)

        if verbose and (d + 1) % 60 == 0:
            print(f"  day {d+1}/{n_days}  {per_day[:d+1].sum():,} puffs")

    field = {k: np.concatenate(v) for k, v in out.items()}
    field["lane"] = field["lane"].astype(np.int32)

    # sort by day so a window is a contiguous slice - the renderer can then
    # draw a sub-range instead of testing every puff in the year
    o = np.argsort(field["day"], kind="stable")
    field = {k: v[o] for k, v in field.items()}

    field["_meta"] = dict(
        n_days=n_days, n_lanes=n_lanes, window_days=WINDOW_DAYS,
        hw_ref=HW_REF, arc_px=arc_px, surplus=SURPLUS,
        names=[ys.names[k] for k in order],
        projects=[str(ys.project[k]) for k in order],
        routine=[bool(ys.routine[k]) for k in order],
        dates=ys.dates, per_day=per_day.tolist(),
    )
    field["_series"] = (ys, order, em, frac, centre, half)
    return field


if __name__ == "__main__":
    import json
    from pathlib import Path
    F = json.loads((Path(__file__).resolve().parent.parent
                    / "data" / "plume-frame-v1.json").read_text())
    f = build(F["arc_length_px"])
    m = f["_meta"]
    n = len(f["day"])
    print(f"\n{n:,} puffs over {m['n_days']} days  "
          f"({n / m['n_days']:.0f}/day, {n / m['n_days'] * WINDOW_DAYS:,.0f} per window)")
    print(f"rfrac: mean {f['rfrac'].mean():.3f}  -> {f['rfrac'].mean() * HW_REF:.1f}px at HW_REF")
    print(f"t range: {f['t'].min():+.2f} .. {f['t'].max():+.2f}")
    print(f"raw float32: {n * 8 * 4 / 1e6:.1f} MB   packed 12B: {n * 12 / 1e6:.1f} MB")
    import collections
    c = collections.Counter(f["lane"])
    print(f"busiest lane {c.most_common(1)[0][1]:,} puffs, quietest {min(c.values()):,}")
