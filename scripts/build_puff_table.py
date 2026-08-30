"""Pack the year's puff field into something a GPU can draw.

Output is a flat interleaved vertex buffer plus a small manifest. The browser
uploads the buffer once and never touches it again: scrolling changes a single
uniform (which day sits at the chimney) and the vertex shader re-places every
puff from that. No per-frame CPU work, no crossfades, no re-upload.

    data/puff-table-v1.bin   12 bytes per puff, sorted by day
    data/puff-table-v1.js    window params, frame lookup, lane colours

PRIVACY. The .js is what every visitor downloads, so it carries no activity
names, no shares and no hours - only a colour per lane and the flags the
shader needs. A lane is an anonymous index. This matches the rule the month
manifest already follows: hiding the legend on screen does nothing if the same
text ships over the network.
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import lane_layout
import palette
import puff_field as PF
import puff_window as PW
import render_puff_plume as R
import plume_noise as PN
import render_ink_plume as RIP
from render_ink_plume import EDDIES
from render_stream_partition import frame

BIN = ROOT / "data" / "puff-table-v1.bin"
JS = ROOT / "data" / "puff-table-v1.js"
CACHE = ROOT / "data" / "puff-field-v1.npz"

STRIDE = 12

# quantisation scales, mirrored in the shader
Q_DAY = 160.0        # 1/160 day ~ 9 minutes
Q_T = 6000.0         # +-5.4
Q_RFRAC = 16000.0    # 0 .. 4.09
Q_OFF = 90.0         # +-1.41

MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July",
               "August", "September", "October", "November", "December"]


def pack(field):
    n = len(field["day"])
    buf = bytearray(n * STRIDE)
    day = np.clip(field["day"] * Q_DAY, 0, 65535).astype("<u2")
    t = np.clip(field["t"] * Q_T, -32768, 32767).astype("<i2")
    rf = np.clip(field["rfrac"] * Q_RFRAC, 0, 65535).astype("<u2")
    off = np.clip(field["off"] * Q_OFF + 128, 0, 255).astype("u1")
    em = np.clip(field["em"] * 255, 0, 255).astype("u1")
    lane = np.clip(field["lane"], 0, 255).astype("u1")
    ang = np.clip(field["angoff"] / np.pi * 127 + 128, 0, 255).astype("u1")
    rank = np.clip(field["rank01"] * 255, 0, 255).astype("u1")

    a = np.frombuffer(buf, dtype="u1").reshape(n, STRIDE).copy()
    a[:, 0:2] = day.view("u1").reshape(n, 2)
    a[:, 2:4] = t.view("u1").reshape(n, 2)
    a[:, 4:6] = rf.view("u1").reshape(n, 2)
    a[:, 6] = off
    a[:, 7] = em
    a[:, 8] = lane
    a[:, 9] = ang
    a[:, 10] = rank
    a[:, 11] = 0
    return a.tobytes()


def day_index(field, n_days):
    """Start offset and count per whole day, so a window is a sub-range."""
    d = np.floor(field["day"]).astype(int)
    d = np.clip(d, 0, n_days - 1)
    counts = np.bincount(d, minlength=n_days)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    return starts.tolist(), counts.tolist()


# 2026-01 is this many months past plume_noise's epoch. The walk has to be
# replayed from the epoch, not from the first month rendered, or the shapes
# stop matching the committed plates.
FIRST_IDX = PN.month_index("2026-01")
# 12 months of 2026, plus a long tail. The page advances this index while
# idle so the plume keeps reshaping, and it consumes indices far faster than
# the calendar does - at the default idle rate a whole month-step goes by every
# twenty seconds or so. The coefficients are ~67 floats each, so carrying five
# years of them costs a few tens of KB and saves the walk from clamping.
N_IDX = 60


def noise_coeffs(n_eddies):
    """Replay plume_noise's draws and hand out the slice covering 2026.

    Order matters: _ar1 consumes the shared RNG, so the arrays must be drawn in
    exactly the sequence plume_noise.build uses or every coefficient shifts.
    """
    n = FIRST_IDX + N_IDX
    rng = np.random.default_rng(20260823)
    axis_c = PN._ar1(rng, n, (len(PN.HARMONICS), 2))
    spine_c = PN._ar1(rng, n, (len(PN.HARMONICS), 2))
    envu_c = PN._ar1(rng, n, (len(PN.HARMONICS), 2))
    envl_c = PN._ar1(rng, n, (len(PN.HARMONICS), 2))
    scal = PN._ar1(rng, n, (3,))
    edd = PN._ar1(rng, n, (n_eddies, 4))

    sl = slice(FIRST_IDX, FIRST_IDX + N_IDX)
    r = lambda a: [round(float(v), 5) for v in np.asarray(a).ravel()]
    return {
        "first_index": FIRST_IDX, "n": N_IDX,
        "harmonics": list(PN.HARMONICS), "harm_amp": list(PN.HARM_AMP),
        "anchor_s": PN.ANCHOR_S,
        "axis": r(axis_c[sl]), "spine": r(spine_c[sl]),
        "env_up": r(envu_c[sl]), "env_lo": r(envl_c[sl]),
        "scal": r(scal[sl]), "eddy": r(edd[sl]),
        "amp": {"axis_px": PN.AXIS_PX, "spine_t": PN.SPINE_T,
                "env_scale": PN.ENV_SCALE, "eddy_px": PN.EDDY_PX,
                "eddy_rad": PN.EDDY_RAD, "eddy_sense": PN.EDDY_SENSE,
                "core_t_shift": PN.CORE_T_SHIFT, "lobe_phase": PN.LOBE_PHASE},
    }


def main():
    if not CACHE.exists():
        print("building field (no cache)...")
        f = PF.build(R.FRAME["arc_length_px"])
        meta = f.pop("_meta"); f.pop("_series", None)
        np.savez_compressed(CACHE, _meta=np.array(meta, object), **f)
        f["_meta"] = meta
    else:
        z = np.load(CACHE, allow_pickle=True)
        f = {k: z[k] for k in z.files if not k.startswith("_")}
        f["_meta"] = z["_meta"].item()
    meta = f["_meta"]
    n = len(f["day"])

    BIN.write_bytes(pack(f))
    starts, counts = day_index(f, meta["n_days"])

    # --- frame lookup, resampled onto a power-of-two texture ---------------
    # The RAW traced envelope ships, not the lobed one. add_lobes_e places its
    # billow bulges AT the eddy centres, and the eddies drift; baking the lobes
    # here would pin the bulges to where the eddies used to be, so the page
    # recomputes them each frame from the current eddy positions.
    axis, an, env, tc, sg = frame()
    N = 512
    u = np.linspace(0.0, 1.0, N)
    cols = [np.interp(u, sg, axis[:, 0]), np.interp(u, sg, axis[:, 1]),
            np.interp(u, sg, an[:, 0]), np.interp(u, sg, an[:, 1]),
            np.interp(u, sg, env[:, 0]), np.interp(u, sg, env[:, 1]),
            np.interp(u, sg, tc)]
    frame_tex = np.stack(cols, 1).astype(np.float32)

    # --- lane colours: indices only, never names --------------------------
    ys, order, *_ = lane_layout.build()
    lanes = []
    for rank, k in enumerate(order):
        nm, proj, routine = ys.names[k], str(ys.project[k]), bool(ys.routine[k])
        if routine:
            base = palette.background(nm)
            hi = base
        else:
            base = palette.muted(proj)
            hi = palette.bright(proj, 0.0)
        lanes.append({"base": list(map(int, base)), "hi": list(map(int, hi)),
                      "routine": routine})

    bx0, by0, bx1, by1 = R.FRAME["bbox"]
    ox, oy = bx0 - R.MARGIN, by0 - R.MARGIN
    plate = [bx1 + R.MARGIN - ox, by1 + R.MARGIN - oy]
    chim = [R.FRAME["chimney"][0] - ox, R.FRAME["chimney"][1] - oy]

    # month boundaries, so the page can still label what is at the chimney
    dates = meta["dates"]
    months = []
    for i, ds in enumerate(dates):
        y, m, _ = ds.split("-")
        if not months or months[-1]["key"] != f"{y}-{m}":
            months.append({"key": f"{y}-{m}", "day": i,
                           "label": f"{MONTH_NAMES[int(m)-1]} {y}"})

    man = {
        "version": "puff-table-v1",
        "count": n,
        "stride": STRIDE,
        "bin": "puff-table-v1.bin",
        "n_days": meta["n_days"],
        "n_lanes": meta["n_lanes"],
        "window_days": meta["window_days"],
        "day_start": starts,
        "day_count": counts,
        "quant": {"day": Q_DAY, "t": Q_T, "rfrac": Q_RFRAC, "off": Q_OFF},
        "origin": [ox, oy],
        "plate_size": plate,
        "chimney_in_plate": chim,
        "arc_px": meta["arc_px"],
        "hw_ref": meta["hw_ref"],
        "surplus": meta["surplus"],
        "r_scale": PW.R_SCALE,
        "frame_n": N,
        "frame": [round(float(v), 4) for v in frame_tex.ravel()],
        "eddies": [[float(c) for c in e] for e in EDDIES],
        "lobes": {"up": RIP.LOBE_UP, "lo": RIP.LOBE_LO, "w": RIP.LOBE_W,
                  "sub": list(RIP.SUBLOBE)},
        # The AR(1) walk from plume_noise, shipped as coefficients so the page
        # can evaluate it at a FRACTIONAL index. plume_noise keys the walk to
        # an absolute month index from a fixed epoch, which is what made a
        # month always render the same shape and December->January an ordinary
        # step. Sampling it continuously turns 12 discrete silhouettes into one
        # that evolves as the window slides - the same deformation, no longer
        # quantised to the calendar.
        "noise": noise_coeffs(len(EDDIES)),
        "lanes": lanes,
        "paper": list(map(int, R.PAPER.astype(int))),
        "months": months,
        # solved once, not per frame - the stack order is frozen for the year
        # so the occlusion these correct for barely moves (see preview output)
        "group_gain": {"bg": 2.40, "fam": 0.77, "hi": 0.18},
        "ink_gain": R.INK_GAIN,
        "blur": R.BLUR,          # gaussian sigma, in SUPERSAMPLED px
        "haze_blur": R.HAZE_BLUR,
        "levels": R.LEVELS,
        "alpha_floor": R.ALPHA_FLOOR,
        "feather": R.FEATHER,
        "consts": {
            "TAPER_S": PW.TAPER_S, "MERGE_S0": PW.MERGE_S0,
            "MERGE_POW": PW.MERGE_POW, "MERGE_RADIUS": PW.MERGE_RADIUS,
            "SOURCE_INK": PW.SOURCE_INK, "SOURCE_DENSITY": list(PW.SOURCE_DENSITY),
            "CORE_T": PW.CORE_T, "CORE_SIGMA": PW.CORE_SIGMA,
            "CORE_FLOOR": PW.CORE_FLOOR, "R_MIN_PX": PW.R_MIN_PX,
            "SWIRL": R.SWIRL, "SOURCE_CALM_PX": PW.SOURCE_CALM_PX,
            "RIM_BAND": list(R.RIM_BAND), "RIM_ARC": R.RIM_ARC,
            "RIM_GAIN": R.RIM_GAIN, "RIM_BREAK": R.RIM_BREAK,
            "BODY_FALLOFF": R.BODY_FALLOFF, "BODY_GAIN": R.BODY_GAIN,
            "WOBBLE_HARMONICS": list(R.WOBBLE_HARMONICS),
            "WOBBLE_AMP": list(R.WOBBLE_AMP),
            "HAZE_RIM": R.HAZE_RIM, "HAZE_BREAK": R.HAZE_BREAK,
            "HIGHLIGHT_RIM": R.HIGHLIGHT_RIM, "HIGHLIGHT_BREAK": R.HIGHLIGHT_BREAK,
        },
    }
    JS.write_text("window.PUFF_TABLE=" + json.dumps(man) + ";\n", encoding="utf-8")

    print(f"{n:,} puffs -> {BIN.relative_to(ROOT)}  ({BIN.stat().st_size/1e6:.1f} MB)")
    print(f"manifest    -> {JS.relative_to(ROOT)}  ({JS.stat().st_size/1e3:.0f} KB)")
    print(f"plate {plate}, chimney at {chim}, {meta['n_lanes']} lanes")
    print(f"busiest day {max(counts):,} puffs, window ~{sum(counts[:30]):,}")
    print("manifest carries NO activity names, shares or hours")


if __name__ == "__main__":
    main()
