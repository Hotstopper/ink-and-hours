"""Per-month perturbation of the traced plume frame.

The armature in data/plume-frame-v1.json is a single traced shape, so without
this every month renders the same silhouette and only the fill changes. This
module deforms the frame itself - axis, spine, envelope and eddies - so each
month is a different state of the same plume.

Two properties matter:

DETERMINISTIC   A month always produces the same perturbation, so re-renders
                are stable and monthly plates can be cached.

CORRELATED      The noise is an AR(1) walk across months in chronological
                order, not an independent draw per month. Consecutive months
                therefore drift rather than jump, which reads as the plume
                EVOLVING. Independent noise would flicker.

Amplitudes are bounded so the plume stays the same species of shape: the
throat, the overall gesture and the ink language are constant.
"""
import numpy as np

# Harmonics used to build the smooth fields along s. Low order only - high
# frequencies would ripple the silhouette instead of reshaping it.
HARMONICS = (1, 2, 3, 5)
HARM_AMP = (1.00, 0.62, 0.40, 0.24)

RHO = 0.62             # month-to-month correlation; 0 = flicker, 1 = frozen

# The walk is indexed from a FIXED epoch, not from whichever months happen to
# be loaded. Two consequences that both matter:
#   - a month always maps to the same shape, whatever else is rendered, so
#     adding a year does not reshuffle the months already built
#   - December -> January is just index+1, exactly like any other step, so the
#     year boundary carries no discontinuity
EPOCH_YEAR = 2018

# Amplitudes at strength 1.0
AXIS_PX = 16.0         # lateral wander of the flow axis
SPINE_T = 0.20         # the dense core slides across the section
ENV_SCALE = 0.22       # envelope breathes in and out
EDDY_PX = 18.0         # eddy centres drift
EDDY_RAD = 0.18
EDDY_SENSE = 0.30
CORE_T_SHIFT = 0.12    # where the spine sits across the section
LOBE_PHASE = 0.035     # billow lobes slide along the plume

# The plume is bolted to the funnel. Deformation must fade to nothing at s=1,
# or the attachment point wanders month to month and the smoke detaches from
# the chimney - which is exactly what happened before this existed.
ANCHOR_S = 0.20


def month_index(key):
    """Months since the epoch. 'YYYY-MM' -> int."""
    y, m = int(key[:4]), int(key[5:7])
    i = (y - EPOCH_YEAR) * 12 + (m - 1)
    if i < 0:
        raise ValueError(f"{key} precedes epoch {EPOCH_YEAR}-01")
    return i


def _ar1(rng, n_months, shape, rho=RHO):
    """A correlated walk over months: v[i] = rho*v[i-1] + sqrt(1-rho^2)*eps."""
    out = np.empty((n_months,) + shape)
    v = rng.normal(0, 1, shape)
    k = np.sqrt(1.0 - rho * rho)
    for i in range(n_months):
        v = rho * v + k * rng.normal(0, 1, shape)
        out[i] = v
    return out


def _anchor(s):
    """0 at the funnel, rising to 1 once the plume is clear of it."""
    u = np.clip((1.0 - s) / ANCHOR_S, 0, 1)
    return u * u * (3 - 2 * u)


def _field(coeffs, s):
    """Sum of low harmonics with the given (amplitude, phase) coefficients."""
    out = np.zeros_like(s)
    for j, (k, a) in enumerate(zip(HARMONICS, HARM_AMP)):
        out = out + a * coeffs[j, 0] * np.sin(2 * np.pi * k * s + coeffs[j, 1])
    m = np.abs(out).max()
    return out / m if m > 1e-9 else out


class MonthNoise:
    __slots__ = ("axis_off", "spine_off", "env_up", "env_lo",
                 "eddies", "core_t_shift", "lobe_phase")


def build(month_keys, s, eddies, strength=1.0, seed=20260823):
    """Return {month_key: MonthNoise} for months given in chronological order."""
    keys = list(month_keys)
    idx = {k: month_index(k) for k in keys}
    n = max(idx.values()) + 1          # always walk from the epoch
    rng = np.random.default_rng(seed)

    axis_c = _ar1(rng, n, (len(HARMONICS), 2))
    spine_c = _ar1(rng, n, (len(HARMONICS), 2))
    envu_c = _ar1(rng, n, (len(HARMONICS), 2))
    envl_c = _ar1(rng, n, (len(HARMONICS), 2))
    scal = _ar1(rng, n, (3,))
    edd = _ar1(rng, n, (len(eddies), 4))

    anc = _anchor(s)
    out = {}
    for key in keys:
        i = idx[key]
        m = MonthNoise()
        m.axis_off = _field(axis_c[i], s) * AXIS_PX * strength * anc
        m.spine_off = _field(spine_c[i], s) * SPINE_T * strength * anc
        m.env_up = 1.0 + _field(envu_c[i], s) * ENV_SCALE * strength * anc
        m.env_lo = 1.0 + _field(envl_c[i], s) * ENV_SCALE * strength * anc
        m.core_t_shift = float(np.tanh(scal[i, 0])) * CORE_T_SHIFT * strength
        m.lobe_phase = float(np.tanh(scal[i, 1])) * LOBE_PHASE * strength
        m.eddies = [
            (cx + float(np.tanh(edd[i, j, 0])) * EDDY_PX * strength,
             cy + float(np.tanh(edd[i, j, 1])) * EDDY_PX * strength,
             rad * (1.0 + float(np.tanh(edd[i, j, 2])) * EDDY_RAD * strength),
             sense * (1.0 + float(np.tanh(edd[i, j, 3])) * EDDY_SENSE * strength))
            for j, (cx, cy, rad, sense) in enumerate(eddies)
        ]
        out[key] = m
    return out


def describe(noise, keys):
    """Small report so the walk can be sanity-checked rather than assumed."""
    rows = []
    prev = None
    for k in keys:
        m = noise[k]
        drift = None if prev is None else float(
            np.abs(m.axis_off - prev.axis_off).mean())
        rows.append((k, float(np.abs(m.axis_off).max()),
                     float(np.abs(m.spine_off).max()),
                     float(m.env_up.min()), float(m.env_up.max()),
                     m.core_t_shift, drift))
        prev = m
    return rows
