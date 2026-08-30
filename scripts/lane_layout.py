"""A stack order that holds for the whole year, so lanes never teleport.

The month renderer calls order_items() per month, and the stack it returns is
rebuilt from that month's aggregates. Measured on the synthetic year, 23-70% of
shared lane PAIRS invert between consecutive months. A 900ms crossfade hides
that completely - a dissolve does not have to correspond to anything. A
continuous window has no such cover: a description whose rank moves would slide
bodily across the plume while the data behind it barely changed.

So the order is computed ONCE, from year totals, and frozen. What varies per
day is a lane's WIDTH, from that day's smoothed hours. A description's centre
still drifts - its neighbours breathe - but it drifts smoothly and never
crosses anyone.

The other per-month quantity is top2, the two leading activities, which the
month renderer promotes to the two EDGES of the stack. That cannot survive a
sliding window either: leadership changes would teleport a lane from mid-stack
to the rim. Here every description keeps its lane and leadership is expressed
as a per-day EMPHASIS weight instead - the day's leaders get lighter and
harder wherever they happen to sit. Same meaning, continuous carrier.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DAILY = ROOT / "data" / "description-daily-2026.json"

# Re-smoothed over the whole year rather than within each month. The per-month
# file smooths inside a month, so every 1st of the month carries a step that a
# continuous window would read as a jolt.
SMOOTH_WINDOW = 7

OVERLAP = 3.1        # matches render_puff_plume.OVERLAP
MIN_HALF = 0.022
EMPHASIS_N = 2       # how many leaders are lifted per day
EMPHASIS_FLOOR = 0.045   # a leader is guaranteed at least this share of width


def _smooth(a, w):
    """Centred moving average, shrinking at the ends - matches builder."""
    n, half = len(a), w // 2
    out = np.empty(n)
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        out[i] = a[lo:hi].mean()
    return out


class YearSeries:
    """Every description's daily hours over one continuous year."""

    def __init__(self, data):
        months = data["months"]
        self.dates = [d for m in months for d in m["days"]]
        self.n_days = len(self.dates)

        raw = defaultdict(lambda: np.zeros(self.n_days))
        self.meta = {}
        off = 0
        for m in months:
            span = len(m["days"])
            for it in m["items"]:
                raw[it["description"]][off:off + span] = it["daily"]
                self.meta[it["description"]] = (it["project"], it["routine"])
            off += span

        self.names = sorted(raw)
        self.index = {n: i for i, n in enumerate(self.names)}
        self.project = np.array([self.meta[n][0] for n in self.names])
        self.routine = np.array([self.meta[n][1] for n in self.names])

        # (n_desc, n_days) seconds, smoothed across month boundaries
        self.daily = np.array([_smooth(raw[n], SMOOTH_WINDOW) for n in self.names])
        self.total = self.daily.sum(1)

    # -- stack order, frozen for the year -----------------------------------
    def order(self):
        """Description indices from t=+1 (lower edge) to t=-1 (upper edge).

            [flank B]  [ROUTINE BODY]  [flank A]

        The routine descriptions stay one contiguous mass in the middle, as in
        the month renderer - they are the atmospheric body everything else
        composites over. Projects keep their families contiguous and are dealt
        alternately to the two flanks so neither side dominates.
        """
        routine = [i for i in range(len(self.names)) if self.routine[i]]
        routine.sort(key=lambda i: -self.total[i])
        core = []
        for n, i in enumerate(routine):          # largest at the centre
            core.insert(0, i) if n % 2 else core.append(i)

        fams = defaultdict(list)
        for i in range(len(self.names)):
            if not self.routine[i]:
                fams[self.project[i]].append(i)
        groups = sorted(fams.values(), key=lambda g: -sum(self.total[i] for i in g))
        for g in groups:
            g.sort(key=lambda i: -self.total[i])

        a, b = [], []
        for n, g in enumerate(groups):           # deal alternately, keep contiguous
            (a if n % 2 else b).append(g)
        flat = lambda gs: [i for g in gs for i in g]
        return flat(reversed(b)) + core + flat(a)

    # -- per-day width -------------------------------------------------------
    def emphasis(self, order):
        """(n_desc, n_days) in [0,1]: how much each description leads that day.

        Continuous by construction - it is a softmax-ish share among the day's
        non-routine descriptions, so leadership changes fade instead of
        switching. This replaces the month renderer's discrete top2.
        """
        d = self.daily.copy()
        d[self.routine] = 0.0
        em = np.zeros_like(d)
        for j in range(self.n_days):
            col = d[:, j]
            if col.max() <= 0:
                continue
            k = min(EMPHASIS_N, (col > 0).sum())
            lead = np.argsort(col)[-k:]
            # weight by how far each leader stands above the k-th value
            cut = col[lead].min()
            w = np.clip(col[lead] - cut * 0.5, 0, None)
            if w.sum() > 0:
                em[lead, j] = w / w.max()
        # smooth along time so a change of leader is a fade, not a switch
        for i in range(em.shape[0]):
            if em[i].any():
                em[i] = _smooth(em[i], 9)
        return em

    def fractions(self, order, em):
        """(n_desc, n_days) share of the section, after the emphasis floor."""
        w = self.daily.copy()
        floor = EMPHASIS_FLOOR * w.sum(0, keepdims=True)
        w = np.maximum(w, em * floor)
        return w / np.maximum(w.sum(0, keepdims=True), 1e-9)

    def bands(self, order, frac):
        """centre and half-width in t for every description, every day.

        Same construction as render_puff_plume.build_lanes, but the stacking
        order is the frozen one and the arrays are per-day rather than per-s.
        """
        n_desc, n_days = frac.shape
        centre = np.zeros((n_desc, n_days))
        half = np.zeros((n_desc, n_days))
        cum = np.zeros(n_days)
        for k in order:
            lo = cum.copy()
            cum = cum + frac[k]
            c = 1.0 - (lo + cum)
            h = np.maximum(frac[k] * OVERLAP, MIN_HALF)
            # keep the band inside the envelope; clipped samples pile up on the
            # boundary into a hairline tracing the plume edge
            h = np.minimum(h, 1.0 - np.abs(np.clip(c, -1, 1)) * 0.35)
            centre[k] = np.clip(c, -1.0, 1.0)
            half[k] = h
        return centre, half


def load():
    return YearSeries(json.loads(DAILY.read_text(encoding="utf-8")))


def build():
    """Everything the puff field needs, in one object."""
    ys = load()
    order = ys.order()
    em = ys.emphasis(order)
    frac = ys.fractions(order, em)
    centre, half = ys.bands(order, frac)
    return ys, order, em, frac, centre, half


if __name__ == "__main__":
    ys, order, em, frac, centre, half = build()
    print(f"{len(ys.names)} descriptions over {ys.n_days} days")
    print(f"routine: {ys.routine.sum()}  projects: {len(set(ys.project))}")
    print("\nstack order, lower edge (t=+1) -> upper edge (t=-1):")
    for rank, k in enumerate(order):
        tag = "body" if ys.routine[k] else ys.project[k]
        print(f"  {rank:2d}  t={centre[k].mean():+.3f}  {ys.names[k]:<18s} {tag}")
    drift = np.abs(np.diff(centre, axis=1)).max()
    print(f"\nlargest one-day centre move: {drift:.4f} t-units "
          f"({drift * 100:.2f}% of the section) - no lane ever crosses another")
