"""Stage 2: curvilinear stream partition - descriptions stacked across the
plume's cross-section, in flat colours.

Deliberately ugly. The only question this stage answers is whether the data
partition is HONEST: does every description own a lane, does lane thickness
track that description's smoothed daily hours, and does the stack fill the
traced envelope. Ink texture comes later and would only hide errors here.

Coordinates: (s, t) from data/plume-frame-v1.json.
  s = 1 chimney / last day of month  ->  s = 0 tail / first day
  t = -1 upper envelope edge  ->  +1 lower envelope edge
The stack is re-centred on the meandering spine so the dense core follows it.
"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import palette

ROOT = Path(__file__).resolve().parent.parent
FRAME = json.loads((ROOT / "data" / "plume-frame-v1.json").read_text())
DATA = json.loads((ROOT / "data" / "description-daily-2026.json").read_text())
OUT = ROOT / "references" / "stream-partition-v1"
OUT.mkdir(exist_ok=True)

PAPER = (238, 228, 212)
MIN_FRAC = 0.0008          # a lane thinner than this is not renderable
HIGHLIGHT_FLOOR = 0.012    # highlights keep a minimum cross-section so share
                           # controls thickness rather than truncating the path


def frame():
    axis = np.array(FRAME["axis"])
    an = np.array(FRAME["axis_normal"])
    env = np.array(FRAME["envelope_half"])
    mea = np.array(FRAME["meander"])
    s = np.array(FRAME["s"])
    # spine offset expressed in t units, so the stack can be re-centred on it
    half = np.where(mea >= 0, env[:, 1], env[:, 0])
    tc = np.clip(mea / np.maximum(half, 1e-6), -0.85, 0.85)
    return axis, an, env, tc, s


def to_xy(axis, an, env, tc, t):
    """(s, t) -> pixel. t is shifted toward the spine, vanishing at the edges."""
    t = t + tc * (1.0 - t*t)
    t = np.clip(t, -1.0, 1.0)
    hw = np.where(t >= 0, env[:, 1], env[:, 0])
    d = t * hw
    return np.stack([axis[:, 0] + an[:, 0]*d, axis[:, 1] + an[:, 1]*d], 1)


def lane_weights(month, s):
    """Per-sample weight of every description, from its smoothed daily hours."""
    days = len(month["days"])
    idx = s * (days - 1)                          # s=1 (chimney) -> last day
    lo = np.clip(np.floor(idx).astype(int), 0, days-1)
    hi = np.clip(lo + 1, 0, days-1)
    f = idx - lo
    W = []
    for it in month["items"]:
        d = np.asarray(it["daily_smooth"], float)
        W.append(d[lo]*(1-f) + d[hi]*f)
    return np.array(W)                            # (n_desc, n_samples)


def order_items(month):
    """Stack order from the lower edge (t=+1) to the upper edge (t=-1).

    The two highlights go to OPPOSITE edges for maximum differentiation:
    top-1 on the lower edge, which is the dense dark spine of the reference and
    so reads hardest; top-2 on the upper edge, which is soft and porous. The
    routine projects (Sleeping / Transport / Eating / Personal Hygiene) stay a
    single contiguous blue-grey mass in the middle - the atmospheric body -
    with the remaining projects split into two bands flanking it.

        [top-1] [rest A] [ROUTINE BODY] [rest B] [top-2]
    """
    items, top2 = month["items"], month["top2"]
    hi = [next(i for i, it in enumerate(items) if it["description"] == n) for n in top2]

    # Background body: largest description at the core, the rest paired outward.
    routine = sorted((i for i, it in enumerate(items) if it["routine"]),
                     key=lambda i: -items[i]["seconds"])
    core = []
    for n, i in enumerate(routine):
        core.insert(0, i) if n % 2 else core.append(i)

    # Remaining projects stay whole: one contiguous run per family.
    fams = defaultdict(list)
    for i, it in enumerate(items):
        if not it["routine"] and i not in hi:
            fams[it["project"]].append(i)
    groups = sorted(fams.values(), key=lambda g: -sum(items[i]["seconds"] for i in g))
    for g in groups:
        g.sort(key=lambda i: -items[i]["seconds"])

    a, b, wa, wb = [], [], 0, 0                   # greedily balance the two bands
    for g in groups:
        w = sum(items[i]["seconds"] for i in g)
        if wa <= wb:
            a += g; wa += w
        else:
            b += g; wb += w
    return [hi[0]] + a + core + b[::-1] + [hi[1]]


def colour(it, top2):
    return palette.for_item(it, top2)


def render(month, path, label):
    axis, an, env, tc, s = frame()
    W_img, H_img = FRAME["image_size"]
    bx0, by0, bx1, by1 = FRAME["bbox"]
    items, top2 = month["items"], month["top2"]

    Wt = lane_weights(month, s)
    for name in top2:                             # keep highlights continuous
        k = next(i for i, it in enumerate(items) if it["description"] == name)
        Wt[k] = np.maximum(Wt[k], HIGHLIGHT_FLOOR * Wt.sum(0))
    tot = Wt.sum(0)
    tot[tot <= 0] = 1.0
    frac = Wt / tot                                # each column sums to 1

    order = order_items(month)
    im = Image.new("RGB", (W_img, H_img), PAPER)
    d = ImageDraw.Draw(im)

    cum = np.zeros_like(s)
    drawn = 0
    for k in order:
        lo = cum.copy()
        cum = cum + frac[k]
        if frac[k].max() < MIN_FRAC:
            continue
        a = to_xy(axis, an, env, tc, 1.0 - 2.0*lo)     # cum 0 -> t=+1 (lower)
        b = to_xy(axis, an, env, tc, 1.0 - 2.0*cum)
        d.polygon([tuple(p) for p in a] + [tuple(p) for p in b[::-1]],
                  fill=colour(items[k], top2))
        drawn += 1

    crop = im.crop((bx0-40, by0-40, bx1+40, by1+40))
    crop.save(path)
    print(f"{label}: {len(items)} descriptions, {drawn} lanes drawn, "
          f"routine {month['routine_share']*100:.1f}%, top2 {top2}")
    return crop


def main():
    months = {m["month"]: m for m in DATA["months"]}
    want = sys.argv[1:] or ["2026-03", "2026-04"]
    outs = []
    for key in want:
        m = months[key]
        outs.append((key, render(m, OUT / f"partition-{key}.png", key)))

    goal = Image.open(ROOT / "references" / "plume-full-v1" / "12-goal-fullplume.png")
    panels = [("GOAL", goal)] + [(f"{k}  stream partition", im) for k, im in outs]
    sc = 0.46
    ims = [(t, i.resize((int(i.width*sc), int(i.height*sc)), Image.LANCZOS))
           for t, i in panels]
    w = 32 + sum(i.width for _, i in ims) + 14*(len(ims)-1)
    h = 32 + 22 + max(i.height for _, i in ims)
    sh = Image.new("RGB", (w, h), (26, 26, 28))
    dd = ImageDraw.Draw(sh); x = 16
    for t, i in ims:
        sh.paste(i, (x, 38)); dd.text((x, 21), t, fill=(230, 230, 230)); x += i.width + 14
    sh.save(OUT / "50-partition-compare.png")
    print("wrote", (OUT / "50-partition-compare.png").relative_to(ROOT))


if __name__ == "__main__":
    main()
