"""Render one RGBA smoke plate per calendar month, plus a manifest.

The plates are static by design: the scroll supplies motion, the smoke does
not animate. Each plate is deterministic, so re-running this reproduces the
same images and the plates can be cached.

The manifest carries everything the page needs to place a plate correctly -
crucially the chimney's position INSIDE the plate, so the page can pin the
plume to the locomotive's funnel at any viewport size.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import palette
import render_puff_plume as R

OUT_DIR = ROOT / "assets" / "smoke-plates-v1"
MANIFEST = ROOT / "data" / "smoke-plates-v1.json"
# Also emitted as .js so the page can load it with a <script> tag. Over
# file:// a fetch of .json is blocked (opaque origin, no CORS possible) but a
# script tag is not - which is why the other data files in this project use
# the same window.X = ... convention.
MANIFEST_JS = ROOT / "data" / "smoke-plates-v1.js"

# Measured off the reference painting: plume width / train width.
PLUME_TO_TRAIN = 0.62
# Funnel tip within assets/train-complete-v1.png (2172 x 724).
FUNNEL_IN_TRAIN = [2035 / 2172, 281 / 724]

MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July",
               "August", "September", "October", "November", "December"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--highlight", default="pastel", choices=list(R.HIGHLIGHT_MODES))
    ap.add_argument("--seed", type=int, default=41)
    ap.add_argument("--ship-detail", action="store_true",
                    help="include descriptions, shares and hours in the .js the "
                         "browser downloads (needed only if LEGEND_DETAIL is on)")
    ap.add_argument("months", nargs="*")
    a = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    months = {m["month"]: m for m in R.DATA["months"]}
    keys = a.months or sorted(months)

    bx0, by0, bx1, by1 = R.FRAME["bbox"]
    ox, oy = bx0 - R.MARGIN, by0 - R.MARGIN
    plate_w = bx1 + R.MARGIN - ox
    plate_h = by1 + R.MARGIN - oy
    chim = [R.FRAME["chimney"][0] - ox, R.FRAME["chimney"][1] - oy]

    # The manifest always describes EVERY month, even when only some are
    # re-rendered - otherwise building one month silently drops the rest from
    # the page. Rendering is the expensive part; the metadata is not.
    entries = []
    for key in sorted(months):
        mo = months[key]
        rel = f"smoke-plates-v1/smoke-{key}.png"
        if key in keys:
            im = R.render(mo, False, a.seed, hl=a.highlight)
            im.plate.save(OUT_DIR / f"smoke-{key}.png")
        elif not (OUT_DIR / f"smoke-{key}.png").exists():
            print(f"  {key}: no plate on disk and not requested - skipping")
            continue

        top = []
        for name in mo["top2"]:
            it = next(i for i in mo["items"] if i["description"] == name)
            col = palette.bright(it["project"], R.HIGHLIGHT_MODES[a.highlight]["lift"])
            top.append({
                "description": name,
                "project": it["project"],
                "share": round(it["share"], 5),
                "hours": round(it["seconds"] / 3600, 1),
                "colour": "#%02x%02x%02x" % col,
            })
        y, m = int(key[:4]), int(key[5:])
        entries.append({
            "month": key,
            "label": f"{MONTH_NAMES[m-1]} {y}",
            "plate": rel,
            "hours": round(mo["total_seconds"] / 3600, 1),
            "descriptions": mo["descriptions"],
            "routine_share": round(mo["routine_share"], 4),
            "top2": top,
        })

    payload = {
        "version": "smoke-plates-v1",
        "highlight_mode": a.highlight,
        "plate_size": [plate_w, plate_h],
        "chimney_in_plate": chim,
        "plume_to_train": PLUME_TO_TRAIN,
        "funnel_in_train": FUNNEL_IN_TRAIN,
        "background_ink": palette.BACKGROUND_INK,
        "months": entries,
    }
    # The .json keeps everything, for local tooling. The .js is what every
    # visitor downloads, so by default it carries only what the page draws:
    # where to put each plate, and the month label. Descriptions, shares,
    # hours and activity counts are private and stay out of it - hiding the
    # legend on screen does nothing if the same text ships over the network.
    MANIFEST.write_text(json.dumps(payload, indent=1), encoding="utf-8")

    public = {k: v for k, v in payload.items() if k != "months"}
    public["months"] = [
        ({k: v for k, v in e.items() if k in ("label", "plate")}
         if not a.ship_detail else e)
        for e in payload["months"]
    ]
    MANIFEST_JS.write_text(
        "window.SMOKE_PLATES=" + json.dumps(public) + ";" + chr(10),
        encoding="utf-8")

    print(f"\nplate {plate_w}x{plate_h}, chimney at {chim}")
    print(f"wrote {len(entries)} plates -> {OUT_DIR.relative_to(ROOT)}")
    print(f"wrote {MANIFEST.relative_to(ROOT)}")
    print(f"wrote {MANIFEST_JS.relative_to(ROOT)}"
          f"  ({'full detail' if a.ship_detail else 'labels only - no descriptions'})")


if __name__ == "__main__":
    main()
