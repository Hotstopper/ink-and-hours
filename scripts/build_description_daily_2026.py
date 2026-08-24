"""Per-description DAILY series for each calendar month.

Stage 2 needs, for every Toggl Description active in a month, how much time it
held on each day of that month - that is what gives a strand its varying local
thickness along the plume. The existing calendar-month file only carries totals.

Timers are attributed wholly to their START date, matching the existing
builders. Timezones are deliberately not corrected (see handoff section 5).
"""
import argparse
import csv, json
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "description-daily-2026.json"

ROUTINE = {"Sleeping", "Transport", "Eating", "Personal Hygiene"}
SMOOTH_WINDOW = 7


def dur(s):
    h, m, sec = (int(x) for x in s.split(":"))
    return h*3600 + m*60 + sec


def month_days(y, m):
    d, out = date(y, m, 1), []
    while d.month == m:
        out.append(d)
        d += timedelta(days=1)
    return out


def smooth(series, w):
    n, half, out = len(series), w // 2, []
    for i in range(n):
        lo, hi = max(0, i-half), min(n, i+half+1)
        out.append(sum(series[lo:hi]) / (hi-lo))
    return out


def find_csv(explicit=None):
    """Locate the Toggl export.

    The filename used to be hardcoded, which silently ignored any other export
    dropped into the project. Now: use --csv if given, else the single CSV in
    the project root. More than one is an error rather than a guess, because
    quietly merging a real export with a synthetic one would be worse than
    stopping.
    """
    if explicit:
        return Path(explicit) if Path(explicit).is_absolute() else ROOT / explicit
    found = sorted(ROOT.glob("*.csv"))
    if not found:
        raise SystemExit(f"no .csv found in {ROOT}")
    if len(found) > 1:
        names = chr(10).join("  " + f.name for f in found)
        raise SystemExit("several CSVs present; pass --csv to choose:"
                         + chr(10) + names)
    return found[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="Toggl detailed export (default: the only one present)")
    a = ap.parse_args()
    src = find_csv(a.csv)
    print(f"reading {src.name}")
    rows = list(csv.DictReader(src.open(encoding="utf-8-sig")))
    # month -> description -> {project, daily{date: seconds}}
    acc = defaultdict(lambda: defaultdict(lambda: {"project": None, "daily": defaultdict(int)}))
    for r in rows:
        d = date.fromisoformat(r["Start date"])
        key = f"{d.year:04d}-{d.month:02d}"
        desc = (r["Description"] or "").strip() or "(no description)"
        e = acc[key][desc]
        e["project"] = (r["Project"] or "").strip() or "(no project)"
        e["daily"][d.isoformat()] += dur(r["Duration"])

    months = []
    for key in sorted(acc):
        y, m = int(key[:4]), int(key[5:])
        days = [d.isoformat() for d in month_days(y, m)]
        descs = acc[key]
        total = sum(sum(e["daily"].values()) for e in descs.values())
        items = []
        for name, e in descs.items():
            secs = sum(e["daily"].values())
            series = [e["daily"].get(d, 0) for d in days]
            items.append({
                "description": name,
                "project": e["project"],
                "routine": e["project"] in ROUTINE,
                "seconds": secs,
                "share": secs / total,
                "daily": series,
                "daily_smooth": [round(v, 1) for v in smooth(series, SMOOTH_WINDOW)],
            })
        items.sort(key=lambda x: -x["seconds"])
        nonroutine = [i for i in items if not i["routine"]]
        months.append({
            "month": key, "days": days, "total_seconds": total,
            "descriptions": len(items),
            "routine_share": sum(i["share"] for i in items if i["routine"]),
            "top2": [i["description"] for i in nonroutine[:2]],
            "items": items,
        })

    OUT.write_text(json.dumps({
        "version": "description-daily-2026",
        "note": "timers attributed to start date; no timezone correction",
        "routine_projects": sorted(ROUTINE),
        "smooth_window": SMOOTH_WINDOW,
        "months": months,
    }), encoding="utf-8")

    print(f"{'month':8s} {'descs':>5s} {'routine':>8s} {'hours':>8s}  top two")
    for mo in months:
        t2 = mo["top2"]
        pct = {i["description"]: i["share"] for i in mo["items"]}
        print(f"{mo['month']:8s} {mo['descriptions']:5d} {mo['routine_share']*100:7.1f}% "
              f"{mo['total_seconds']/3600:8.1f}  "
              + ", ".join(f"{d} {pct[d]*100:.1f}%" for d in t2))
    print("wrote", OUT.relative_to(ROOT), f"({OUT.stat().st_size//1024} KB)")


if __name__ == "__main__":
    main()
