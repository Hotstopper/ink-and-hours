"""Generate a synthetic Toggl detailed export.

Produces a CSV in exactly the format Toggl exports, so the rest of the
pipeline runs on it unchanged. Its purpose is to let the project be published
and reproduced without anyone's real time log.

The data is shaped to match the assumptions the renderer makes, because
plausible structure matters more than plausible-looking noise:

  - about 24 hours recorded per day, since the design deliberately does not
    use total daily time as a signal
  - roughly half of it routine (sleeping, eating, hygiene, transport), which
    is what forms the plume's grey body
  - the remaining projects drawn from the ten families palette.py knows about
  - one or two focus activities per month, so the two highlighted descriptions
    change from month to month the way real months do

Descriptions are invented. Project names are not, because palette.py keys its
colours off them.

    python scripts/make_synthetic_toggl.py
    python scripts/make_synthetic_toggl.py --year 2026 --out toggl-synthetic-2026.csv
"""
import argparse
import csv
import random
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MEMBER = "Synthetic User"
EMAIL = "synthetic@example.com"

# (project, description, typical hours, weekday-only)
ROUTINE = [
    ("Sleeping", "Sleeping", 7.6, False),
    ("Eating", "Breakfast", 0.45, False),
    ("Eating", "Lunch", 0.7, False),
    ("Eating", "Dinner", 0.95, False),
    ("Personal Hygiene", "Shower", 0.3, False),
    ("Personal Hygiene", "Morning Routine", 0.4, False),
    ("Personal Hygiene", "Night Routine", 0.35, False),
    ("Transport", "Commute", 0.8, True),
    ("Transport", "Walking", 0.35, False),
]

# The ten families palette.py colours, with invented descriptions.
FAMILIES = {
    "Studying":      ["Lecture Notes", "Problem Sets", "Revision", "Seminar Prep"],
    "Entertainment": ["Streaming", "Browsing", "Long Video", "Games"],
    "Social":        ["Catch-up", "Housemates", "Evening Out"],
    "Endeavours":    ["Side Project", "Writing", "Workshop"],
    "Productivity":  ["Inbox", "Planning", "Chores"],
    "Work":          ["Shift", "Client Work", "Standup"],
    "Reading":       ["Fiction", "Long Reads"],
    "School":        ["Class", "Coursework", "Society"],
    "Family":        ["Family Time", "Home Visit"],
    "Exercise":      ["Running", "Gym"],
}

# Roughly how much of the non-routine day each family takes, before the
# monthly focus is applied. Loosely mirrors a studying-heavy life.
FAMILY_WEIGHT = {
    "Studying": 0.26, "Entertainment": 0.24, "Social": 0.14, "Endeavours": 0.10,
    "Productivity": 0.08, "Work": 0.06, "Reading": 0.05, "School": 0.04,
    "Family": 0.02, "Exercise": 0.01,
}


def month_days(y, m):
    d, out = date(y, m, 1), []
    while d.month == m:
        out.append(d)
        d += timedelta(days=1)
    return out


def hhmmss(seconds):
    seconds = max(60, int(round(seconds)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}"


def build_day(rng, day, focus, lead):
    """One day as a list of (project, description, seconds), summing to ~24h."""
    weekend = day.weekday() >= 5
    plan = []
    for project, desc, hours, weekday_only in ROUTINE:
        if weekday_only and weekend:
            continue
        h = hours * rng.uniform(0.75, 1.25)
        if desc == "Sleeping" and weekend:
            h *= 1.12
        plan.append((project, desc, h * 3600))

    left = 24 * 3600 - sum(s for _, _, s in plan)
    left = max(left, 5 * 3600)

    weights = dict(FAMILY_WEIGHT)
    for fam, mult in focus.items():
        weights[fam] = weights.get(fam, 0.02) * mult
    if weekend:
        weights["Social"] *= 1.9
        weights["Studying"] *= 0.55
        weights["Work"] *= 0.4

    total_w = sum(weights.values())
    for fam, w in weights.items():
        share = (w / total_w) * rng.uniform(0.78, 1.22)
        fam_seconds = left * share
        if fam_seconds < 900:
            continue
        picks = FAMILIES[fam]
        if fam in lead:
            # A focused family concentrates on ONE description, which is what
            # gives a month a genuine leading activity. Spreading it evenly
            # capped the top share around 4% - far below a real month.
            main = lead[fam]
            plan.append((fam, main, fam_seconds * 0.78))
            rest = [d for d in picks if d != main]
            if rest:
                plan.append((fam, rng.choice(rest), fam_seconds * 0.22))
        else:
            n = 1 if len(picks) == 1 else rng.randint(1, min(2, len(picks)))
            for desc in rng.sample(picks, n):
                plan.append((fam, desc, fam_seconds / n))

    # normalise back to a full day, then split into believable sittings
    scale = (24 * 3600) / sum(s for _, _, s in plan)
    plan = [(p, d, s * scale) for p, d, s in plan]

    entries = []
    for project, desc, secs in plan:
        chunks = 1 if secs < 2.5 * 3600 or desc == "Sleeping" else rng.randint(2, 3)
        for _ in range(chunks):
            entries.append((project, desc, secs / chunks))
    rng.shuffle(entries)
    return entries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2026)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="toggl-synthetic-2026.csv")
    a = ap.parse_args()

    rng = random.Random(a.seed)
    # One or two families lifted each month, so the highlighted pair moves.
    focus_pool = list(FAMILIES)
    rows = []
    for m in range(1, 13):
        picks = rng.sample(focus_pool, 2)
        focus = {picks[0]: rng.uniform(2.2, 3.4), picks[1]: rng.uniform(1.4, 2.0)}
        lead = {f: rng.choice(FAMILIES[f]) for f in picks}
        for day in month_days(a.year, m):
            cursor = datetime(day.year, day.month, day.day, 0, 0, 0)
            for project, desc, secs in build_day(rng, day, focus, lead):
                stop = cursor + timedelta(seconds=secs)
                rows.append({
                    "Description": desc,
                    "Duration": hhmmss(secs),
                    "Member": MEMBER,
                    "Email": EMAIL,
                    "Project": project,
                    "Tags": "-",
                    "Start date": cursor.date().isoformat(),
                    "Start time": cursor.strftime("%H:%M:%S"),
                    "Stop date": stop.date().isoformat(),
                    "Stop time": stop.strftime("%H:%M:%S"),
                })
                cursor = stop

    out = ROOT / a.out
    with out.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), quoting=csv.QUOTE_ALL)
        w.writeheader()
        w.writerows(rows)

    hours = sum(
        int(r["Duration"].split(":")[0]) + int(r["Duration"].split(":")[1]) / 60
        for r in rows)
    print(f"wrote {out.name}")
    days = sum(len(month_days(a.year, m)) for m in range(1, 13))
    print(f"  {len(rows)} entries, {hours:.0f} hours over {days} days "
          f"({hours / days:.1f} h/day)")


if __name__ == "__main__":
    main()
