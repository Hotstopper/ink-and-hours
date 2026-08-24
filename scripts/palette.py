"""Shared pigment palette for the smoke renderers.

Rules (handoff section 7, refined with the user):
  - The four BACKGROUND projects share one blue-grey ink family and form the
    atmospheric body. Slight value variation per description only.
  - Every other project family has ONE muted colour, identical for all of its
    descriptions, so a family reads as a family.
  - Only the month's two highlighted descriptions get saturated colour, drawn
    from their OWN project family - never a fixed rank colour.
"""
import hashlib

BACKGROUND_PROJECTS = ("Sleeping", "Transport", "Eating", "Personal Hygiene")

# ---------------------------------------------------------------------------
# Two schemes. Switch with SCHEME; nothing else needs to change.
#
#   "handtuned"  the original ten colours, hand-picked. Hues are scattered
#                across the whole wheel with no system, and saturation runs
#                25-53%, so families vary in how loud they are.
#
#   "three-band" generated in CIE LCh at constant lightness and chroma, so
#                every family is equally present and only hue differs. Hues
#                are grouped into three semantic bands:
#                   WARM  people and rest       Social, Entertainment, Family
#                   MID   self-directed growth  Exercise, Endeavours,
#                                               Reading, Productivity
#                   COOL  obligation            Studying, School, Work
#                The background also moves off 213deg, where it sat inside
#                the cool band and muddied the obligation families, to a
#                near-neutral grey.
#
# Muted chroma is C*=21 (was 11). At 11 only the two highlights carried any
# information; the other families were nearly grey. Raising it lets a viewer
# read the whole month. Above ~26 the families start competing with the
# highlights and blue-grey stops being dominant.
#
# Chroma is deliberately NOT reduced to the painting's own ink levels
# (measured: plume C* ~3-10, train livery ~21). The highlights are meant to
# be prominent, and prominence here is carried by saturation as well as by
# HIGHLIGHT_EMPHASIS and the hardened rims in render_puff_plume.py.
# ---------------------------------------------------------------------------
SCHEME = "three-band"

_MUTED = {
    "handtuned": {
        "Entertainment": "#816e75", "Studying": "#687985", "Social": "#8a706c",
        "Endeavours": "#747c69", "Productivity": "#607a75", "Work": "#7e6b5e",
        "Reading": "#716b7e", "School": "#6d7582", "Family": "#856c73",
        "Exercise": "#8b7958",
    },
    "three-band": {
        "Social": "#b88b87",          # warm  28deg
        "Entertainment": "#b6907e",   # warm  52deg
        "Family": "#b28899",          # warm 352deg
        "Exercise": "#a49877",        # mid   92deg
        "Endeavours": "#8c9c7b",      # mid  128deg
        "Reading": "#7b9c84",         # mid  152deg
        "Productivity": "#6b9d91",    # mid  178deg
        "Studying": "#74abac",        # cool 198deg
        "School": "#689eac",          # cool 222deg
        "Work": "#5f88a1",            # cool 246deg
    },
    "three-band-warm": {
        "Family": "#b6888f",          # warm   8deg
        "Social": "#b88b84",          # warm  34deg
        "Entertainment": "#b4917c",   # warm  58deg
        "Exercise": "#a89777",        # mid   86deg
        "Endeavours": "#969977",      # mid  112deg
        "Reading": "#839b7e",         # mid  138deg
        "Productivity": "#739c88",    # mid  162deg
        "Studying": "#77aca5",        # cool 186deg
        "School": "#679fa5",          # cool 208deg
        "Work": "#588a9c",            # cool 230deg
    },
}
_BRIGHT = {
    "handtuned": {
        "Entertainment": "#bd6e7c", "Studying": "#70a8c0", "Social": "#c26f65",
        "Endeavours": "#99aa69", "Productivity": "#57a397", "Work": "#bd7d57",
        "Reading": "#987eb1", "School": "#91acc2", "Family": "#bd7588",
        "Exercise": "#c69b45",
    },
    "three-band": {
        "Social": "#dda29d",          # warm  28deg
        "Entertainment": "#d9a891",   # warm  52deg
        "Family": "#d69fb5",          # warm 352deg
        "Exercise": "#c2b288",        # mid   92deg
        "Endeavours": "#a3b88e",      # mid  128deg
        "Reading": "#8db99a",         # mid  152deg
        "Productivity": "#79baab",    # mid  178deg
        "Studying": "#7fc9ca",        # cool 198deg
        "School": "#73bbcd",          # cool 222deg
        "Work": "#6da4c4",            # cool 246deg
    },
    "three-band-warm": {
        "Family": "#da9ea9",          # warm   8deg
        "Social": "#dca399",          # warm  34deg
        "Entertainment": "#d7aa8e",   # warm  58deg
        "Exercise": "#c7b188",        # mid   86deg
        "Endeavours": "#b0b588",      # mid  112deg
        "Reading": "#99b891",         # mid  138deg
        "Productivity": "#84b99f",    # mid  162deg
        "Studying": "#84c9c1",        # cool 186deg
        "School": "#72bcc4",          # cool 208deg
        "Work": "#62a7bd",            # cool 230deg
    },
}

_BACKGROUND = {"handtuned": "#6b7a8c", "three-band": "#70787f", "three-band-warm": "#7b7670"}

MUTED = _MUTED[SCHEME]
BRIGHT = _BRIGHT[SCHEME]
BACKGROUND_INK = _BACKGROUND[SCHEME]
MUTED_FALLBACK = "#79767b"
BRIGHT_FALLBACK = "#9c8fa6"


def rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))


def _jitter(name, lo, hi):
    d = int(hashlib.md5(name.encode()).hexdigest()[:8], 16)
    return lo + (hi - lo) * ((d % 1000) / 999.0)


def muted(project):
    return rgb(MUTED.get(project, MUTED_FALLBACK))


def lift(colour, amount):
    """Push a colour away from the blue-grey body: more saturated, lighter.

    Used by the 'value' highlight experiment. Family identity (hue) is kept,
    so a lifted highlight is still recognisably its project's colour.
    """
    import colorsys
    r, g, b = (c / 255.0 for c in colour)
    h, l, sat = colorsys.rgb_to_hls(r, g, b)
    l = min(1.0, l + amount * (1.0 - l) * 0.55)
    sat = min(1.0, sat * (1.0 + amount * 1.10))
    r, g, b = colorsys.hls_to_rgb(h, l, sat)
    return tuple(int(round(c * 255)) for c in (r, g, b))


def bright(project, amount=0.0):
    """Bright colour for a highlight, always derived from its project family.

    Two highlights from the same family therefore share a colour: a month whose
    two leading activities both belong to Studying shows both of them in
    Studying blue. That is intended - the family is the unit of colour.
    """
    c = rgb(BRIGHT.get(project, BRIGHT_FALLBACK))
    return lift(c, amount) if amount else c


def background(description):
    """One ink family; only its value shifts, so the body stays cohesive."""
    r, g, b = rgb(BACKGROUND_INK)
    k = _jitter(description, 0.82, 1.16)
    return tuple(max(0, min(255, int(c * k))) for c in (r, g, b))


def for_item(item, top2, amount=0.0):
    if item["description"] in top2:
        return bright(item["project"], amount)
    if item["routine"]:
        return background(item["description"])
    return muted(item["project"])
