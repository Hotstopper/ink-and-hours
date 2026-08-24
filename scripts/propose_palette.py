"""Generate a three-band warm / mid / cool palette proposal and draw it.

Nothing is applied - this only renders a sheet so the scheme can be judged
before palette.py is touched.

The bands carry meaning:
    WARM  other people and rest      Social, Entertainment, Family
    MID   self-directed growth       Exercise, Endeavours, Reading, Productivity
    COOL  obligation and institutions Studying, School, Work

Hues are spaced inside each band, and lightness is stepped as well, so
families stay separable once hue alone can no longer do the job.
"""
import colorsys
import sys
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import palette

OUT = ROOT / "references" / "palette-proposal-3band.png"

# (family, hue, lightness nudge) - hue in degrees
# NOTE: these are CIE Lab hue angles, which do not line up with HSL angles.
# Roughly: 25-40 red, 55-70 orange, 90-100 gold, 120-145 yellow-green,
# 150-175 green, 200-230 teal, 240-270 blue, 290-320 violet, 340-360 pink.
BANDS = {
    "WARM  people & rest": [
        ("Social", 28, +0.00), ("Entertainment", 52, +0.05), ("Family", 352, -0.05),
    ],
    "MID  self-directed growth": [
        ("Exercise", 92, +0.06), ("Endeavours", 128, +0.01),
        ("Reading", 152, -0.03), ("Productivity", 178, -0.06),
    ],
    "COOL  obligation": [
        ("Studying", 218, +0.04), ("School", 252, -0.01), ("Work", 292, -0.06),
    ],
}
# Constant HLS saturation does NOT give constant perceived vividness: at
# s=0.42 a green or blue reads far louder than a red. Colours are built in
# CIE LCh instead, at fixed lightness and chroma, so every family is equally
# present and the ink-wash restraint survives the change of hue.
MUTED_LC = (49.0, 11.0)     # L*, C*
BRIGHT_LC = (62.0, 30.0)
# The current background sits at 213 deg - inside the cool band, so obligation
# would dissolve into it. Desaturating it frees the blue band for real use.
BG_NEW = (210, 0.07, 0.47)


def _f_inv(t):
    return t ** 3 if t > 6 / 29 else 3 * (6 / 29) ** 2 * (t - 4 / 29)


def _lin_to_srgb(c):
    return 12.92 * c if c <= 0.0031308 else 1.055 * (c ** (1 / 2.4)) - 0.055


def lch_to_rgb(L, C, h_deg):
    """CIE LCh(ab) -> sRGB, D65. Returns (rgb, in_gamut)."""
    import math
    a = C * math.cos(math.radians(h_deg))
    b = C * math.sin(math.radians(h_deg))
    fy = (L + 16) / 116
    fx, fz = fy + a / 500, fy - b / 200
    Xn, Yn, Zn = 0.95047, 1.0, 1.08883
    X, Y, Z = Xn * _f_inv(fx), Yn * _f_inv(fy), Zn * _f_inv(fz)
    r = 3.2406 * X - 1.5372 * Y - 0.4986 * Z
    g = -0.9689 * X + 1.8758 * Y + 0.0415 * Z
    bl = 0.0557 * X - 0.2040 * Y + 1.0570 * Z
    vals = [_lin_to_srgb(v) for v in (r, g, bl)]
    ok = all(-0.001 <= v <= 1.001 for v in vals)
    return tuple(max(0, min(255, int(round(v * 255)))) for v in vals), ok


def hexa_lch(L, C, h_deg):
    """Reduce chroma until the colour fits in sRGB, so no family is clipped."""
    while C > 0.5:
        rgb, ok = lch_to_rgb(L, C, h_deg)
        if ok:
            return "#%02x%02x%02x" % rgb
        C -= 0.5
    return "#%02x%02x%02x" % lch_to_rgb(L, 0, h_deg)[0]


def main():
    rows = sum(len(v) for v in BANDS.values())
    W, ROW, PAD, SW, LBL = 980, 58, 26, 150, 200
    im = Image.new("RGB", (W, PAD * 2 + 74 + rows * ROW + len(BANDS) * 30 + 70),
                   (238, 228, 212))
    d = ImageDraw.Draw(im)
    d.text((PAD, PAD), "THREE-BAND PROPOSAL   warm / mid / cool", fill=(40, 48, 52))
    d.text((PAD, PAD + 16), "left pair = current   right pair = proposed", fill=(110, 112, 116))
    y = PAD + 58
    for head in ("current muted", "current bright", "proposed muted", "proposed bright"):
        d.text((PAD + LBL + ("current muted current bright proposed muted ".find(head) and 0), y), "", fill=(0, 0, 0))
    for i, head in enumerate(["current muted", "current bright", "proposed muted", "proposed bright"]):
        d.text((PAD + LBL + i * SW + 6, y), head, fill=(90, 92, 96))
    y += 18

    for band, fams in BANDS.items():
        d.text((PAD, y + 6), band, fill=(150, 90, 60) if "WARM" in band
               else (90, 130, 80) if "MID" in band else (70, 100, 140))
        y += 26
        for fam, hue, dl in fams:
            cm = palette.MUTED[fam]
            cb = palette.BRIGHT[fam]
            pm = hexa_lch(MUTED_LC[0] + dl * 22, MUTED_LC[1], hue)
            pb = hexa_lch(BRIGHT_LC[0] + dl * 26, BRIGHT_LC[1], hue)
            d.text((PAD, y + 20), fam, fill=(40, 48, 52))
            for i, c in enumerate([cm, cb, pm, pb]):
                x = PAD + LBL + i * SW
                d.rectangle([x, y, x + SW - 10, y + ROW - 14],
                            fill=palette.rgb(c))
                d.text((x + 6, y + ROW - 12), c, fill=(70, 70, 74))
            d.text((PAD + LBL + 4 * SW + 8, y + 20), f"{hue}°", fill=(120, 122, 126))
            y += ROW
        y += 6

    y += 10
    d.text((PAD, y + 20), "BACKGROUND", fill=(40, 48, 52))
    cur = palette.BACKGROUND_INK
    new = hexa_lch(50.0, 5.0, 250)
    for i, (c, cap) in enumerate([(cur, "current 213° s13%"), (new, "proposed 210° s7%")]):
        x = PAD + LBL + i * SW * 2
        d.rectangle([x, y, x + SW * 2 - 10, y + ROW - 14], fill=palette.rgb(c))
        d.text((x + 6, y + 6), cap, fill=(255, 255, 255))
        d.text((x + 6, y + ROW - 12), c, fill=(70, 70, 74))

    im.save(OUT)
    print(f"wrote {OUT.relative_to(ROOT)}")
    print("\nproposed values:")
    for band, fams in BANDS.items():
        print(f"  {band}")
        for fam, hue, dl in fams:
            print(f"    {fam:15s} {hue:4d}deg  muted {hexa_lch(MUTED_LC[0]+dl*22, MUTED_LC[1], hue)}"
                  f"  bright {hexa_lch(BRIGHT_LC[0]+dl*26, BRIGHT_LC[1], hue)}")
    print(f"  BACKGROUND        L50 C5 h250  {new}")


if __name__ == "__main__":
    main()
