"""Stage 1 (final): three-scale plume armature traced from the painting.

The goal plume is not "centreline +/- width". It has two distinct scales, and
conflating them is what turns every attempt into a snake:

  AXIS      the low-frequency flow direction, chimney -> upper left
  ENVELOPE  the wedge of sky the smoke occupies, measured along AXIS normals;
            narrow at the throat, expanding left. This is the macro silhouette.
  MEANDER   the dense spine's signed excursion inside that envelope
  RIBBON    the local thickness of the dense spine itself

Data lanes will fill the RIBBON; the ribbon meanders inside the ENVELOPE; billow
lobes attach along the envelope's upper edge. Geometry only - no pixels copied.
"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from extract_plume_armature import smooth

D = ROOT / "references" / "plume-full-v1"
OUT = ROOT / "data" / "plume-frame-v1.json"
AXIS_DEG = 2             # polynomial order of the flow axis; higher orders
                         # re-absorb the meander we are trying to isolate
# A low-order fit does not pass through its endpoints: it ended ~57px away
# from the funnel. Since every puff is placed relative to the AXIS, that
# detached the whole plume from the chimney. Near the source the axis is
# blended onto the traced spine, which does end at the funnel. The meander is
# negligible there anyway, so nothing is lost.
AXIS_PIN_S0 = 0.78
ENV_MAXHW, ENV_GAP = 260.0, 34
RIB_MAXHW, RIB_GAP = 120.0, 14


def ray_extent(mask, pts, norm, maxhw, gap):
    H, W = mask.shape
    out = np.zeros((len(pts), 2))
    for i, (p, nv) in enumerate(zip(pts, norm)):
        for side, sg in ((0, -1.0), (1, 1.0)):
            last, gp, r = 0.0, 0, 0.5
            while r <= maxhw:
                x, y = int(round(p[0] + sg*nv[0]*r)), int(round(p[1] + sg*nv[1]*r))
                if x < 0 or y < 0 or x >= W or y >= H:
                    break
                if mask[y, x]:
                    last, gp = r, 0
                else:
                    gp += 1
                    if gp > gap:
                        break
                r += 0.5
            out[i, side] = last
    return out


def main():
    A = json.loads((ROOT / "data" / "plume-armature-full-v1.json").read_text())
    img = Image.open(ROOT / "ink-train-data-smoke-reference-v1.png").convert("RGB")
    W, H = img.size
    spine = np.array(A["centreline"])
    s = np.array(A["s"])
    bx0, by0, bx1, by1 = A["bbox"]

    dense = np.load(D / "plume-q885.npy")
    dense[:, :300] = False
    dense = ndimage.binary_fill_holes(ndimage.binary_closing(dense, np.ones((7, 7))))

    rgb = np.asarray(img, float) / 255.0
    r_, g_, b_ = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    lum = .299*r_ + .587*g_ + .114*b_
    v = .55*(1 - lum) + 1.35*np.clip(b_ - r_, 0, None)
    ink = (v - v.min()) / (v.max() - v.min() + 1e-9)
    roi = np.zeros((H, W), bool); roi[40:560, 300:1448] = True

    sp = np.zeros((H, W), bool)
    for x, y in spine:
        sp[int(round(y)), int(round(x))] = True
    corr = ndimage.distance_transform_edt(~sp) < 200
    soft = (ink > float(np.quantile(ink[corr & roi], 0.82))) & corr & roi
    soft = ndimage.binary_closing(soft, np.ones((9, 9))) | dense
    lab, n = ndimage.label(soft)
    soft = (lab == lab[512, 1090]) if lab[512, 1090] else soft
    soft = ndimage.binary_fill_holes(soft)

    # AXIS - a low-order polynomial in s. Smoothing alone was not enough: at
    # sigma 42 the axis still tracked the undulation it was meant to remove.
    axis = np.stack([np.polyval(np.polyfit(s, spine[:, 0], AXIS_DEG), s),
                     np.polyval(np.polyfit(s, spine[:, 1], AXIS_DEG), s)], 1)
    u = np.clip((s - AXIS_PIN_S0) / (1.0 - AXIS_PIN_S0), 0, 1)
    w = (u * u * (3 - 2 * u))[:, None]
    axis = axis * (1 - w) + spine * w
    at = np.gradient(axis, axis=0); at /= np.linalg.norm(at, axis=1, keepdims=True) + 1e-9
    an = np.stack([-at[:, 1], at[:, 0]], 1)

    env = smooth(ray_extent(soft, axis, an, ENV_MAXHW, ENV_GAP), 12.0)
    rib = smooth(ray_extent(dense, spine, np.array(A["normal"]), RIB_MAXHW, RIB_GAP), 6.0)

    # MEANDER - signed offset of the dense spine from the axis, in axis normal.
    dv = spine - axis
    meander = dv[:, 0]*an[:, 0] + dv[:, 1]*an[:, 1]

    OUT.write_text(json.dumps({
        "version": "plume-frame-v1",
        "axis_degree": AXIS_DEG,
        "source": "traced geometry from ink-train-data-smoke-reference-v1.png",
        "note": "geometry only; axis + envelope + meander + ribbon",
        "image_size": [W, H], "chimney": A["chimney"], "bbox": A["bbox"],
        "arc_length_px": A["arc_length_px"],
        "s": [round(float(x), 5) for x in s],
        "axis": [[round(x, 2), round(y, 2)] for x, y in axis],
        "axis_normal": [[round(x, 4), round(y, 4)] for x, y in an],
        "envelope_half": [[round(a, 2), round(b, 2)] for a, b in env],
        "meander": [round(float(x), 2) for x in meander],
        "ribbon_half": [[round(a, 2), round(b, 2)] for a, b in rib],
    }, indent=1), encoding="utf-8")

    print(f"envelope half-width {env.min():.0f}-{env.max():.0f} "
          f"(throat {env[-1].mean():.0f} -> tail {env[0].mean():.0f})")
    print(f"ribbon   half-width {rib.min():.0f}-{rib.max():.0f}")
    print(f"meander  {meander.min():.0f}..{meander.max():.0f} px")

    def poly(c, nv, hw):
        a = [(p[0]-q[0]*u, p[1]-q[1]*u) for p, q, (u, _) in zip(c, nv, hw)]
        b = [(p[0]+q[0]*u, p[1]+q[1]*u) for p, q, (_, u) in zip(c, nv, hw)]
        return a + b[::-1]

    box = (bx0-40, by0-40, bx1+40, by1+40)
    ov = img.copy(); dd = ImageDraw.Draw(ov, "RGBA")
    dd.polygon(poly(axis, an, env), outline=(255, 190, 0, 255))
    dd.polygon(poly(spine, np.array(A["normal"]), rib), outline=(0, 225, 130, 220))
    dd.line([tuple(p) for p in axis], fill=(255, 120, 0, 255), width=3)
    dd.line([tuple(p) for p in spine], fill=(230, 30, 30, 255), width=2)
    ov.crop(box).save(D / "30-frame-overlay.png")

    envimg = Image.new("RGB", (W, H), (238, 228, 212))
    ImageDraw.Draw(envimg).polygon(poly(axis, an, env), fill=(58, 74, 96))
    envimg.crop(box).save(D / "31-envelope.png")
    Image.fromarray((soft*255).astype(np.uint8)).crop(box).save(D / "32-soft.png")
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
