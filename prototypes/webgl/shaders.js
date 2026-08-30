// GLSL only. @@NAME@@ placeholders are filled in by programs.js from the
// manifest's constants, so the shader source stays readable and every number
// still comes from the Python renderer rather than being retyped here.
// --------------------------------------------------------------- shaders ---
export const VS = `#version 300 es
precision highp float; precision highp int;

in uint aDay; in int aT; in uint aRfrac;
in uint aOff; in uint aEm; in uint aLane; in uint aAng; in uint aRank;

uniform sampler2D uFrame;      // 512 x 2 RGBA32F: axis.xy/an.xy, envUp/envLo/tc
uniform sampler2D uLane;       // 64 x 2 RGBA8: base+routine, highlight
uniform vec4  uEddies[8];
uniform float uWindowEnd, uWindowDays, uTime, uTurb;
uniform vec2  uOrigin, uPlate, uChimney;
uniform float uRoutineMid, uCoreT;
uniform vec4  uDisperse;   // s0, spread, grow, fade
uniform vec4  uBreakup;    // s0, amount, day scale, t scale
uniform float uQDay, uQT, uQRfrac, uQOff;
uniform float uTailDissolve;
uniform float uHwRef, uSurplus, uRScale;

out vec2  vLocal;    // position within the puff, in units of r
out float vAng, vCore, vR, vFade, vEm, vDisp, vBrk;
// the local plume frame, so the fragment shader can put a fragment back
// into (day, t) - see the break-up note in the fragment shader
out vec2  vNorm;
out float vDay, vT2, vHw;
out vec3  vColor;
flat out int vBucket;

const float PI = 3.14159265;

vec4 frameAt(float s, int row) {
  float x = clamp(s, 0.0, 1.0) * (@@FRAME_N@@ - 1.0);
  int i0 = int(floor(x)); int i1 = min(i0 + 1, int(@@FRAME_N@@) - 1);
  return mix(texelFetch(uFrame, ivec2(i0, row), 0),
             texelFetch(uFrame, ivec2(i1, row), 0), x - float(i0));
}

// render_puff_plume.source_calm: 1 far from the funnel, 0 at it. The fastest
// smoke is the most coherent - it has not had time to roll yet - and this is
// what bolts the column to the chimney.
float sourceCalm(vec2 p) {
  float u = clamp(length(p - uChimney) / @@SOURCE_CALM_PX@@, 0.0, 1.0);
  return u * u * (3.0 - 2.0 * u);
}

// render_puff_plume.swirl_e: a ROTATION about each eddy centre, composed in
// sequence, damped by source_calm.
//
// This used to add a linear tangential offset for all eddies in parallel and
// skip the calm term entirely. Both mattered at the head. The nearest eddy
// sits ~110 px from the tip of the plume with a 72 px radius, so undamped it
// swung the head 0.27 rad about that centre - 19 px off the chimney - and
// since the centre drifts up to 18 px per frame, the head TRANSLATED with it
// (sigma 11 px in x, against 0.06 px for the Python reference). The plume
// looked detached from the funnel and adrift.
//
// The linear form is only the small-angle approximation of the rotation, and
// it grows the radius by sqrt(1+a^2) instead of preserving it; at 0.27 rad
// that is still ~6 px of disagreement in the mid-plume, so the rotation is
// back too.
vec2 swirl(vec2 p) {
  float calm = sourceCalm(p);
  for (int i = 0; i < 8; i++) {
    // unused eddy slots ship as all-zero, and a zero radius would divide by
    // zero here rather than simply weighting to nothing
    vec2 c = uEddies[i].xy; float rad = max(uEddies[i].z, 1e-3), sense = uEddies[i].w;
    vec2 d = p - c;
    float w = exp(-dot(d, d) / (2.0 * rad * rad));
    float a = sense * @@SWIRL@@ * calm * w;
    float ca = cos(a), sa = sin(a);
    p = c + vec2(d.x * ca - d.y * sa, d.x * sa + d.y * ca);
  }
  return p;
}
float eddySense(vec2 p) {
  float tot = 0.0, ws = 1e-9;
  for (int i = 0; i < 8; i++) {
    vec2 d = p - uEddies[i].xy; float rad = max(uEddies[i].z, 1e-3) * 1.8;
    float w = exp(-dot(d,d) / (2.0 * rad * rad));
    tot += uEddies[i].w * w; ws += w;
  }
  return tot / ws;
}

// value noise, for the idle turbulence
float hash21(vec2 p){ p = fract(p*vec2(123.34,456.21)); p += dot(p,p+45.32); return fract(p.x*p.y); }
float vnoise(vec2 p){
  vec2 i = floor(p), f = fract(p); f = f*f*(3.0-2.0*f);
  return mix(mix(hash21(i), hash21(i+vec2(1,0)), f.x),
             mix(hash21(i+vec2(0,1)), hash21(i+vec2(1,1)), f.x), f.y);
}
// curl of the noise field: divergence-free, so it swirls instead of pumping
vec2 curl(vec2 p) {
  float e = 0.35;
  float n1 = vnoise(p + vec2(0.0, e)) - vnoise(p - vec2(0.0, e));
  float n2 = vnoise(p + vec2(e, 0.0)) - vnoise(p - vec2(e, 0.0));
  return vec2(n1, -n2);
}

void main() {
  float day   = float(aDay) / uQDay;
  float t     = float(aT) / uQT;
  float rfrac = float(aRfrac) / uQRfrac;
  float off   = (float(aOff) - 128.0) / uQOff;
  float em    = float(aEm) / 255.0;
  float angoff= (float(aAng) - 128.0) / 127.0 * PI;
  float rank  = float(aRank) / 255.0;
  int   lane  = int(aLane);

  // WHERE THE WINDOW PUTS THIS DAY. s=1 chimney (newest), s=0 tail (oldest).
  float s = 1.0 - (uWindowEnd - day) / uWindowDays;
  if (s < 0.0 || s > 1.0) { gl_Position = vec4(2.0,2.0,2.0,1.0); return; }

  // How torn this parcel is. The break-up itself happens per FRAGMENT, in the
  // fragment shader - see the note there for why it cannot be done per puff.
  float brk = 1.0 - smoothstep(0.0, max(uBreakup.x, 1e-4), s);

  vec4 f0 = frameAt(s, 0);          // axis.xy, an.xy
  vec4 f1 = frameAt(s, 1);          // envUp, envLo, tc

  // near the funnel the section is a few px across and the smoke has not
  // separated into strands yet, so lane structure is blended away. A puff is
  // BORN merged and differentiates as it travels out.
  float merge = pow(clamp((s - @@MERGE_S0@@) / (1.0 - @@MERGE_S0@@), 0.0, 1.0), @@MERGE_POW@@);
  float tt = mix(t, off * 0.92, merge);

  // DISPERSION toward the tail.
  //
  // s is a date, so 1-s is how long a parcel has been travelling, and the far
  // end of the plume is the oldest smoke in view. Real smoke that has been
  // out that long has spread, thinned and lost its edge; the traced envelope
  // only ever narrowed it, and TAPER_S is a hard fade over the last 8% rather
  // than a dissipation. So the four things travel time actually does are
  // applied here, all ramped by the same term.
  //
  // Every one of them is a deterministic function of the puff's own stored
  // attributes, never of the clock. Dispersion that wandered with time would
  // put the largest random motion in the sparsest part of the picture, which
  // is exactly the flicker that took several passes to get rid of.
  // NB edges in increasing order: smoothstep(edge0, edge1, x) is undefined
  // when edge0 >= edge1, so the ramp is built forwards and inverted.
  float disp = 1.0 - smoothstep(0.0, max(uDisperse.x, 1e-4), s);
  float phash = fract(sin(float(aDay) * 0.0173 + float(aAng) * 0.3110
                        + float(aRank) * 0.0771) * 43758.5453);
  // biased toward the extremes, so a few parcels detach instead of the whole
  // population fanning out evenly
  float w = phash * 2.0 - 1.0;
  w = sign(w) * pow(abs(w), 0.65);
  tt += w * uDisperse.y * disp;

  // the envelope is a traced boundary for coherent smoke; dispersed smoke is
  // entitled to sit outside it, so the clamp opens up as the plume ages
  float lim = 1.2 + disp * uDisperse.y * 1.4;
  float t2 = clamp(tt + f1.z * (1.0 - tt*tt), -lim, lim);
  float hw = t2 >= 0.0 ? f1.y : f1.x;

  vec2 axis = f0.xy;
  vec2 pos  = axis + f0.zw * (t2 * hw);
  pos = swirl(pos);

  float taper = pow(clamp(s / @@TAPER_S@@, 0.0, 1.0), 1.3);
  float r = max(rfrac * hw * uRScale, @@R_MIN_PX@@) * sqrt(max(taper, 1e-6));
  r = mix(r, hw * @@MERGE_RADIUS@@, merge);
  r *= 1.0 + uDisperse.z * disp;              // a parcel expands as it travels

  // the field ships a surplus; a section this wide only needs part of it
  // The envelope breathes by up to 22%, so this threshold swings by the same
  // amount every frame and puffs cross it constantly. Over a 0.10 window that
  // is effectively a pop, and in a sparse region one puff appearing is the
  // whole visible change. A wide ramp turns it into a dissolve.
  float keep = clamp((uHwRef / max(hw, 1e-3)) / uSurplus, 0.0, 1.0);
  float fade = 1.0 - smoothstep(keep - 0.34, keep, rank);
  if (fade <= 0.004) { gl_Position = vec4(2.0,2.0,2.0,1.0); return; }

  // IDLE MOTION. The turbulence streams along the plume and vanishes at the
  // funnel, so the column never detaches from the chimney while the body
  // upstream keeps roiling.
  // Weighting this by (1-s) put the LARGEST displacement at the tail, which is
  // the sparsest, wispiest part of the plume - so the few puffs out there were
  // thrown around the most and read as noise. Peak it in the mid-plume
  // instead, where there is enough ink for the roil to look like a body
  // moving, and let it ease off at both ends.
  vec2 q = pos * 0.010 + vec2(-uTime * @@TURB_SPEED@@, 0.0);
  float roil = smoothstep(1.0, 0.72, s) * smoothstep(0.0, 0.34, s);
  pos += curl(q) * uTurb * roil * (0.35 + 0.65 * fade);

  float cg = @@CORE_FLOOR@@ + @@CORE_1F@@ * exp(-pow((t2 - uCoreT) / @@CORE_SIGMA@@, 2.0));
  float cf = @@CORE_FLOOR@@ + @@CORE_1F@@ * exp(-pow(off / 0.62, 2.0));
  float core = mix(cg, cf, em);
  core = mix(core, 1.0, merge);
  core *= @@SRC_D0@@ + @@SRC_DD@@ * pow(s, 1.15);
  core *= 1.0 + (@@SOURCE_INK@@ - 1.0) * merge;
  core *= taper;
  core *= 1.0 - uDisperse.w * disp;           // spread over more area = thinner

  // DISSOLVE. taper above is the Python renderer's ending: a fade over the
  // last 8% of the plume, about two days out of thirty. That is a cut, not a
  // dissipation - the column stops in a wedge at a fixed distance from the
  // funnel, and since the envelope is at its WIDEST just upstream of it, the
  // eye reads that wedge as the boundary of the canvas rather than as smoke
  // running out. Spreading the same fade over ten times the distance lets the
  // plume thin away on its own, and nothing dense ever reaches an edge.
  core *= pow(clamp(s / max(uTailDissolve, 1e-4), 0.0, 1.0), 0.75);

  vec4 lbase = texelFetch(uLane, ivec2(lane, 0), 0);
  vec4 lhi   = texelFetch(uLane, ivec2(lane, 1), 0);
  bool routine = lbase.a > 0.5;
  vColor = mix(lbase.rgb, lhi.rgb, routine ? 0.0 : em);

  // four back-to-front buckets, matching the (z, depth) sort in Python
  if (routine)            vBucket = float(lane) < uRoutineMid ? 0 : 1;
  else if (em > 0.35)     vBucket = 3;
  else                    vBucket = 2;

  vAng  = atan(pos.y - axis.y, pos.x - axis.x) + eddySense(pos) * 0.85 + angoff;
  vCore = core; vR = r; vFade = fade; vEm = em; vDisp = disp; vBrk = brk;
  vNorm = f0.zw; vDay = day; vT2 = t2; vHw = hw;

  // expand the instance into a quad; wobble + rim can reach ~1.7r
  vec2 corner = vec2((gl_VertexID == 1 || gl_VertexID == 3) ? 1.0 : -1.0,
                     (gl_VertexID >= 2) ? 1.0 : -1.0);
  vLocal = corner * 1.7;
  vec2 p = pos + corner * r * 1.7 - uOrigin;
  gl_Position = vec4((p / uPlate) * 2.0 - 1.0, 0.0, 1.0);
  gl_Position.y = -gl_Position.y;
}`;

export const FS = `#version 300 es
precision highp float;

in vec2 vLocal; in float vAng, vCore, vR, vFade, vEm, vDisp, vBrk;
in vec2 vNorm; in float vDay, vT2, vHw;
in vec3 vColor; flat in int vBucket;
uniform float uDispBreak, uBodyAlpha, uDayPx;
uniform vec4 uBreakup;     // s0, amount, day scale, t scale

layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
layout(location = 2) out vec4 o2;
layout(location = 3) out vec4 o3;

const float PI = 3.14159265;
float hash11(float p){ p = fract(p*0.1031); p *= p+33.33; return fract(p*(p+p)); }
float hash21(vec2 p){ p = fract(p*vec2(123.34,456.21)); p += dot(p,p+45.32); return fract(p.x*p.y); }
float vnoise(vec2 p){
  vec2 i = floor(p), f = fract(p); f = f*f*(3.0-2.0*f);
  return mix(mix(hash21(i), hash21(i+vec2(1,0)), f.x),
             mix(hash21(i+vec2(0,1)), hash21(i+vec2(1,1)), f.x), f.y);
}

void main() {
  float rad = length(vLocal);
  if (rad > 1.7) discard;
  float a = atan(vLocal.y, vLocal.x);

  // A puff drawn as a true circle reads as a soap bubble, so each one gets its
  // own harmonic wobble. The phase comes from the puff's own geometry, not
  // from a random draw, so it is stable frame to frame.
  float seed = fract(vAng * 7.13 + vR * 0.037 + vCore * 3.1);
  float w = 1.0;
  w += @@WA0@@ * sin(@@WH0@@.0 * a + seed * 39.1);
  w += @@WA1@@ * sin(@@WH1@@.0 * a + seed * 71.7);
  w += @@WA2@@ * sin(@@WH2@@.0 * a + seed * 113.3);

  // SAMPLING DENSITY, not a constant.
  //
  // Python scatters discrete points and CAPS how many any one puff gets:
  // bp = clip(BODY_DENSITY*r^2, 48, 1600). A 4px puff is drawn at ~1 sample
  // per px^2; a 400px haze puff gets the same 1600 samples spread over half a
  // million px^2 - three orders of magnitude thinner. That cap is precisely
  // what stops the huge body puffs reading as solid slabs.
  //
  // A fixed density here made every giant puff deposit ~1000x the ink it
  // should, which flooded the plate with an opaque grey rectangle. Densities
  // are quoted per SUPERSAMPLED pixel (Python renders at SS=2 before
  // downsampling), which also makes the result canvas-resolution independent.
  float area  = PI * vR * vR * @@SS2@@;
  float bodyD = clamp(@@BODY_DENSITY@@ * vR * vR, 48.0, 1600.0) / max(area, 1.0);
  float rimD  = clamp(@@RIM_DENSITY@@ * vR, 40.0, 700.0)
              / max(@@RIM_BAND_AREA@@ * vR * vR * @@SS2@@, 1.0);

  float ink = 0.0;
  // interior wash
  if (rad < w) {
    float u = rad / w;
    // uBodyAlpha thins the FILL only. At full strength the body of the plume
    // saturates - coverage ~1 everywhere - so its internal density variation
    // is crushed flat and the silhouette is the only thing left moving, which
    // is what reads as a flag rather than as smoke. The rim below keeps its
    // full weight, so the brush marks stay as crisp as they were.
    ink += pow(max(1.0 - u*u, 0.0), @@BODY_FALLOFF@@) * @@BODY_GAIN@@ * bodyD
         * vCore * uBodyAlpha;
  }
  // rim: an arc, not a full circle, broken into dry-brush fragments
  float lo = @@RIM_LO@@ * w, hi = @@RIM_HI@@ * w;
  if (rad > lo && rad < hi) {
    float da = a - vAng;
    da = da - 2.0*PI*floor((da + PI) / (2.0*PI));
    if (abs(da) < @@RIM_ARC@@ * 0.5) {
      bool routine = vBucket < 2;
      // dispersed smoke has lost its edge, so more of the rim drops out
      float brk  = routine ? @@HAZE_BREAK@@ : mix(1.0, @@HL_BREAK@@, vEm);
      brk *= 1.0 + uDispBreak * vDisp;
      float bst  = routine ? @@HAZE_RIM@@   : mix(1.0, @@HL_RIM@@,   vEm);
      // Stable per puff, deliberately. Re-rolling this on a timer made every
      // rim in the plume re-break at once, roughly twice a second - which is
      // exactly the flicker it was meant to avoid. Dry-brush marks do not
      // twinkle; the life in the picture comes from the plume deforming and
      // travelling, not from its edges being redrawn.
      float h = hash11(floor(da * 26.0) + seed * 733.0);
      if (h > @@RIM_BREAK@@ * brk) {
        ink += @@RIM_GAIN@@ * bst * rimD
             * (vR / (vR + 2.0)) * pow(0.35 + 0.65 * vCore, 1.5);
      }
    }
  }
  if (ink <= 0.0) discard;
  ink *= vFade;

  // BREAK-UP toward the tail.
  //
  // Everything dispersion does - spread, grow, dilute, lose the rim - widens
  // and thins a CONTINUOUS sheet, and a sheet thinned evenly reads as cloth.
  // What makes smoke gaseous is that it comes APART: lumps, with clear air
  // between them.
  //
  // This CANNOT be done per puff. Two things break that: a whole-puff dropout
  // cannot make a hole smaller than a puff, and near the tail one haze puff is
  // 150-400 px across; and a pattern seeded per puff averages away exactly
  // where it matters, because a dozen puffs overlap every pixel and each
  // carries its own. Measured: per-puff tearing left the outer plume 96.7% one
  // connected mass, no better than not tearing at all.
  //
  // So there is ONE field, in plume coordinates, and every fragment of every
  // puff samples it at the point it is actually covering. vNorm/vHw/uDayPx
  // convert the fragment's offset from its puff's centre back into (day, t):
  //
  //   day = vDay + (offset along the plume) / px-per-day
  //   t   = vT2  + (offset across it)       / half-width
  //
  // Overlapping puffs then agree by construction. A puff one day further along
  // sits one day's worth of pixels further down the plume, so the two offsets
  // cancel and both land on the same day - which is what makes a hole a hole
  // rather than a per-puff dimming.
  //
  // Indexing by DATE rather than by screen position is what makes the tear
  // travel with the smoke instead of the plume sliding behind a fixed stencil,
  // and nothing here reads the clock, so it cannot boil.
  if (vBrk > 0.002 && uBreakup.y > 0.0) {
    vec2 d = vLocal * vR;                                   // px from the centre
    float dt = dot(d, vNorm) / max(vHw, 1.0);               // -> t units
    float dd = dot(d, vec2(vNorm.y, -vNorm.x)) / max(uDayPx, 1.0);
    // Two octaves. One gives smooth oval holes that read as bites taken out
    // of a sheet; the second roughens their boundaries into something torn.
    vec2 q = vec2((vDay + dd) * uBreakup.z, (vT2 + dt) * uBreakup.w);
    float n = vnoise(q) * 0.66 + vnoise(q * 2.3 + 11.7) * 0.34;
    float cut = uBreakup.y * vBrk;
    float keep = smoothstep(cut - 0.16, cut + 0.16, n);
    // Renormalised: tearing REDISTRIBUTES ink, it does not remove it. What
    // survives carries the missing fraction's share, so the tail gains
    // contrast rather than just going pale. How much it genuinely dissipates
    // is TAIL_DISSOLVE and DISPERSE_FADE's job, not this.
    ink *= mix(1.0, keep / max(1.0 - cut, 0.25), vBrk);
    if (ink <= 0.0) discard;
  }

  vec4 c = vec4(vColor * ink, ink);
  o0 = vBucket == 0 ? c : vec4(0.0);
  o1 = vBucket == 1 ? c : vec4(0.0);
  o2 = vBucket == 2 ? c : vec4(0.0);
  o3 = vBucket == 3 ? c : vec4(0.0);
}`;

// The step render_puff_plume does with ndimage.gaussian_filter, and the one
// the shader was missing entirely: deposits have to be smeared into a WASH
// before alpha_of quantises them, or every puff reads as a hard speckle.
export const BLUR_FS = `#version 300 es
precision highp float;
uniform sampler2D uB0, uB1, uB2, uB3;
uniform vec2 uStep;            // (1,0) or (0,1), in texels
// ONE SIGMA PER BUCKET. Python blurs the routine lanes at HAZE_BLUR (1.9) and
// everything else at BLUR (1.5); a single sigma here left the haze - which
// carries the bulk of the plume, and is boosted 2.4x at composite - 21%
// sharper than the reference intends, hardening exactly the part that already
// reads as a solid object.
uniform vec4 uSigma;
layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
layout(location = 2) out vec4 o2;
layout(location = 3) out vec4 o3;
void main() {
  ivec2 px = ivec2(gl_FragCoord.xy);
  ivec2 st = ivec2(uStep);
  ivec2 lim = textureSize(uB0, 0) - 1;
  vec4 a0 = vec4(0.0), a1 = vec4(0.0), a2 = vec4(0.0), a3 = vec4(0.0);
  vec4 s2 = 2.0 * uSigma * uSigma, wsum = vec4(0.0);
  // +-6 rather than +-4: at devicePixelRatio 2 the widest sigma is ~1.9 px, so
  // a 4-tap half-kernel truncates at 2.1 sigma and clips 3.6% of the weight.
  for (int i = -6; i <= 6; i++) {
    vec4 w = exp(-vec4(float(i * i)) / s2);
    ivec2 q = clamp(px + st * i, ivec2(0), lim);
    a0 += texelFetch(uB0, q, 0) * w.x; a1 += texelFetch(uB1, q, 0) * w.y;
    a2 += texelFetch(uB2, q, 0) * w.z; a3 += texelFetch(uB3, q, 0) * w.w;
    wsum += w;
  }
  o0 = a0 / wsum.x; o1 = a1 / wsum.y; o2 = a2 / wsum.z; o3 = a3 / wsum.w;
}`;

export const COMPOSITE_VS = `#version 300 es
// One oversized triangle covering the viewport - cheaper than a quad, and no
// seam down the diagonal where two triangles would meet.
void main(){ vec2 p = vec2((gl_VertexID==1||gl_VertexID==3)?3.0:-1.0,
                           (gl_VertexID>=2)?3.0:-1.0);
             gl_Position = vec4(p,0.0,1.0); }`;

export const COMPOSITE_FS = `#version 300 es
precision highp float;
uniform sampler2D uB0, uB1, uB2, uB3;
uniform vec4 uGain;          // per-bucket group gain
uniform float uInkGain, uLevels, uAlphaFloor, uFeather, uSmokeAlpha;
uniform float uQuantLo, uQuantHi;
uniform vec2 uSize;
out vec4 frag;

// Deposited ink -> coverage, quantised: smooth gradients read as fog.
//
// The quantisation is the main source of flicker in the thin outer wisps. It
// snaps coverage to uLevels bands, so a pixel sitting near a band edge jumps
// by ~0.6/uLevels the moment anything moves. Inside the body that step is
// buried under a dozen overlapping puffs; out in a wisp, where one puff is the
// entire signal, it IS the picture, and the wisp strobes between two values.
//
// So the banding fades out with coverage: crisp where there is ink to carry
// it, smooth where the plume is only a suggestion. The ink language is set by
// the dense areas, and those are untouched.
float alphaOf(float ink, float gain) {
  float a = 1.0 - exp(-ink * gain);
  float q = floor(a * uLevels) / uLevels;
  float banded = q + (a - q) * 0.4;
  return mix(a, banded, smoothstep(uQuantLo, uQuantHi, a));
}
void main() {
  ivec2 px = ivec2(gl_FragCoord.xy);
  vec4 b[4];
  b[0] = texelFetch(uB0, px, 0); b[1] = texelFetch(uB1, px, 0);
  b[2] = texelFetch(uB2, px, 0); b[3] = texelFetch(uB3, px, 0);

  // COVERAGE IS A UNION, NOT A SUM.
  //
  // Python accumulates dens += a over its 38 lanes and then clips at 1, and
  // the first port copied that. Adding coverages over-counts badly - two
  // layers at 0.6 each cover 0.84 of a pixel, not 1.2 - so over the dense part
  // of the plume the sum runs to 27, and everything above 1 lands on the same
  // flat, fully opaque value. Measured on a mid-year window that is 20.8% of
  // all inked pixels: a fifth of the plume is a perfectly flat slab with a
  // hard contour where the sum crosses 1, because clamp has a discontinuous
  // derivative there. That slab is a solid ribbon down the spine of the plume
  // with soft smoke around it - which is exactly what it looks like.
  //
  // 1 - prod(1-a) is the real union. It approaches 1 asymptotically and never
  // clips, so the body keeps its internal gradient instead of flattening. On
  // this renderer it is also EXACT for all 38 lanes, not just for these four
  // buckets: a bucket's alpha is already 1-prod(1-a_lane) over the lanes
  // inside it, so multiplying the four transmittances multiplies all 38.
  // Same window: pixels pinned at 1.0 drop from 20.8% to 6.1%.
  vec3 acc = vec3(0.0); float trans = 1.0;
  for (int i = 0; i < 4; i++) {
    float ink = b[i].a;
    if (ink <= 0.0) continue;
    float a = alphaOf(ink, uInkGain * uGain[i]);
    vec3 col = b[i].rgb / max(ink, 1e-6);
    acc = acc * (1.0 - a) + col * a;      // back to front
    trans *= (1.0 - a);
  }
  float cover = clamp(1.0 - trans, 0.0, 1.0);

  // NOTE alpha here is exact, not an approximation of Python's per-lane
  // compositing. alpha_of is 1-exp(-ink*g), so summing ink inside a bucket and
  // taking alpha once gives 1-exp(-sum) = 1-prod(exp(-ink_i)) = 1-prod(1-a_i),
  // which is precisely what compositing those lanes one at a time produces.
  // Only the quantisation step and the colour average are approximated.
  // A hard floor makes faint pixels pop in and out as they cross it. Easing
  // the bottom of the ramp gives the same cutoff with a zero derivative at the
  // knee, so a wisp fades rather than blinking.
  float t = (cover - uAlphaFloor) / (1.0 - uAlphaFloor);
  float al = clamp(t, 0.0, 1.0) * smoothstep(0.0, 0.14, t);
  // feather the border so the plate does not end on a hard edge
  vec2 fxy = clamp(min(gl_FragCoord.xy, uSize - gl_FragCoord.xy) / uFeather, 0.0, 1.0);
  al *= fxy.x * fxy.y * uSmokeAlpha;
  frag = vec4(acc, al);   // lane texture is RGBA8, so acc is already 0..1
}`;
