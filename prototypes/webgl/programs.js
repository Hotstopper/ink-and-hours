// Shader compilation, and the @@NAME@@ substitution that carries the Python
// renderer's constants into GLSL.
import { gl, M, C, NBUCKET, die } from './context.js';
import { TURB_SPEED } from './config.js';
import { VS, FS, BLUR_FS, COMPOSITE_VS, COMPOSITE_FS } from './shaders.js';

function subst(src) {
  const wa = C.WOBBLE_AMP, wh = C.WOBBLE_HARMONICS;
  const map = {
    FRAME_N: M.frame_n.toFixed(1), SWIRL: (C.SWIRL || 0).toFixed(4),
    SOURCE_CALM_PX: C.SOURCE_CALM_PX.toFixed(2),
    MERGE_S0: C.MERGE_S0.toFixed(4), MERGE_POW: C.MERGE_POW.toFixed(4),
    MERGE_RADIUS: C.MERGE_RADIUS.toFixed(4), TAPER_S: C.TAPER_S.toFixed(4),
    R_MIN_PX: C.R_MIN_PX.toFixed(2), TURB_SPEED: TURB_SPEED.toFixed(4),
    CORE_FLOOR: C.CORE_FLOOR.toFixed(4), CORE_1F: (1 - C.CORE_FLOOR).toFixed(4),
    CORE_T: C.CORE_T.toFixed(4), CORE_SIGMA: C.CORE_SIGMA.toFixed(4),
    SRC_D0: C.SOURCE_DENSITY[0].toFixed(4),
    SRC_DD: (C.SOURCE_DENSITY[1] - C.SOURCE_DENSITY[0]).toFixed(4),
    SOURCE_INK: C.SOURCE_INK.toFixed(4),
    WA0: wa[0].toFixed(4), WA1: wa[1].toFixed(4), WA2: wa[2].toFixed(4),
    WH0: wh[0], WH1: wh[1], WH2: wh[2],
    BODY_FALLOFF: C.BODY_FALLOFF.toFixed(4), BODY_GAIN: C.BODY_GAIN.toFixed(4),
    RIM_LO: C.RIM_BAND[0].toFixed(4), RIM_HI: C.RIM_BAND[1].toFixed(4),
    RIM_ARC: C.RIM_ARC.toFixed(4), RIM_GAIN: C.RIM_GAIN.toFixed(4),
    RIM_BREAK: C.RIM_BREAK.toFixed(4),
    HAZE_RIM: C.HAZE_RIM.toFixed(4), HAZE_BREAK: C.HAZE_BREAK.toFixed(4),
    HL_RIM: C.HIGHLIGHT_RIM.toFixed(4), HL_BREAK: C.HIGHLIGHT_BREAK.toFixed(4),
    // Python scatters N sample points per puff and sums them; the shader
    // evaluates the same field once per fragment, so the per-sample weights
    // have to be multiplied back up by the sampling DENSITY to land on the
    // same ink. BODY_DENSITY is per px^2; the rim's is per px of radius
    // spread over an arc band, hence the 1/r.
    BODY_DENSITY: (3.2).toFixed(3), RIM_DENSITY: (13.0).toFixed(3),
    SS2: (4.0).toFixed(1),                  // SS=2 -> 4 subpixels per plate px
    // the rim band's area in units of r^2: RIM_ARC radians x its radial width
    RIM_BAND_AREA: (C.RIM_ARC * (C.RIM_BAND[1] - C.RIM_BAND[0])).toFixed(4),
  };
  return src.replace(/@@([A-Z0-9_]+)@@/g, (m, k) => (k in map ? String(map[k]) : m));
}

function compile(type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(s);
    console.error(log);
    die('Shader failed to compile: ' + log.split('\n')[0]);
  }
  return s;
}

function link(vsSrc, fsSrc) {
  const p = gl.createProgram();
  const vs = compile(gl.VERTEX_SHADER, vsSrc), fs = compile(gl.FRAGMENT_SHADER, fsSrc);
  gl.attachShader(p, vs); gl.attachShader(p, fs);
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) die(gl.getProgramInfoLog(p));
  // The program holds its own copy once linked; these would otherwise leak.
  gl.detachShader(p, vs); gl.detachShader(p, fs);
  gl.deleteShader(vs); gl.deleteShader(fs);
  return p;
}

// A uniform optimised out of a program looks up as null, and every gl.uniform*
// call on null is a defined no-op - so a name listed here that the shader has
// stopped using costs nothing but is also never noticed. Keep the lists honest.
const locations = (p, names) =>
  Object.fromEntries(names.map(n => [n, gl.getUniformLocation(p, n)]));

const BUCKET_SAMPLERS = Array.from({ length: NBUCKET }, (_, i) => 'uB' + i);

export const pPuff = link(subst(VS), subst(FS));
export const pComp = link(COMPOSITE_VS, COMPOSITE_FS);
export const pBlur = link(COMPOSITE_VS, BLUR_FS);

export const uP = locations(pPuff, [
  'uFrame', 'uLane', 'uEddies', 'uWindowEnd', 'uWindowDays', 'uTime', 'uTurb',
  'uOrigin', 'uPlate', 'uChimney', 'uRoutineMid', 'uCoreT',
  'uDisperse', 'uDispBreak', 'uBreakup', 'uDayPx', 'uBodyAlpha', 'uTailDissolve',
  'uQDay', 'uQT', 'uQRfrac', 'uQOff', 'uHwRef', 'uSurplus', 'uRScale',
]);
export const uC = locations(pComp, [
  ...BUCKET_SAMPLERS, 'uGain', 'uInkGain', 'uLevels', 'uAlphaFloor',
  'uFeather', 'uSize', 'uSmokeAlpha', 'uQuantLo', 'uQuantHi',
]);
export const uBl = locations(pBlur, [...BUCKET_SAMPLERS, 'uStep', 'uSigma']);

// Sampler-to-unit assignments never change: bucket i is always read from
// texture unit i, the frame from 0 and the lane table from 1. Binding the
// textures is per-frame; saying which unit to look in is not.
for (const [p, u] of [[pComp, uC], [pBlur, uBl]]) {
  gl.useProgram(p);
  BUCKET_SAMPLERS.forEach((n, i) => gl.uniform1i(u[n], i));
}
gl.useProgram(pPuff);
gl.uniform1i(uP.uFrame, 0);
gl.uniform1i(uP.uLane, 1);
gl.useProgram(null);
