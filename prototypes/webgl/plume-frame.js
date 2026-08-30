// A port of plume_noise.py, evaluated CONTINUOUSLY.
//
// The month renderer deformed six things per month - the flow axis, the dense
// spine's position across the section, both envelope edges, the eddy centres,
// and the phase of the billow lobes - as an AR(1) walk keyed to an absolute
// month index. That is what gave each plate its own silhouette while keeping
// consecutive months drifting rather than flickering.
//
// The first version of this file replaced all of it with a small time-varying
// wobble of the axis and envelope. Two things went wrong. The eddies never
// moved, so the characteristic curls stayed pinned and every window rendered
// the same base shape - July looked like January. And because the only input
// was the clock, nothing about the picture depended on WHERE you had scrolled.
//
// So the walk is back, in full, with two changes:
//
//   * it is sampled at a fractional index taken from the window position, so
//     the year's twelve silhouettes become one that evolves as you scroll
//   * the harmonic phases advance with time as sin(2*pi*k*(s + c*t)), a wave
//     travelling toward s=0 - away from the funnel. Billows visibly move
//     outward, which is what reads as FLOW rather than as flicker
//
// This runs on the CPU once per frame, for all 512 frame samples, so it holds
// no per-frame allocations: every scratch buffer below is filled in place.
import { gl, M, C, MAX_EDDIES, die } from './context.js';
import { BREATHE, FLOW_RATE } from './config.js';
import { texFrame, packFrame, FRAME_TEXELS } from './textures.js';

export const NZ = M.noise;
const NH = NZ.harmonics.length;         // low harmonics per deformed field
const NE = M.eddies.length;
const HS = NH * 2;                      // amplitude+phase per harmonic

if (NE > MAX_EDDIES)
  die(`The shader holds ${MAX_EDDIES} eddies; the manifest has ${NE}.`);

// uEddies[8] in the vertex shader: cx, cy, radius, sense. Slots past NE stay
// zero, which the shader's Gaussian weights read as no influence.
export const eddyFlat = new Float32Array(MAX_EDDIES * 4);
export let coreT = C.CORE_T;

// The frame texture's staging buffer, seeded with the undeformed trace so a
// read before the first deform() is still a valid plume.
const frameBuf = packFrame(M.frame, new Float32Array(FRAME_TEXELS));

// Interpolated AR(1) coefficients for this frame, one buffer per deformed
// field. lerpCoeffs fills them; nothing else writes them.
const cAx = new Float64Array(HS), cSp = new Float64Array(HS);
const cEu = new Float64Array(HS), cEl = new Float64Array(HS);
const cSc = new Float64Array(3), cEd = new Float64Array(NE * 4);
const eddyS = new Float64Array(NE);     // where each eddy sits along s

// Map an unbounded index onto the shipped walk by REFLECTING at both ends.
//
// The walk is finite - build_puff_table ships a fixed number of AR(1) states -
// and the shape index used to be clamped to the last one. While idle the index
// advances on its own, so it would reach the end and the silhouette would stop
// evolving for good. Raising IDLE_SHAPE only made it die sooner, which is why
// turning that knob up appeared to do nothing after a few seconds: at 10 a
// sixty-state walk is used up in six.
//
// Reflecting instead of clamping makes the index unbounded. It walks to the
// end of the sequence, then back down it, forever. A wrap would jump; a
// reflection is continuous, and one plausible plume shape follows another
// whichever direction the walk is travelling.
function reflectIndex(u, span) {
  if (span <= 0) return 0;
  const period = 2 * span;
  let x = u % period;
  if (x < 0) x += period;
  return x > span ? period - x : x;
}

// An AR(1) walk is only defined at integers, and a linear ramp between two
// states shows up as a kink in the motion, so the blend is smoothstepped.
function lerpCoeffs(arr, stride, i0, i1, g, out) {
  const a = i0 * stride, b = i1 * stride;
  for (let k = 0; k < stride; k++) out[k] = arr[a + k] * (1 - g) + arr[b + k] * g;
  return out;
}

// plume_noise._field: a sum of low harmonics, normalised to peak 1
function field(co, s, travel) {
  let v = 0;
  for (let j = 0; j < NH; j++)
    v += NZ.harm_amp[j] * co[j * 2]
      * Math.sin(2 * Math.PI * NZ.harmonics[j] * (s + travel) + co[j * 2 + 1]);
  return v;
}
function fieldNorm(co, travel) {
  let m = 1e-9;
  for (let i = 0; i < 64; i++) m = Math.max(m, Math.abs(field(co, i / 63, travel)));
  return m;
}

// 0 at the funnel, rising to 1 once the plume is clear of it - the plume is
// bolted to the chimney and must not wander at s=1
function anchor(s) {
  const u = Math.min(1, Math.max(0, (1 - s) / NZ.anchor_s));
  return u * u * (3 - 2 * u);
}

const tanh = Math.tanh;
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

// add_lobes_e's three bumps per eddy - the billow and its two sub-lobes - as
// [amplitude, half-extent along s, phase offset]. Hoisted and flattened: the
// envelope loop below runs this 512 x NE times a frame, so building the spec
// there cost 12k throwaway arrays a frame.
const LOBE_BUMPS = Float64Array.of(
  1.0, M.lobes.w, 0.0,
  M.lobes.sub[0], M.lobes.sub[1], +M.lobes.sub[1] * 1.7,
  M.lobes.sub[0], M.lobes.sub[1], -M.lobes.sub[1] * 1.7,
);
const N_BUMPS = LOBE_BUMPS.length / 3;

export function deform(fidx, time) {
  const A = NZ.amp, N = M.frame_n, L = M.lobes, F = M.frame;
  const u = reflectIndex(fidx - NZ.first_index, NZ.n - 1);
  const lo = clamp(Math.floor(u), 0, NZ.n - 2);
  const f = clamp(u - lo, 0, 1);
  const g = f * f * (3 - 2 * f);
  lerpCoeffs(NZ.axis, HS, lo, lo + 1, g, cAx);
  lerpCoeffs(NZ.spine, HS, lo, lo + 1, g, cSp);
  lerpCoeffs(NZ.env_up, HS, lo, lo + 1, g, cEu);
  lerpCoeffs(NZ.env_lo, HS, lo, lo + 1, g, cEl);
  lerpCoeffs(NZ.scal, 3, lo, lo + 1, g, cSc);
  lerpCoeffs(NZ.eddy, NE * 4, lo, lo + 1, g, cEd);

  const travel = time * FLOW_RATE * BREATHE;
  const nAx = fieldNorm(cAx, travel), nSp = fieldNorm(cSp, travel);
  const nEu = fieldNorm(cEu, travel), nEl = fieldNorm(cEl, travel);

  // eddies drift, grow and change roll strength; the lobes below follow them
  for (let j = 0; j < NE; j++) {
    const src = M.eddies[j], e = j * 4;
    eddyFlat[e + 0] = src[0] + tanh(cEd[e + 0]) * A.eddy_px * BREATHE;
    eddyFlat[e + 1] = src[1] + tanh(cEd[e + 1]) * A.eddy_px * BREATHE;
    eddyFlat[e + 2] = src[2] * (1 + tanh(cEd[e + 2]) * A.eddy_rad * BREATHE);
    eddyFlat[e + 3] = src[3] * (1 + tanh(cEd[e + 3]) * A.eddy_sense * BREATHE);
  }
  coreT = C.CORE_T + tanh(cSc[0]) * A.core_t_shift * BREATHE;
  const lobePhase = tanh(cSc[1]) * A.lobe_phase * BREATHE;

  // --- the deformed centreline, and the spine's position across the section -
  // Written straight into row 0 of the staging buffer, because the eddy search
  // below has to run against the DEFORMED axis, not the traced one.
  for (let i = 0; i < N; i++) {
    const s = i / (N - 1), b = i * 7, an = anchor(s) * BREATHE;
    const ax = field(cAx, s, travel) / nAx * A.axis_px * an;
    const sp = field(cSp, s, travel) / nSp * A.spine_t * an;
    frameBuf[i * 4 + 0] = F[b + 0] + F[b + 2] * ax;   // axis + normal*offset
    frameBuf[i * 4 + 1] = F[b + 1] + F[b + 3] * ax;
    frameBuf[i * 4 + 2] = F[b + 2];
    frameBuf[i * 4 + 3] = F[b + 3];
    frameBuf[(N + i) * 4 + 2] = clamp(F[b + 6] + sp, -0.9, 0.9);
    frameBuf[(N + i) * 4 + 3] = 0;
  }

  // Where each eddy sits along s, so its lobe can be placed. render_puff_plume
  // .add_lobes_e is handed the axis AFTER the month's wander is applied and
  // takes s at the nearest sample of it; searching the traced axis instead put
  // the billows a few samples off wherever the flow axis had moved.
  for (let j = 0; j < NE; j++) {
    const ex = eddyFlat[j * 4 + 0], ey = eddyFlat[j * 4 + 1];
    let best = Infinity, bi = 0;
    for (let i = 0; i < N; i++) {
      const dx = frameBuf[i * 4 + 0] - ex, dy = frameBuf[i * 4 + 1] - ey;
      const d = dx * dx + dy * dy;
      if (d < best) { best = d; bi = i; }
    }
    eddyS[j] = bi / (N - 1) + lobePhase;
  }

  // --- the envelope: the traced width, breathed, then bulged into billows ---
  for (let i = 0; i < N; i++) {
    const s = i / (N - 1), b = i * 7, an = anchor(s) * BREATHE;
    const eu = 1 + field(cEu, s, travel) / nEu * A.env_scale * an;
    const el = 1 + field(cEl, s, travel) / nEl * A.env_scale * an;

    // add_lobes_e: billow bulges at the (now drifting) eddy centres. The lower
    // edge gets the same bumps scaled by LOBE_LO/LOBE_UP, so the spine stays
    // comparatively tight while the top of the plume rolls.
    let up = 0;
    for (let j = 0; j < NE; j++) {
      for (let k = 0; k < N_BUMPS; k++) {
        const amp = LOBE_BUMPS[k * 3], wid = LOBE_BUMPS[k * 3 + 1];
        const d = (s - (eddyS[j] + LOBE_BUMPS[k * 3 + 2])) / wid;
        up += amp * 0.5 * (1 + Math.cos(Math.PI * clamp(d, -1, 1)));
      }
    }
    const dn = up * (L.lo / L.up);
    const o = (N + i) * 4;
    frameBuf[o + 0] = F[b + 4] * eu * (1 + L.up * up);   // envUp
    frameBuf[o + 1] = F[b + 5] * el * (1 + L.up * dn);   // envLo
  }

  // Unit 0 is the frame's own slot in the puff pass; naming it keeps this from
  // clobbering whichever binding the previous pass happened to leave active.
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, texFrame);
  gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, N, 2, gl.RGBA, gl.FLOAT, frameBuf);
}
