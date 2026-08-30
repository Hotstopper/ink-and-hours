// Boot and the frame loop. Owns the scroll/idle state; everything it draws
// with lives in the sibling modules.
import {
  gl, M, PLATE, CHIMNEY, WINDOW_DAYS, NBUCKET, die,
  canvas, scene, journey, title, hud, legendMonth,
} from './context.js';
import * as CFG from './config.js';
import { pPuff, pComp, uP, uC } from './programs.js';
import { texFrame, texLane, routineMid } from './textures.js';
import { fbo, bucketTex, bufW, bufH, blurBuckets } from './targets.js';
import { uploadPuffs, bindPuffRange, puffCount } from './puffs.js';
import { NZ, eddyFlat, coreT, deform } from './plume-frame.js';
import { placed, bridgeTile, measure, updateStrips } from './scene.js';

const { IDLE_SHAPE, TURB_PX, SMOKE_ALPHA, QUANT_LO, QUANT_HI,
  FORCE_BAND, PIN_TIME, PIN_FIDX } = CFG;

const LAST_DAY = M.n_days - 1;
const IDLE_AFTER_MS = 120;     // no scroll for this long and the window holds
const TRAVEL_TILES = 20;       // bridge tiles the strips cross over the year
const HUD_EVERY_MS = 500;
// Beyond this a frame is a tab-switch or a stall, not a slow machine. Clamped
// only to survive that, not to cap the frame time: at 0.05 anything under
// 20 fps advanced shapeDrift in slow motion, so the plume evolved at a
// fraction of the intended speed on weak hardware.
const MAX_DT = 0.25;

let scrollDay = WINDOW_DAYS, shapeDrift = 0, travel = 0;
let lastT = 0, lastScroll = 0;
let frames = 0, fpsT = 0, drawn = 0, lastLabel = '';

// ------------------------------------------------------------------ input ---

function onScroll() {
  const span = Math.max(1, journey.offsetHeight - scene.clientHeight);
  const p = Math.min(1, Math.max(0, -journey.getBoundingClientRect().top / span));
  // the window END walks from the first full window to the last day
  scrollDay = WINDOW_DAYS + p * (LAST_DAY - WINDOW_DAYS);
  travel = p * bridgeTile() * TRAVEL_TILES;
  title.style.opacity = String(Math.max(0, 1 - p * 5));
  lastScroll = performance.now();   // shapeDrift persists: the plume has evolved
}

// A resize re-measures the strip tiles, and the parallax travel is expressed
// in those tiles, so it has to be recomputed with them. Browsers do generally
// emit a scroll event alongside a resize that moves the scroll extent, which
// would recompute it anyway - this makes the resize path correct on its own
// rather than dependent on that.
function onResize() {
  measure();
  onScroll();
}

function monthLabel(day) {
  let cur = M.months[0];
  for (const m of M.months) if (m.day <= day) cur = m;
  return cur.label;
}

// --------------------------------------------------------------- uniforms ---

// Everything the puff and composite programs need that does not change between
// frames. Uniform state lives on the program object, so this is set once at
// boot and survives every useProgram after it.
function setStaticUniforms() {
  gl.useProgram(pPuff);
  // the plate GROWN by PLATE_MARGIN, so dispersed smoke has room to spread
  // into instead of being clipped square by the edge of the buffer
  gl.uniform2f(uP.uOrigin, PLATE.ox, PLATE.oy);
  gl.uniform2f(uP.uPlate, PLATE.w, PLATE.h);
  gl.uniform2f(uP.uChimney, CHIMNEY[0], CHIMNEY[1]);
  gl.uniform1f(uP.uWindowDays, WINDOW_DAYS);
  gl.uniform1f(uP.uRoutineMid, routineMid);
  gl.uniform1f(uP.uTurb, TURB_PX);
  gl.uniform4f(uP.uDisperse, CFG.DISPERSE_S0, CFG.DISPERSE_SPREAD,
    CFG.DISPERSE_GROW, CFG.DISPERSE_FADE);
  gl.uniform1f(uP.uDispBreak, CFG.DISPERSE_BREAK);
  gl.uniform4f(uP.uBreakup, CFG.BREAKUP_S0, CFG.BREAKUP_AMT,
    CFG.BREAKUP_DAY, CFG.BREAKUP_T);
  gl.uniform1f(uP.uDayPx, M.arc_px / WINDOW_DAYS);
  gl.uniform1f(uP.uBodyAlpha, CFG.BODY_ALPHA);
  gl.uniform1f(uP.uTailDissolve, CFG.TAIL_DISSOLVE);
  gl.uniform1f(uP.uQDay, M.quant.day); gl.uniform1f(uP.uQT, M.quant.t);
  gl.uniform1f(uP.uQRfrac, M.quant.rfrac); gl.uniform1f(uP.uQOff, M.quant.off);
  gl.uniform1f(uP.uHwRef, M.hw_ref); gl.uniform1f(uP.uSurplus, M.surplus);
  gl.uniform1f(uP.uRScale, M.r_scale);

  gl.useProgram(pComp);
  const g = M.group_gain;
  gl.uniform4f(uC.uGain, g.bg, g.bg, g.fam, g.hi);
  gl.uniform1f(uC.uInkGain, M.ink_gain);
  gl.uniform1f(uC.uLevels, M.levels);
  gl.uniform1f(uC.uAlphaFloor, M.alpha_floor);
  gl.uniform1f(uC.uSmokeAlpha, SMOKE_ALPHA);
  gl.uniform1f(uC.uQuantLo, FORCE_BAND ? -1.0 : QUANT_LO);
  gl.uniform1f(uC.uQuantHi, FORCE_BAND ? -0.5 : QUANT_HI);
  gl.useProgram(null);
}

// ------------------------------------------------------------------ passes ---

// Every puff in the window, into four additive buckets. Returns how many
// instances it issued, for the HUD.
function drawPuffs(windowEnd, time) {
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.viewport(0, 0, bufW, bufH);
  gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
  gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE);
  gl.useProgram(pPuff);
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, texFrame);
  gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, texLane);
  gl.uniform4fv(uP.uEddies, eddyFlat);   // refreshed by deform() each frame
  gl.uniform1f(uP.uCoreT, coreT);        // likewise
  gl.uniform1f(uP.uWindowEnd, windowEnd);
  gl.uniform1f(uP.uTime, time);

  // only the days inside the window are bound, so the draw is ~80k instances
  // out of 931k rather than the whole year
  const d0 = Math.max(0, Math.floor(windowEnd - WINDOW_DAYS));
  const d1 = Math.max(d0, Math.min(LAST_DAY, Math.ceil(windowEnd)));
  const first = M.day_start[d0];
  const last = M.day_start[d1] + M.day_count[d1];
  const count = Math.max(0, last - first);
  bindPuffRange(first);
  gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, count);
  gl.bindVertexArray(null);
  return count;
}

// alpha_of per bucket, composited back to front onto the canvas.
function composite() {
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.viewport(0, 0, canvas.width, canvas.height);
  gl.disable(gl.BLEND);
  gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
  gl.useProgram(pComp);
  for (let i = 0; i < NBUCKET; i++) {
    gl.activeTexture(gl.TEXTURE0 + i);
    gl.bindTexture(gl.TEXTURE_2D, bucketTex[i]);
  }
  // both depend on the canvas size, which a resize changes under us
  gl.uniform1f(uC.uFeather, M.feather * placed.scale * (canvas.width / placed.w));
  gl.uniform2f(uC.uSize, canvas.width, canvas.height);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
}

// -------------------------------------------------------------- the frame ---

function draw(now) {
  const time = PIN_TIME !== null ? PIN_TIME : now * 0.001;
  const dt = Math.min(MAX_DT, (now - lastT) * 0.001 || 0.016);
  lastT = now;

  // IDLE. The window does NOT move: where you scrolled to is the month you
  // are looking at, and it stays that month for as long as you sit there.
  //
  // An earlier version advanced the window while idle, on the reasoning that
  // s is a date and so nothing can travel down the plume unless the window
  // moves under it. That does produce transport, but it also silently walks
  // the date away from wherever you stopped - a behaviour nobody asked for.
  // A chimney in steady state does not look like that anyway: the plume holds
  // its shape and the motion is all internal.
  //
  // So idle motion is FLOW_RATE (the deformation's outward-travelling wave),
  // IDLE_SHAPE (the silhouette continuing to evolve) and TURB_PX (interior
  // roil). None of the three touch which days are in view.
  const idle = (now - lastScroll) > IDLE_AFTER_MS;
  if (idle) shapeDrift += IDLE_SHAPE * dt;
  const windowEnd = scrollDay;

  updateStrips(travel, dt);

  // The shape index comes from WHERE the window is, so scrolling through the
  // year walks the same twelve silhouettes the month plates had - just
  // continuously. The window's centre drives it, not its edge. No clamp:
  // plume-frame reflects an out-of-range index back into the walk, so this can
  // run as far as IDLE_SHAPE takes it.
  const monthsPerDay = 12 / M.n_days;
  const fidx = PIN_FIDX !== null ? PIN_FIDX
    : NZ.first_index + (windowEnd - WINDOW_DAYS * 0.5) * monthsPerDay + shapeDrift;
  deform(fidx, time);

  drawn = drawPuffs(windowEnd, time);
  blurBuckets();     // smear deposits into a wash before they are quantised
  composite();

  const lbl = monthLabel(windowEnd);
  if (lbl !== lastLabel) { legendMonth.textContent = lbl; lastLabel = lbl; }

  if (window.__freeze) { window.__frozen = true; return; }
  frames++;
  if (now - fpsT > HUD_EVERY_MS) {
    hud.textContent =
      `${(frames * 1000 / (now - fpsT)).toFixed(0)} fps   ${(drawn / 1000).toFixed(0)}k puffs   `
      + `day ${windowEnd.toFixed(1)}/${LAST_DAY}${idle ? '   idle' : ''}`;
    frames = 0; fpsT = now;
  }
  requestAnimationFrame(draw);
}

// a handle for poking at the render targets from the console / a test harness
window.__smoke = {
  gl, M,
  get fbo() { return fbo; }, get tex() { return bucketTex; },
  get w() { return bufW; }, get h() { return bufH; },
  get count() { return puffCount; },
};

fetch('../data/' + M.bin)
  .then(r => { if (!r.ok) throw new Error(r.status + ' ' + r.statusText); return r.arrayBuffer(); })
  .then(buf => {
    uploadPuffs(buf);
    setStaticUniforms();
    measure();
    addEventListener('scroll', onScroll, { passive: true });
    addEventListener('resize', onResize);
    onScroll();
    document.body.classList.add('ready');
    requestAnimationFrame(t => { lastT = t; fpsT = t; draw(t); });
  })
  .catch(e => die('Could not load ' + M.bin + ' (' + e.message + ').<br>'
    + 'This prototype reads a binary buffer and ES modules, so it needs a '
    + 'server:<br><code>./serve.py</code>'));
