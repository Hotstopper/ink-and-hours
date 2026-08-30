// The shared singletons: the manifest, the DOM handles, and the GL context.
//
// ES modules are evaluated once, so importing these anywhere gets the same
// objects - which is what lets the other modules stay as small as they are.
// Nothing else in webgl/ calls getElementById or getContext.
import { WINDOW_DAYS_OVERRIDE, PLATE_MARGIN } from './config.js';

export const M = window.PUFF_TABLE;

const el = id => document.getElementById(id);
export const journey = el('journey');
export const scene = el('scene');
export const canvas = el('smoke');
export const train = el('train');
export const title = el('title');
export const hud = el('hud');
export const legendMonth = el('legendMonth');
export const loadingText = el('loadingText');

export function die(msg) {
  loadingText.outerHTML = '<p class="err">' + msg + '</p>';
  throw new Error(msg);
}
if (!M) die('puff-table-v1.js did not load. Run: .venv/bin/python scripts/build_puff_table.py');

// preserveDrawingBuffer costs a copy per frame but makes the canvas readable
// after the fact - which is what lets a still be exported, and what lets the
// test harness compare this renderer against the Python one.
export const gl = canvas.getContext('webgl2', {
  alpha: true, premultipliedAlpha: false,
  antialias: false, depth: false,
  preserveDrawingBuffer: true
});
if (!gl) die('This prototype needs WebGL2.');
if (!gl.getExtension('EXT_color_buffer_float'))
  die('This prototype needs EXT_color_buffer_float (float render targets).');

// Every texture here is a lookup table or a render target sampled by
// texelFetch, so they all want the same parameters: no filtering, no wrap.
// Sampling one with anything else would interpolate across unrelated rows.
export function texture2D(internalFormat, w, h, format, type, data) {
  const t = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, t);
  gl.texImage2D(gl.TEXTURE_2D, 0, internalFormat, w, h, 0, format, type, data);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  return t;
}

// The drawn plate: the manifest's, grown by PLATE_MARGIN so dispersed smoke
// near the tail has somewhere to go instead of being clipped by the buffer
// edge. ox/oy are the world coords of its top-left corner, cx/cy the chimney
// within it, and baseW the ORIGINAL width - the plume is scaled to the train
// by that, so adding margin gives the canvas more room without resizing the
// plume itself.
export const PLATE = {
  ox: M.origin[0] - PLATE_MARGIN.left,
  oy: M.origin[1] - PLATE_MARGIN.top,
  w: M.plate_size[0] + PLATE_MARGIN.left + PLATE_MARGIN.right,
  h: M.plate_size[1] + PLATE_MARGIN.top + PLATE_MARGIN.bottom,
  cx: M.chimney_in_plate[0] + PLATE_MARGIN.left,
  cy: M.chimney_in_plate[1] + PLATE_MARGIN.top,
  baseW: M.plate_size[0],
};

// World-space funnel mouth, for source_calm in the vertex shader.
export const CHIMNEY = [M.origin[0] + M.chimney_in_plate[0],
                       M.origin[1] + M.chimney_in_plate[1]];

export const WINDOW_DAYS = WINDOW_DAYS_OVERRIDE || M.window_days;
export const C = M.consts;
export const NBUCKET = 4;
// The vertex shader declares uEddies[8] and both eddy loops are unrolled over
// it, so a manifest with more would silently drop them.
export const MAX_EDDIES = 8;
