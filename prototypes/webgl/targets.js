// Render targets and the blur.
//
// Four RGBA16F buckets are filled in ONE instanced pass via MRT, then blurred
// and composited back to front. Summing ink inside a bucket and taking alpha
// once is exact rather than approximate: alpha_of is 1-exp(-ink*g), so it
// equals 1-prod(1-a_i) - what compositing those lanes one at a time gives.
import { gl, M, PLATE, NBUCKET, die, texture2D } from './context.js';
import { pBlur, uBl } from './programs.js';

export let fbo = null, bucketTex = [], bufW = 0, bufH = 0;
let fboB = null, bucketTexB = [];   // the ping-pong half of the blur
const DRAW_BUFS = Array.from({ length: NBUCKET }, (_, i) => gl.COLOR_ATTACHMENT0 + i);

// Below this the blur kernel is narrower than a texel and the pass is a no-op;
// at exactly 0 it would also divide by zero in the shader.
const MIN_SIGMA = 0.35;

function makeMRT(w, h) {
  const f = gl.createFramebuffer(), tex = [];
  gl.bindFramebuffer(gl.FRAMEBUFFER, f);
  for (let i = 0; i < NBUCKET; i++) {
    const t = texture2D(gl.RGBA16F, w, h, gl.RGBA, gl.HALF_FLOAT, null);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, gl.TEXTURE_2D, t, 0);
    tex.push(t);
  }
  gl.drawBuffers(DRAW_BUFS);
  const st = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
  if (st !== gl.FRAMEBUFFER_COMPLETE) die('Framebuffer incomplete: 0x' + st.toString(16));
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  return [f, tex];
}

export function makeTargets(w, h) {
  if (fbo) {
    gl.deleteFramebuffer(fbo); bucketTex.forEach(t => gl.deleteTexture(t));
    gl.deleteFramebuffer(fboB); bucketTexB.forEach(t => gl.deleteTexture(t));
  }
  bufW = w; bufH = h;
  [fbo, bucketTex] = makeMRT(w, h);
  [fboB, bucketTexB] = makeMRT(w, h);
}

// Python blurs the SUPERSAMPLED buffer with sigma=BLUR before downsampling, so
// in plate units the sigma is BLUR/SS. Converting to this canvas keeps the
// wash the same physical softness at any resolution.
//
// Buckets 0 and 1 are the routine lanes - Python's HAZE layer - and it blurs
// those at HAZE_BLUR, wider than everything else. Shipping one sigma for all
// four left the densest part of the plume too crisp.
function blurSigma() {
  const k = bufW / PLATE.w / 2.0;
  return [M.haze_blur * k, M.haze_blur * k, M.blur * k, M.blur * k];
}

// Separable, and all four buckets go through in one pass each way via MRT:
// horizontal into the ping-pong pair, vertical back into the originals, so
// the result is always left in bucketTex whether or not the pass ran.
export function blurBuckets() {
  const sigma = blurSigma();
  if (Math.max(...sigma) < MIN_SIGMA) return;
  gl.disable(gl.BLEND);
  gl.useProgram(pBlur);
  gl.uniform4f(uBl.uSigma, ...sigma.map(s => Math.max(s, MIN_SIGMA)));
  for (const [src, dstFbo, sx, sy] of [[bucketTex, fboB, 1, 0],
                                       [bucketTexB, fbo, 0, 1]]) {
    gl.bindFramebuffer(gl.FRAMEBUFFER, dstFbo);
    gl.viewport(0, 0, bufW, bufH);
    for (let i = 0; i < NBUCKET; i++) {
      gl.activeTexture(gl.TEXTURE0 + i);
      gl.bindTexture(gl.TEXTURE_2D, src[i]);
    }
    gl.uniform2f(uBl.uStep, sx, sy);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }
}
