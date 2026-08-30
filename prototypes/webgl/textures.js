// The two lookup textures the vertex shader reads: the traced frame sampled
// along s, and one colour per lane. Neither carries an activity name.
import { gl, M, die, texture2D } from './context.js';

// 512 x 2 RGBA32F: row 0 = axis.xy/normal.xy, row 1 = envUp/envLo/tc.
// Row-major with the two rows contiguous, which is the layout plume-frame.js
// rewrites in place every frame via texSubImage2D.
export const FRAME_TEXELS = M.frame_n * 2 * 4;

export function packFrame(vals, out = new Float32Array(FRAME_TEXELS)) {
  const N = M.frame_n;
  for (let i = 0; i < N; i++) {
    const b = i * 7, o0 = i * 4, o1 = (N + i) * 4;
    out[o0 + 0] = vals[b + 0]; out[o0 + 1] = vals[b + 1];
    out[o0 + 2] = vals[b + 2]; out[o0 + 3] = vals[b + 3];
    out[o1 + 0] = vals[b + 4]; out[o1 + 1] = vals[b + 5];
    out[o1 + 2] = vals[b + 6]; out[o1 + 3] = 0;
  }
  return out;
}

export const texFrame = texture2D(gl.RGBA32F, M.frame_n, 2,
  gl.RGBA, gl.FLOAT, packFrame(M.frame));

// 64 x 2 RGBA8: row 0 = base colour + routine flag, row 1 = highlight colour.
// The width is the shader's texelFetch domain, not the lane count.
const LANE_TEX_W = 64;

export const texLane = (() => {
  if (M.lanes.length > LANE_TEX_W)
    die(`The lane texture holds ${LANE_TEX_W} lanes; the manifest has ${M.lanes.length}.`);
  const a = new Uint8Array(LANE_TEX_W * 2 * 4);
  M.lanes.forEach((L, i) => {
    const o0 = i * 4, o1 = (LANE_TEX_W + i) * 4;
    a[o0 + 0] = L.base[0]; a[o0 + 1] = L.base[1]; a[o0 + 2] = L.base[2];
    a[o0 + 3] = L.routine ? 255 : 0;
    a[o1 + 0] = L.hi[0]; a[o1 + 1] = L.hi[1]; a[o1 + 2] = L.hi[2];
  });
  return texture2D(gl.RGBA8, LANE_TEX_W, 2, gl.RGBA, gl.UNSIGNED_BYTE, a);
})();

// Which routine lane splits the two haze buckets - the median one, so the
// back-to-front split lands mid-plume rather than at an edge.
const routineRanks = M.lanes.map((L, i) => (L.routine ? i : -1)).filter(i => i >= 0);
export const routineMid = routineRanks.length
  ? routineRanks[Math.floor(routineRanks.length / 2)] : 0;
