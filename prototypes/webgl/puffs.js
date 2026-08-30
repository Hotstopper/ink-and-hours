// The puff buffer: 12 bytes per puff, uploaded once and never touched again.
import { gl, M } from './context.js';
import { pPuff } from './programs.js';

// name, components, type, byte offset within the stride
const ATTRS = [
  ['aDay', 1, gl.UNSIGNED_SHORT, 0],
  ['aT', 1, gl.SHORT, 2],
  ['aRfrac', 1, gl.UNSIGNED_SHORT, 4],
  ['aOff', 1, gl.UNSIGNED_BYTE, 6],
  ['aEm', 1, gl.UNSIGNED_BYTE, 7],
  ['aLane', 1, gl.UNSIGNED_BYTE, 8],
  ['aAng', 1, gl.UNSIGNED_BYTE, 9],
  ['aRank', 1, gl.UNSIGNED_BYTE, 10],
];

const vao = gl.createVertexArray();
let puffBuf = null;
export let puffCount = 0;
let bound = [];       // the ATTRS that the linked program actually kept

export function uploadPuffs(bytes) {
  if (puffBuf) gl.deleteBuffer(puffBuf);
  puffBuf = gl.createBuffer();
  gl.bindVertexArray(vao);
  gl.bindBuffer(gl.ARRAY_BUFFER, puffBuf);
  gl.bufferData(gl.ARRAY_BUFFER, bytes, gl.STATIC_DRAW);
  bound = [];
  for (const [name, size, type, off] of ATTRS) {
    const loc = gl.getAttribLocation(pPuff, name);
    if (loc < 0) continue;
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribDivisor(loc, 1);   // one set of values per puff, not per vertex
    bound.push([loc, size, type, off]);
  }
  gl.bindVertexArray(null);
  gl.bindBuffer(gl.ARRAY_BUFFER, null);
  puffCount = bytes.byteLength / M.stride;
}

// Point the attributes at the first puff of the window, and leave the VAO
// bound for the draw.
//
// The table is sorted by day, so a window is a contiguous sub-range and only
// ~80k of the 931k puffs need drawing. WebGL2 has no baseInstance parameter -
// drawArraysInstanced always starts at instance 0 - so the offset has to go
// into the attribute pointers themselves. Leaving it out drew the FIRST
// (last-first) puffs instead of the window's, which are days 0..n: every one
// of them lands outside [0,1] in s once you scroll past January and is culled,
// so the smoke simply vanished. It survived at the top of the page only
// because the window starts at day 0 there and the offset happens to be zero.
export function bindPuffRange(first) {
  gl.bindVertexArray(vao);
  gl.bindBuffer(gl.ARRAY_BUFFER, puffBuf);
  const base = first * M.stride;
  for (const [loc, size, type, off] of bound)
    gl.vertexAttribIPointer(loc, size, type, M.stride, base + off);
}
