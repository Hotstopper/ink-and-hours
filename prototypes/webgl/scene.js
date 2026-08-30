// Everything that is DOM rather than GL: where the parallax strips sit, where
// the locomotive sits on the deck, and where the smoke canvas has to be so its
// chimney lands on the funnel at any viewport size.
import { PLATE, scene, canvas, train } from './context.js';
import { RES_SCALE } from './config.js';
import { makeTargets } from './targets.js';

// Measured off the source artwork, not tunables: where the rail deck sits in
// the scene, where the locomotive's wheels sit in its own image, and where the
// funnel mouth is within it.
const DECK_HEIGHT = 0.588, WHEEL_CONTACT = 425 / 724, WHEEL_OVERLAP = 14.5;
const FUNNEL_U = 2035 / 2172, FUNNEL_V = 281 / 724;
const PLUME_WIDTH = 0.62;              // plume width as a fraction of the train's
const BACKGROUND_SPEED = 0.05, FOREGROUND_SPEED = 0.20;
const MAX_BUFFER_W = 2600;             // cap on the smoke buffer, in px
const MAX_DPR = 2;

// Parallax lag, as an exponential time constant in seconds. It used to be a
// flat 0.14 of the remaining distance per FRAME, which made the strips settle
// 2.4x faster on a 144 Hz display than on a 60 Hz one. This is the constant
// that reproduces the old feel at 60 Hz and holds it everywhere else.
const PARALLAX_TAU = 0.1105;

const mod = (a, b) => ((a % b) + b) % b;
const strips = [
  ['backgroundStrip', BACKGROUND_SPEED],
  ['waterStrip', FOREGROUND_SPEED],
  ['bridgeStrip', FOREGROUND_SPEED],
].map(([id, speed]) => {
  const node = document.getElementById(id);
  return { node, speed, tile: 1 };
});
const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)');

export let placed = { x: 0, y: 0, w: 0, h: 0, scale: 1 };
function placeSmoke() {
  const sr = scene.getBoundingClientRect(), tr = train.getBoundingClientRect();
  // scaled by the ORIGINAL plate width, so PLATE_MARGIN buys the canvas more
  // room around the plume rather than shrinking the plume to fit
  const scale = tr.width * PLUME_WIDTH / PLATE.baseW;
  const fx = tr.left - sr.left + tr.width * FUNNEL_U;
  const fy = tr.top - sr.top + tr.height * FUNNEL_V;
  placed = {
    x: fx - PLATE.cx * scale, y: fy - PLATE.cy * scale,
    w: PLATE.w * scale, h: PLATE.h * scale, scale,
  };
  canvas.style.left = placed.x + 'px'; canvas.style.top = placed.y + 'px';
  canvas.style.width = placed.w + 'px'; canvas.style.height = placed.h + 'px';

  // Render the plume at AT LEAST plate resolution and let CSS scale it down.
  // The puffs are 4-8 plate px across, so a buffer smaller than the plate
  // makes them sub-pixel and they alias into speckle rather than reading as
  // ink. Supersampling is what Python gets from SS=2, and it is also the only
  // thing that antialiases them, since the context is antialias:false.
  const cssW = Math.max(placed.w, 1);
  const dpr = Math.min(window.devicePixelRatio || 1, MAX_DPR) * RES_SCALE;
  const eff = Math.min(Math.max(dpr, PLATE.w / cssW), MAX_BUFFER_W / cssW);
  const W = Math.max(2, Math.round(placed.w * eff));
  const H = Math.max(2, Math.round(placed.h * eff));
  if (W !== canvas.width || H !== canvas.height) {
    canvas.width = W; canvas.height = H; makeTargets(W, H);
  }
}

export const bridgeTile = () => strips[2].tile;

export function measure() {
  for (const s of strips)
    s.tile = s.node.firstElementChild.getBoundingClientRect().width || 1;
  const baseline = scene.clientHeight * DECK_HEIGHT;
  const tr = train.getBoundingClientRect();
  train.style.top = (baseline - tr.height * WHEEL_CONTACT + WHEEL_OVERLAP) + 'px';
  placeSmoke();
}

// Parallax. Eased toward the scroll target rather than snapped, matching the
// plate page; the strips are the only thing that lags, since the smoke is
// driven by the window position directly.
let curTravel = 0;
export function updateStrips(travel, dt) {
  curTravel = reduceMotion.matches ? travel
    : curTravel + (travel - curTravel) * (1 - Math.exp(-dt / PARALLAX_TAU));
  for (const s of strips)
    s.node.style.transform =
      `translate3d(${-mod(curTravel * s.speed, s.tile)}px,0,0)`;
}
