// Tunables and debug switches.
//
// The only import is nothing at all: everything here is a plain value, so this
// is the one file to open when adjusting how the plume behaves. Nothing in it
// reads the GL context or the manifest.
const Q = new URLSearchParams(location.search);
const num = (k, dflt) => (Q.has(k) ? parseFloat(Q.get(k)) : dflt);

// ------------------------------------------------------------------ motion ---

// 0 = use the manifest's window_days (30).
export const WINDOW_DAYS_OVERRIDE = 0;

// How fast the AR(1) shape walk advances while idle, in month-index units per
// second. This is the only thing that keeps accumulating when you stop: the
// window stays exactly where you scrolled to, and the SILHOUETTE goes on
// evolving. At 1 a month-step takes a second.
//
// The walk is finite but the index is reflected rather than clamped, so this
// can run as high as you like without the shape ever locking up.
export const IDLE_SHAPE = 1;

// Speed of the outward-travelling wave in the frame deformation, in s-units
// per second. This is what makes the plume read as FLOWING: the billows move
// toward the tail rather than pulsing in place.
export const FLOW_RATE = 0.5;

// Frame deformation strength - axis wander, envelope breathing, eddy drift.
export const BREATHE = 1.5;

// Curl-noise displacement amplitude, in px. Incoherent by nature, so it is the
// one term that reads as shimmer rather than as flow - keep it well under it.
export const TURB_PX = 0.1;
export const TURB_SPEED = 1;   // how fast the turbulence field streams outward

// ------------------------------------------------------------------- ink -----

// Smoke buffer resolution vs CSS px. ?res=N overrides it, which is how the GPU
// output gets compared against the Python renderer at plate resolution.
export const RES_SCALE = num('res', 0) || 1.0;

// How opaque the densest smoke is allowed to get. Below 1 the thickest part of
// the column still lets some of the bridge through, which is what stops it
// reading as a cut-out shape laid over the scene.
export const SMOKE_ALPHA = 0.9;

// Opacity of a puff's INTERIOR wash, as a multiple of the Python renderer's.
// The rim is untouched.
//
// A puff is drawn as a soft filled disc plus a broken arc around part of its
// edge. The fill is what makes a crowd of them read as a mass; the arc is what
// makes them read as brush marks. When the fill is at full strength the body
// of the plume saturates - every pixel lands at coverage ~1 - and all the
// internal density variation is crushed flat, so the only thing left moving is
// the silhouette. That is what reads as a FLAG rather than as smoke.
// Thinning the fill and leaving the rims alone re-opens the mid-tones inside
// the plume without softening its drawn edges.
export const BODY_ALPHA = 0.62;

// Coverage range over which the ink banding fades in. Below QUANT_LO the wisps
// are drawn with smooth alpha, which is what stops them strobing.
export const QUANT_LO = 0.01;
export const QUANT_HI = 0.30;

// --------------------------------------------------------------- the tail ---

// Length of the dissolve at the tail, in s units (s = 1 chimney, 0 oldest).
//
// The plume used to end at TAPER_S, a fade over the last 8% - about two days
// out of thirty - which is a cut rather than a dissipation: the column stops
// in a wedge at a fixed distance from the funnel, and with the widest part of
// the plume sitting right there, the eye reads that as the edge of the canvas.
// Spreading the same fade over ten times the distance lets the smoke thin away
// to nothing on its own, well before it reaches any boundary.
export const TAIL_DISSOLVE = 0.30;

// ROOM AROUND THE PLUME, in plate px (left, top, right, bottom).
//
// The plate is the fixed-size buffer the plume is drawn into, sized by the
// Python renderer to the traced plume plus a 100 px margin. Dispersion did not
// exist when that was measured: parcels now wander sideways and grow as they
// age, so about a fifth of the drawn puff area near the tail falls outside the
// plate and is clipped square by the edge of the buffer. This is extra room
// for it, added at draw time only - the shipped data is unchanged.
export const PLATE_MARGIN = { left: 200, top: 170, right: 60, bottom: 90 };

// ?nodisp=1 zeroes the amplitudes, for comparing against no dispersion
const off = Q.has('nodisp');

// DISPERSION at the tail (left end) - the oldest smoke in view.
// s is a date, so 1-s is travel time. These ramp in from DISPERSE_S0 down to
// s=0 and describe what travel time does to a parcel of smoke.
export const DISPERSE_S0 = 0.55;             // where dissipation starts
export const DISPERSE_SPREAD = off ? 0 : 0.62;  // lateral wander, half-width units
export const DISPERSE_GROW = off ? 0 : 1.10;    // parcels expand: +110% r at the tail
export const DISPERSE_FADE = off ? 0 : 0.42;    // and dilute: -42% ink
export const DISPERSE_BREAK = off ? 0 : 1.60;   // rims lose their edge

// BREAK-UP: where the plume stops being one connected sheet.
//
// The four DISPERSE_* terms above widen and thin a continuous mass, and a mass
// thinned evenly reads as cloth rather than as gas. This is the separate thing
// that makes it gaseous: whole clusters detach, with clear air between them.
// It is one noise field in (day, t) that every fragment of every puff samples
// at the point it covers, so overlapping puffs agree and a hole is a hole.
// Indexing by DATE is what makes the tear travel with the smoke rather than
// the plume sliding behind a fixed stencil, and nothing reads the clock.
//
// BREAKUP_S0 is where it starts, in s units, measured from the chimney: 0.85
// means the smoke holds together for the first 15% of the plume and comes
// apart over the remaining 85%. Lower it to keep the column solid for longer.
export const BREAKUP_S0 = 0.85;
export const BREAKUP_AMT = off ? 0 : 0.45;   // fraction of the field removed at the tail
// Size of the holes, in noise cells. BREAKUP_DAY is along the plume - 0.45 is
// about one gap every two days, roughly 75 px - and BREAKUP_T across it, where
// 2.5 gives about six cells edge to edge.
export const BREAKUP_DAY = 0.45;
export const BREAKUP_T = 2.5;

// ------------------------------------------------------------------ debug ---
// Overrides for comparing renders under identical conditions:
//   ?band=1   force full ink banding everywhere (the pre-fix behaviour)
//   ?t=12.5   pin uTime, so turbulence and the travelling wave are frozen
//   ?fidx=97  pin the shape index
export const FORCE_BAND = Q.get('band') === '1';
export const PIN_TIME = Q.has('t') ? parseFloat(Q.get('t')) : null;
export const PIN_FIDX = Q.has('fidx') ? parseFloat(Q.get('fidx')) : null;
