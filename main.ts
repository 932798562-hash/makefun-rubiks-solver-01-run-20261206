// A two-phase (Kociemba) Rubik's Cube solver, written for this entry. Version 5.
//
// v4 vs v3 (same search, same budgets in spirit, much less wall time): the
// phase-1 child lists are packed into single 32-bit keys (sort copies one int
// instead of five) and generated from per-last-face move lists; the phase-2
// corner coordinate is tracked incrementally down the phase-1 stack and the
// edge coordinates are replayed on scratch arrays, so a leaf's phase-2 search
// no longer rebuilds the cube; a min-over-slice corner table skips the replay
// outright for ~80% of leaves; the twist x flip pruning BFS uses bit shifts;
// stack frames are pooled in place instead of allocated per node; stage A's
// 19-move rung is capped at 75k nodes (every consequential 19-find on the
// practice set cost <= 59k); the harvest is capped at 2.8M nodes per instance
// (every harvest improvement on the practice set landed within 2.71M); the
// deep phase, which bought nothing on the practice set, is gone; and the
// deep-dive is capped to 7M nodes per instance (its only practice-set find
// landed 6.11M nodes in).
//
// v5 vs v4 (same search, bigger and better-aimed dive): the shared bank grows
// to 106M nodes and the deep-dive may use up to 80M of what the earlier
// stages leave, with per-instance caps of 8M/6M on the phase-2 = 6 pass and
// 40M on the phase-2 = 5 pass (whose own sub-budget is 62M). The phase-2 = 5
// pass serves candidates in order of increasing total phase-1 distance over
// their six frame variants: cubes sitting closest to G1 space are the ones
// most likely to hide a short deep-split solution, so the pass budget -
// which cannot cover every candidate - is spent where it pays best. On the
// December practice set this finds one move more on two instances (732,731
// vs 720,558); on the previous round's set it scores 771,040 vs 729,716.
//
// Like the classic two-phase method, phase 1 brings the cube into the subgroup
// G1 = <U, D, R2, F2, L2, B2> (orientations zero, middle-layer edges in the middle
// layer) and phase 2 finishes inside G1; both phases are IDA* searches over
// coordinates, guided by BFS pruning tables (slice x twist, slice x flip and
// twist x flip for phase 1; corner-permutation x slice-permutation and
// edge-permutation x slice-permutation for phase 2).
//
// The search runs in six frames: the cube conjugated by the three whole-cube
// rotations that move the U/D axis onto each of the three axes (conjugation =
// rotate the facelet string and rename the colours by the same rotation, so
// the centres stay home), each in both directions (the cube and its inverse).
// The two-phase split of a cube differs a lot between frames, and which frame
// hides the short solution is a lottery - so instead of v2's fixed schedule
// (a shallow sweep per frame, then one deep pass that could starve the lucky
// frame), every frame search here is a resumable explicit-stack IDA* that the
// driver advances in small node quanta, round-robin across frames (inverse
// frames at double rate) and across instances, all fed from one shared node
// bank with bursts concentrated on the longest incumbents. No explored work
// is ever discarded, and a frame that exhausts a length target is never
// served again for that cube. All budgets are node counters, never the
// clock, so every run is byte-for-byte deterministic.
//
// The cube's move definition is the competition subject's, as published in the
// kit's generator/subject/cube.mjs (itself cubejs's cubie model, MIT).
// Everything else - coordinates, tables, conjugation, search - is this entry's
// own code. Tables are built at startup; nothing is read from disk besides the
// instances, and no clock is consulted anywhere.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const DEBUG = false;

// ---------------------------------------------------------------------------
// Cubie model. A cube is four arrays: cp[8], co[8], ep[12], eo[12].
// Corners: URF UFL ULB UBR DFR DLF DBL DRB. Edges: UR UF UL UB DR DF DL DB FR FL BL BR.
// ---------------------------------------------------------------------------

const FACES = 'URFDLB';

// The six clockwise quarter turns as (cp, co, ep, eo) - the subject's move definition.
const BASIC = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // U
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // R
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] }, // F
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // D
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // L
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] }, // B
];

// The 18 moves (face * 3 + power, power 0/1/2 = quarter / half / counter-quarter).
const MOVES = [];
for (let f = 0; f < 6; f++) {
  let cur = { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] };
  for (let p = 0; p < 3; p++) {
    cur = multiply(cur, BASIC[f]);
    MOVES.push(cur);
  }
}

function multiply(a, b) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) { const j = b.cp[i]; cp[i] = a.cp[j]; co[i] = (a.co[j] + b.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { const j = b.ep[i]; ep[i] = a.ep[j]; eo[i] = (a.eo[j] + b.eo[i]) % 2; }
  return { cp, co, ep, eo };
}

function cloneCube(c) { return { cp: c.cp.slice(), co: c.co.slice(), ep: c.ep.slice(), eo: c.eo.slice() }; }

function applyInPlace(c, m) {
  const r = multiply(c, m);
  c.cp = r.cp; c.co = r.co; c.ep = r.ep; c.eo = r.eo;
  return c;
}

function identityCube() {
  return { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] };
}

function isSolvedCube(c) {
  for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  return true;
}

// Facelet string -> cubie cube (the subject's facelet layout).
const fIdx = (face, n) => 9 * FACES.indexOf(face) + n - 1;
const CORNER_FACELET = [
  [fIdx('U', 9), fIdx('R', 1), fIdx('F', 3)], [fIdx('U', 7), fIdx('F', 1), fIdx('L', 3)],
  [fIdx('U', 1), fIdx('L', 1), fIdx('B', 3)], [fIdx('U', 3), fIdx('B', 1), fIdx('R', 3)],
  [fIdx('D', 3), fIdx('F', 9), fIdx('R', 7)], [fIdx('D', 1), fIdx('L', 9), fIdx('F', 7)],
  [fIdx('D', 7), fIdx('B', 9), fIdx('L', 7)], [fIdx('D', 9), fIdx('R', 9), fIdx('B', 7)],
];
const EDGE_FACELET = [
  [fIdx('U', 6), fIdx('R', 2)], [fIdx('U', 8), fIdx('F', 2)], [fIdx('U', 4), fIdx('L', 2)], [fIdx('U', 2), fIdx('B', 2)],
  [fIdx('D', 6), fIdx('R', 8)], [fIdx('D', 2), fIdx('F', 8)], [fIdx('D', 4), fIdx('L', 8)], [fIdx('D', 8), fIdx('B', 8)],
  [fIdx('F', 6), fIdx('R', 4)], [fIdx('F', 4), fIdx('L', 6)], [fIdx('B', 6), fIdx('L', 4)], [fIdx('B', 4), fIdx('R', 6)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

function fromFacelets(s) {
  const c = identityCube();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    const col1 = s[CORNER_FACELET[i][(ori + 1) % 3]];
    const col2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
    const j = CORNER_COLOR.findIndex((cc) => cc[0] === s[CORNER_FACELET[i][ori]] && cc[1] === col1 && cc[2] === col2);
    c.cp[i] = j; c.co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]], b = s[EDGE_FACELET[i][1]];
    let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b);
    let o = 0;
    if (j < 0) { j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a); o = 1; }
    c.ep[i] = j; c.eo[i] = o;
  }
  return c;
}

// ---------------------------------------------------------------------------
// Whole-cube rotations, for the multi-axis frames. Each facelet is given a 3D
// position and an outward normal from the facelet tables above (x = R, y = U,
// z = F). A frame rotation R acts on a facelet string in two steps: move every
// sticker by R (position and normal), then rename every colour by R (the face
// whose direction R sends it to). The result is the conjugated cube, a legal
// state with the centres home; a solution found for it maps back by sending
// each move's face f to the face g with R(dir g) = dir f, powers unchanged.
// ---------------------------------------------------------------------------

const FACE_DIR = [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0], [0, 0, -1]]; // U R F D L B
const CORNER_POS = [[1, 1, 1], [-1, 1, 1], [-1, 1, -1], [1, 1, -1], [1, -1, 1], [-1, -1, 1], [-1, -1, -1], [1, -1, -1]];
const EDGE_POS = [[1, 1, 0], [0, 1, 1], [-1, 1, 0], [0, 1, -1], [1, -1, 0], [0, -1, 1], [-1, -1, 0], [0, -1, -1], [1, 0, 1], [-1, 0, 1], [-1, 0, -1], [1, 0, -1]];

const ROTS = [
  (v) => v,                   // U/D axis stays the phase-1 axis
  (v) => [v[1], -v[0], v[2]], // U/D axis -> R/L axis
  (v) => [v[0], -v[2], v[1]], // U/D axis -> F/B axis
];

const FRAMES = (() => {
  const key = (p, n) => p.join(',') + '|' + n.join(',');
  const geo = new Map();
  for (let i = 0; i < 8; i++) for (const idx of CORNER_FACELET[i]) geo.set(key(CORNER_POS[i], FACE_DIR[Math.floor(idx / 9)]), idx);
  for (let i = 0; i < 12; i++) for (const idx of EDGE_FACELET[i]) geo.set(key(EDGE_POS[i], FACE_DIR[Math.floor(idx / 9)]), idx);
  for (let f = 0; f < 6; f++) geo.set(key(FACE_DIR[f], FACE_DIR[f]), 9 * f + 4);
  const inv = new Array(54);
  for (const [k, idx] of geo) { const [p, n] = k.split('|').map((s) => s.split(',').map(Number)); inv[idx] = [p, n]; }
  return ROTS.map((R) => {
    const perm = new Array(54); // perm[target] = source
    for (let idx = 0; idx < 54; idx++) { const [p, n] = inv[idx]; perm[geo.get(key(R(p), R(n)))] = idx; }
    const color = new Array(54); // per character code: colour rename under R
    for (let f = 0; f < 6; f++) {
      const d = R(FACE_DIR[f]);
      for (let g = 0; g < 6; g++) if (FACE_DIR[g][0] === d[0] && FACE_DIR[g][1] === d[1] && FACE_DIR[g][2] === d[2]) color[FACES.charCodeAt(f)] = FACES[g];
    }
    const faceMap = new Array(6); // rotated-frame face -> original face
    for (let g = 0; g < 6; g++) {
      const d = R(FACE_DIR[g]);
      for (let f = 0; f < 6; f++) if (FACE_DIR[f][0] === d[0] && FACE_DIR[f][1] === d[1] && FACE_DIR[f][2] === d[2]) faceMap[f] = g;
    }
    return { perm, color, faceMap };
  });
})();

function conjugateString(s, frame) {
  let out = '';
  for (let t = 0; t < 54; t++) out += frame.color[s.charCodeAt(frame.perm[t])];
  return out;
}

// The inverse cube: solving it and inverting the solution solves the original.
function invertCube(c) {
  const inv = identityCube();
  for (let i = 0; i < 8; i++) { inv.cp[c.cp[i]] = i; inv.co[c.cp[i]] = (3 - c.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { inv.ep[c.ep[i]] = i; inv.eo[c.ep[i]] = c.eo[i]; }
  return inv;
}
function invertMoves(sol) {
  const out = [];
  for (let i = sol.length - 1; i >= 0; i--) {
    const m = sol[i], p = m % 3;
    out.push(m - p + (p === 1 ? 1 : 2 - p));
  }
  return out;
}

// Merge adjacent turns of the same face (powers add mod 4); only ever shortens.
function mergeMoves(sol) {
  const stack = [];
  for (const m of sol) {
    const face = Math.floor(m / 3), pow = [1, 2, 3][m % 3];
    const top = stack[stack.length - 1];
    if (top !== undefined && Math.floor(top / 3) === face) {
      stack.pop();
      const sum = ([1, 2, 3][top % 3] + pow) % 4;
      if (sum !== 0) stack.push(face * 3 + [0, 0, 1, 2][sum]);
    } else stack.push(m);
  }
  return stack;
}

// ---------------------------------------------------------------------------
// Coordinates.
// ---------------------------------------------------------------------------

const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
const BINOM = [];
for (let n = 0; n <= 12; n++) { BINOM.push([]); for (let k = 0; k <= 12; k++) BINOM[n].push(k === 0 ? 1 : n === 0 ? 0 : k > n ? 0 : BINOM[n - 1][k - 1] + BINOM[n - 1][k]); }

function twistCoord(c) { let t = 0; for (let i = 0; i < 7; i++) t = t * 3 + c.co[i]; return t; }
function flipCoord(c) { let t = 0; for (let i = 0; i < 11; i++) t = t * 2 + c.eo[i]; return t; }
function sliceCoord(c) {
  let rank = 0, k = 0;
  for (let i = 0; i < 12; i++) if (c.ep[i] >= 8) { k++; rank += BINOM[i][k]; }
  return rank;
}
const SLICE_SOLVED = 494; // positions {8,9,10,11}

function permRank(p) {
  const n = p.length; let rank = 0;
  for (let i = 0; i < n; i++) { let cnt = 0; for (let j = i + 1; j < n; j++) if (p[j] < p[i]) cnt++; rank += cnt * FACT[n - 1 - i]; }
  return rank;
}
// Rank of the first n entries of p (a permutation of 0..n-1).
function permRankN(p, n) {
  let rank = 0;
  for (let i = 0; i < n; i++) { let cnt = 0; for (let j = i + 1; j < n; j++) if (p[j] < p[i]) cnt++; rank += cnt * FACT[n - 1 - i]; }
  return rank;
}
// Rank of p[off..off+n), each entry minus 8 (slice-edge permutation).
function permRankOff(p, off, n) {
  let rank = 0;
  for (let i = 0; i < n; i++) { const a = p[off + i] - 8; let cnt = 0; for (let j = i + 1; j < n; j++) if (p[off + j] - 8 < a) cnt++; rank += cnt * FACT[n - 1 - i]; }
  return rank;
}
// Scratch edge arrays for runPhase2 (module-level, re-initialised per call).
let SEP = new Int32Array(12);
let TEP = new Int32Array(12);
function permUnrank(rank, n, base) {
  const avail = []; for (let i = 0; i < n; i++) avail.push(base + i);
  const p = new Array(n);
  for (let i = 0; i < n; i++) { const f = FACT[n - 1 - i]; const idx = Math.floor(rank / f); rank -= idx * f; p[i] = avail.splice(idx, 1)[0]; }
  return p;
}
function slicePositions(rank) {
  const pos = new Array(4);
  for (let k = 4; k >= 1; k--) {
    let p = k - 1; while (BINOM[p + 1][k] <= rank) p++;
    pos[k - 1] = p; rank -= BINOM[p][k];
  }
  return pos;
}

// ---------------------------------------------------------------------------
// Move tables over coordinates, built from representative cubies.
// ---------------------------------------------------------------------------

const N_TWIST = 2187, N_FLIP = 2048, N_SLICE = 495, N_PERM = 40320, N_SLICEPERM = 24;
// Phase 2 moves, as indices into MOVES: U U2 U' D D2 D' R2 F2 L2 B2.
const P2 = [0, 1, 2, 9, 10, 11, 4, 7, 13, 16];
const P2_FACE = [0, 0, 0, 3, 3, 3, 1, 2, 4, 5];

function buildMoveTables() {
  const twistMove = new Uint16Array(N_TWIST * 18);
  // Per-(slice, move) pruning-table row bases: sliceMove * 2187 / * 2048.
  // (Filled after sliceMove is built, below.)
  const flipMove = new Uint16Array(N_FLIP * 18);
  const sliceMove = new Uint16Array(N_SLICE * 18);
  const cornerMove = new Uint16Array(N_PERM * 10);
  const edgeMove = new Uint16Array(N_PERM * 10);
  const slicePermMove = new Uint8Array(N_SLICEPERM * 10);

  for (let t = 0; t < N_TWIST; t++) {
    const c = identityCube(); let x = t, sum = 0;
    for (let i = 6; i >= 0; i--) { c.co[i] = x % 3; sum += c.co[i]; x = Math.floor(x / 3); }
    c.co[7] = (3 - (sum % 3)) % 3;
    for (let m = 0; m < 18; m++) twistMove[t * 18 + m] = twistCoord(applyInPlace(cloneCube(c), MOVES[m]));
  }
  for (let t = 0; t < N_FLIP; t++) {
    const c = identityCube(); let sum = 0;
    for (let i = 0; i < 11; i++) { c.eo[i] = (t >> (10 - i)) & 1; sum += c.eo[i]; }
    c.eo[11] = sum % 2;
    for (let m = 0; m < 18; m++) flipMove[t * 18 + m] = flipCoord(applyInPlace(cloneCube(c), MOVES[m]));
  }
  for (let t = 0; t < N_SLICE; t++) {
    const pos = slicePositions(t);
    const c = identityCube(); const ep = new Array(12); let si = 0, oi = 0;
    const isPos = new Set(pos);
    for (let i = 0; i < 12; i++) ep[i] = isPos.has(i) ? 8 + si++ : oi++;
    c.ep = ep;
    for (let m = 0; m < 18; m++) sliceMove[t * 18 + m] = sliceCoord(applyInPlace(cloneCube(c), MOVES[m]));
  }
  const sliceBaseT = new Int32Array(N_SLICE * 18);
  const sliceBaseF = new Int32Array(N_SLICE * 18);
  for (let t = 0; t < N_SLICE; t++) for (let m = 0; m < 18; m++) {
    sliceBaseT[t * 18 + m] = sliceMove[t * 18 + m] * N_TWIST;
    sliceBaseF[t * 18 + m] = sliceMove[t * 18 + m] * N_FLIP;
  }
  for (let r = 0; r < N_PERM; r++) {
    const cp = permUnrank(r, 8, 0);
    const c1 = identityCube(); c1.cp = cp.slice();
    for (let k = 0; k < 10; k++) cornerMove[r * 10 + k] = permRank(applyInPlace(cloneCube(c1), MOVES[P2[k]]).cp);
    const ep8 = permUnrank(r, 8, 0);
    const c2 = identityCube(); c2.ep = [...ep8, 8, 9, 10, 11];
    for (let k = 0; k < 10; k++) { const after = applyInPlace(cloneCube(c2), MOVES[P2[k]]); edgeMove[r * 10 + k] = permRank(after.ep.slice(0, 8)); }
  }
  for (let r = 0; r < N_SLICEPERM; r++) {
    const sp = permUnrank(r, 4, 8);
    const c = identityCube(); c.ep = [0, 1, 2, 3, 4, 5, 6, 7, ...sp];
    for (let k = 0; k < 10; k++) { const after = applyInPlace(cloneCube(c), MOVES[P2[k]]); slicePermMove[r * 10 + k] = permRank(after.ep.slice(8).map((v) => v - 8)); }
  }
  // Full 18-move corner-permutation table, so the phase-1 stack can track
  // the phase-2 corner coordinate incrementally. (The edge coordinates
  // cannot be tracked this way: the phase-2 split of the edge permutation
  // into first-8 / slice-4 is only a permutation of 0..7 / 0..3 while the
  // cube is in G1, which the root of a phase-1 search is not. The leaf's
  // edge coordinates are computed in runPhase2 from the edge array
  // instead - see there.)
  const cornerPermMove18 = new Uint16Array(N_PERM * 18);
  for (let r = 0; r < N_PERM; r++) {
    const cp = permUnrank(r, 8, 0);
    const c1 = identityCube(); c1.cp = cp.slice();
    for (let m = 0; m < 18; m++) cornerPermMove18[r * 18 + m] = permRank(applyInPlace(cloneCube(c1), MOVES[m]).cp);
  }
  return { twistMove, flipMove, sliceMove, sliceBaseT, sliceBaseF, cornerMove, edgeMove, slicePermMove, cornerPermMove18 };
}

// ---------------------------------------------------------------------------
// Pruning tables: BFS distances in projected coordinate spaces.
// ---------------------------------------------------------------------------

function bfsPrune(size, start, step) {
  const dist = new Uint8Array(size).fill(255);
  const queue = new Int32Array(size);
  let head = 0, tail = 0;
  dist[start] = 0; queue[tail++] = start;
  while (head < tail) {
    const cur = queue[head++];
    const d = dist[cur] + 1;
    step(cur, (next) => { if (dist[next] === 255) { dist[next] = d; queue[tail++] = next; } });
  }
  return dist;
}

function buildPruning(T) {
  const pruneTS = bfsPrune(N_SLICE * N_TWIST, SLICE_SOLVED * N_TWIST + 0, (cur, emit) => {
    const slice = Math.floor(cur / N_TWIST), twist = cur % N_TWIST;
    for (let m = 0; m < 18; m++) emit(T.sliceMove[slice * 18 + m] * N_TWIST + T.twistMove[twist * 18 + m]);
  });
  const pruneFS = bfsPrune(N_SLICE * N_FLIP, SLICE_SOLVED * N_FLIP + 0, (cur, emit) => {
    const slice = Math.floor(cur / N_FLIP), flip = cur % N_FLIP;
    for (let m = 0; m < 18; m++) emit(T.sliceMove[slice * 18 + m] * N_FLIP + T.flipMove[flip * 18 + m]);
  });
  // Twist x flip: orientation-only lower bound, independent of the slice
  // tables. Inlined BFS (the generic bfsPrune's callback costs too much here).
  const pruneTF = new Uint8Array(N_TWIST * N_FLIP).fill(255);
  {
    const queue = new Int32Array(N_TWIST * N_FLIP);
    let head = 0, tail = 0;
    pruneTF[0] = 0; queue[tail++] = 0;
    while (head < tail) {
      const cur = queue[head++];
      const twist = cur >> 11, flip = cur & 2047;
      const tb = twist * 18, fb = flip * 18;
      const d = pruneTF[cur] + 1;
      for (let m = 0; m < 18; m++) {
        const nx = (T.twistMove[tb + m] << 11) + T.flipMove[fb + m];
        if (pruneTF[nx] === 255) { pruneTF[nx] = d; queue[tail++] = nx; }
      }
    }
  }
  const pruneCS = bfsPrune(N_PERM * N_SLICEPERM, 0, (cur, emit) => {
    const cp = Math.floor(cur / N_SLICEPERM), sp = cur % N_SLICEPERM;
    for (let k = 0; k < 10; k++) emit(T.cornerMove[cp * 10 + k] * N_SLICEPERM + T.slicePermMove[sp * 10 + k]);
  });
  const pruneES = bfsPrune(N_PERM * N_SLICEPERM, 0, (cur, emit) => {
    const ep = Math.floor(cur / N_SLICEPERM), sp = cur % N_SLICEPERM;
    for (let k = 0; k < 10; k++) emit(T.edgeMove[ep * 10 + k] * N_SLICEPERM + T.slicePermMove[sp * 10 + k]);
  });
  return { pruneTS, pruneFS, pruneTF, pruneCS, pruneES };
}

// ---------------------------------------------------------------------------
// Search. All budgets are node counters, never the clock.
// ---------------------------------------------------------------------------

const ABORT = { abort: true };
let T = null; // tables
let P = null; // pruning

// A transposition table for phase 2 only. Phase 2's state (corner perm, edge
// perm, slice perm) is the full cube state inside G1, so its verdict at a
// given remaining depth is a property of the state alone: an entry records a
// state whose subtree was searched to that depth without success, and meeting
// it again with no more depth prunes at once. Entries are written only when a
// subtree finishes (a budget abort unwinds past the write), so an entry never
// claims more than was actually searched, and entries stay valid all run.
// (Phase 1 cannot be memoised this way: its coordinates do not determine the
// state phase 2 starts from, so a phase-1 subtree's outcome depends on the
// path taken to reach it, not only on the coordinates.)
const TT_SIZE = 1 << 23;
const tt2Key = new Float64Array(TT_SIZE);
const tt2Depth = new Uint8Array(TT_SIZE);

// Per-depth scratch for phase-2 child generation (no per-node allocation).
// (Phase 1 keeps its child lists inside each resumable search object.)
const P2_SCRATCH = [];
for (let d = 0; d <= 24; d++) P2_SCRATCH.push(new Int32Array(10 * 5));
function hPhase1(twist, flip, slice) {
  const a = P.pruneTS[slice * N_TWIST + twist];
  const b = P.pruneFS[slice * N_FLIP + flip];
  const c = P.pruneTF[twist * N_FLIP + flip];
  return a > b ? (a > c ? a : c) : (b > c ? b : c);
}

// The phase-1 bound, but stops as soon as it exceeds cap (returning cap + 1):
// most children die on the first table, so the other lookups are usually saved.
function hPhase1Cap(twist, flip, slice, cap) {
  const a = P.pruneTS[slice * N_TWIST + twist];
  if (a > cap) return cap + 1;
  const b = P.pruneFS[slice * N_FLIP + flip];
  if (b > cap) return cap + 1;
  const c = P.pruneTF[twist * N_FLIP + flip];
  const m = a > b ? a : b;
  return (m > c ? m : c) > cap ? cap + 1 : (m > c ? m : c);
}

function hPhase2Cap(cp, ep, sp, cap) {
  const a = P.pruneCS[cp * N_SLICEPERM + sp];
  if (a > cap) return cap + 1;
  const b = P.pruneES[ep * N_SLICEPERM + sp];
  return (a > b ? a : b) > cap ? cap + 1 : (a > b ? a : b);
}

const FACE_OF_MOVE = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5];
// SKIP_FACE[lastFace + 1][face]: the usual two-phase move restrictions (never
// the same face twice, and opposite faces only in one fixed order).
const SKIP_FACE = [];
for (let lf = -1; lf < 6; lf++) {
  const row = [false, false, false, false, false, false];
  for (let f = 0; f < 6; f++) {
    if (f === lf) row[f] = true;
    if (lf >= 0 && f === (lf + 3) % 6 && f < lf) row[f] = true;
  }
  SKIP_FACE.push(row);
}
// Allowed moves per previous face (ascending), the SKIP_FACE rule unrolled.
const MOVES_BY_LASTFACE = [];
for (let lf = -1; lf < 6; lf++) {
  const row = [];
  for (let m = 0; m < 18; m++) if (!SKIP_FACE[lf + 1][FACE_OF_MOVE[m]]) row.push(m);
  MOVES_BY_LASTFACE.push(row);
}
function phase2(cp, ep, sp, depth, lastFace, len, path, state, hKnown) {
  if (++state.nodes > state.budget) throw ABORT;
  const h = hKnown === undefined ? hPhase2Cap(cp, ep, sp, depth) : hKnown;
  if (h > depth) return false;
  if (depth === 0) return cp === 0 && ep === 0 && sp === 0;
  const ck = ((cp * 40320 + ep) * 24 + sp) * 8 + (lastFace + 1);
  const slot = ck % TT_SIZE;
  if (tt2Key[slot] === ck && tt2Depth[slot] >= depth) return false;
  const scr = P2_SCRATCH[len];
  let n = 0;
  const cb = cp * 10, eb = ep * 10, sb = sp * 10;
  for (let k = 0; k < 10; k++) {
    const face = P2_FACE[k];
    if (face === lastFace) continue;
    if (lastFace >= 0 && face === (lastFace + 3) % 6 && face < lastFace) continue;
    const ncp = T.cornerMove[cb + k];
    const nep = T.edgeMove[eb + k];
    const nsp = T.slicePermMove[sb + k];
    const hh = hPhase2Cap(ncp, nep, nsp, depth - 1);
    if (hh <= depth - 1) {
      const o = n * 5;
      scr[o] = hh; scr[o + 1] = k; scr[o + 2] = ncp; scr[o + 3] = nep; scr[o + 4] = nsp;
      n++;
    }
  }
  for (let i = 1; i < n; i++) {
    const o = i * 5;
    const h0 = scr[o], k0 = scr[o + 1], a0 = scr[o + 2], b0 = scr[o + 3], c0 = scr[o + 4];
    let j = i - 1;
    while (j >= 0) {
      const q = j * 5;
      if (scr[q] < h0 || (scr[q] === h0 && scr[q + 1] < k0)) break;
      for (let x = 0; x < 5; x++) scr[q + 5 + x] = scr[q + x];
      j--;
    }
    const o2 = (j + 1) * 5;
    scr[o2] = h0; scr[o2 + 1] = k0; scr[o2 + 2] = a0; scr[o2 + 3] = b0; scr[o2 + 4] = c0;
  }
  for (let i = 0; i < n; i++) {
    const o = i * 5;
    path[len] = scr[o + 1];
    if (phase2(scr[o + 2], scr[o + 3], scr[o + 4], depth - 1, P2_FACE[scr[o + 1]], len + 1, path, state, scr[o])) return true;
  }
  tt2Key[slot] = ck; tt2Depth[slot] = depth;
  return false;
}

// ---------------------------------------------------------------------------
// Resumable frame search. One FrameSearch is one (frame, total) IDA*: the
// phase-1 DFS runs on an explicit stack instead of the call stack, so the
// driver can pause it after any node quantum and resume it later exactly
// where it stopped - no explored prefix is ever thrown away. Phase 2 still
// runs as a bounded recursive search at each phase-1 leaf; if the quantum
// runs out inside it, the leaf is simply retried on resume (the phase-2
// transposition table keeps the retry cheap).
// ---------------------------------------------------------------------------

class FrameSearch {
  constructor(cube, twist0, flip0, slice0, total, d1fix = -1) {
    this.cube = cube;
    this.t0 = twist0; this.f0 = flip0; this.s0 = slice0;
    this.total = total;
    this.h1 = hPhase1(twist0, flip0, slice0);
    this.d1 = d1fix >= 0 ? d1fix : Math.max(this.h1, total - 20);
    // Phase-2 floor: splits with a shorter phase 2 need phase-1 levels whose
    // enumeration explodes (d1=12 ~0.5M nodes/frame, d1=13 ~7M/frame). Allow
    // phase-2 = 6 while the target is <= 18 (d1 <= 12, affordable); at target
    // 19+ the d1=13 level would eat the whole bank, so the floor stays 7.
    this.d1max = d1fix >= 0 ? d1fix : Math.min(13, total - (total >= 19 ? 7 : 6));
    this.stack = [];
    this.kids = [];
    for (let d = 0; d <= 16; d++) this.kids.push(new Uint32Array(18));
    this.pool = [];
    // Phase-2 corner coordinate of the root cube, tracked incrementally
    // down the stack from here (see the push in step()).
    this.cp0 = permRank(cube.cp);

    this.path1 = new Int16Array(17);
    this.ctr = { nodes: 0, budget: 0 };
    this.found = null;
    this.exhausted = false;
    this.rootActive = false;
  }

  // Generate the children of a stack frame into scr (v2's generation code,
  // unchanged): cheapest pruning tables first, survivors sorted by
  // (heuristic, move). Returns the child count. Children are packed into
  // one 32-bit key each - (h << 5 | m) << 23 | (nt << 11) | nf, so the
  // sort copies one int per shift instead of five; the slice coordinate is
  // recomputed from the move when the child is consumed (one lookup).
  genChildren(fr, scr) {
    let n = 0;
    const twistMove = T.twistMove, flipMove = T.flipMove, sliceBaseT = T.sliceBaseT, sliceBaseF = T.sliceBaseF;
    const pruneTS = P.pruneTS, pruneFS = P.pruneFS, pruneTF = P.pruneTF;
    const tb = fr.twist * 18, fb = fr.flip * 18, sb = fr.slice * 18;
    const moves = MOVES_BY_LASTFACE[fr.lastFace + 1];
    const capD = fr.depth - 1;
    for (let i = 0; i < moves.length; i++) {
      const m = moves[i];
      const nt = twistMove[tb + m];
      const a = pruneTS[sliceBaseT[sb + m] + nt];
      if (a > capD) continue;
      const nf = flipMove[fb + m];
      const b = pruneFS[sliceBaseF[sb + m] + nf];
      if (b > capD) continue;
      const c = pruneTF[(nt << 11) + nf];
      if (c > capD) continue;
      const hh = a > b ? (a > c ? a : c) : (b > c ? b : c);
      scr[n] = (((hh << 5) | m) << 23) | (nt << 11) | nf;
      n++;
    }
    for (let i = 1; i < n; i++) {
      const v0 = scr[i];
      let j = i - 1;
      while (j >= 0 && scr[j] > v0) { scr[j + 1] = scr[j]; j--; }
      scr[j + 1] = v0;
    }
    return n;
  }

  // Stack frames are plain objects, pushed once per node visited; the
  // popped ones are reused instead of allocating a fresh object per node
  // (the push/pop sites below inline the pool handling).
  // Run phase 2 from the leaf frame `top`. Its cp is the cube's corner
  // permutation after the phase-1 moves, tracked incrementally. The edge
  // coordinates are computed here from the root cube's edge array by
  // replaying the phase-1 path on module-level scratch arrays (no
  // allocation, no cube rebuild): at a leaf the cube is in G1, so the
  // first 8 edges are a permutation of 0..7 and the slice edges a
  // permutation of 8..11. Returns true when the leaf's verdict is final
  // (solution recorded in this.found, or none exists within the limit);
  // throws ABORT when the quantum ends mid-search.
  runPhase2(top) {
    const len = top.len;
    const cpC = top.cp;
    if (minCS[cpC] > this.total - len) return true;
    for (let i = 0; i < 12; i++) SEP[i] = this.cube.ep[i];
    for (let k = 0; k < len; k++) {
      const mep = MOVES[this.path1[k]].ep;
      for (let i = 0; i < 12; i++) TEP[i] = SEP[mep[i]];
      const tmp = SEP; SEP = TEP; TEP = tmp;
    }
    const epC = permRankN(SEP, 8);
    const spC = permRankOff(SEP, 8, 4);
    const limit = this.total - len;
    const h2 = Math.max(P.pruneCS[cpC * N_SLICEPERM + spC], P.pruneES[epC * N_SLICEPERM + spC]);
    if (h2 > limit) return true;
    const path2 = new Array(limit);
    for (let d2 = h2; d2 <= limit; d2++) {
      if (phase2(cpC, epC, spC, d2, -1, 0, path2, this.ctr)) {
        this.found = [...this.path1.slice(0, len), ...path2.slice(0, d2).map((k) => P2[k])];
        return true;
      }
    }
    return true;
  }

  // Advance the search by up to `quantum` nodes. Returns 'found',
  // 'exhausted' (the whole (frame, total) space was searched: no solution
  // of this length exists in this frame), or 'paused'.
  step(quantum) {
    if (this.found !== null) return 'found';
    if (this.exhausted) return 'exhausted';
    const ctr = this.ctr;
    ctr.budget = ctr.nodes + quantum;
    while (ctr.nodes < ctr.budget) {
      if (this.stack.length === 0) {
        // The previous phase-1 depth's tree is fully explored: move on.
        if (this.rootActive) { this.rootActive = false; this.d1++; continue; }
        if (this.d1 > this.d1max) { this.exhausted = true; return 'exhausted'; }
        if (this.h1 > this.d1) { this.d1++; continue; }
        {
          const fr = this.pool.pop() || {};
          fr.twist = this.t0; fr.flip = this.f0; fr.slice = this.s0; fr.depth = this.d1;
          fr.lastFace = -1; fr.len = 0; fr.cp = this.cp0; fr.nkids = -1; fr.next = 0;
          this.stack.push(fr);
        }
        this.rootActive = true;
        ctr.nodes++;
        continue;
      }
      const top = this.stack[this.stack.length - 1];
      if (top.depth === 0) {
        if (!(top.twist === 0 && top.flip === 0 && top.slice === SLICE_SOLVED)) {
          this.pool.push(this.stack.pop());
          continue;
        }
        // A leaf's phase-2 search runs atomically, with a floor budget: if
        // it were cut mid-search, the retry would re-walk its frontier and
        // waste far more than the overshoot. With the floor, a search's
        // trajectory is exactly the uninterrupted one.
        const savedBudget = ctr.budget;
        ctr.budget = Math.max(savedBudget, ctr.nodes + 300000);
        const finished = this.runPhase2(top);
        ctr.budget = savedBudget;
        if (this.found !== null) return 'found';
        if (finished) this.pool.push(this.stack.pop());
        continue;
      }
      if (top.nkids < 0) {
        ctr.nodes++;
        top.nkids = this.genChildren(top, this.kids[top.len]);
        top.next = 0;
        continue;
      }
      if (top.next < top.nkids) {
        const key = this.kids[top.len][top.next];
        top.next++;
        const m = (key >>> 23) & 31;
        const nt = (key >>> 11) & 0xfff, nf = key & 0x7ff;
        this.path1[top.len] = m;
        {
          const fr = this.pool.pop() || {};
          fr.twist = nt; fr.flip = nf; fr.slice = T.sliceMove[top.slice * 18 + m]; fr.depth = top.depth - 1;
          fr.lastFace = FACE_OF_MOVE[m]; fr.len = top.len + 1; fr.cp = T.cornerPermMove18[top.cp * 18 + m];
          fr.nkids = -1; fr.next = 0;
          this.stack.push(fr);
        }
        continue;
      }
      this.pool.push(this.stack.pop());
    }
    return this.found !== null ? 'found' : 'paused';
  }
}

// One bounded attempt at (variant, total), v2's stage-1 semantics: the
// search is thrown away afterwards, only its verdict and cost are kept.
function attemptOnce(variant, total, budget) {
  const s = new FrameSearch(variant.cube, variant.twist, variant.flip, variant.slice, total);
  const st = s.step(budget);
  return { sol: st === 'found' ? s.found : null, nodes: s.ctr.nodes };
}

function mapBack(v, sol) {
  let moves = v.inv ? invertMoves(sol) : sol.slice();
  if (v.frame !== FRAMES[0]) moves = moves.map((m) => v.frame.faceMap[Math.floor(m / 3)] * 3 + (m % 3));
  return mergeMoves(moves);
}

// ---------------------------------------------------------------------------
// Driver. Stage A takes a quick incumbent in every frame (as v2). Stage B
// then improves all instances from one shared node bank: a bounded harvest
// gives every instance a fair first campaign at one move below its
// incumbent (v2 starved the later instances of a set and feasted the early
// ones, and its one deep pass per instance bet everything on a single
// frame), and a deep-dive spends the rest on the one split the regular
// stages cannot afford. Inside an instance, the six frame searches advance
// round-robin - inverse frames at a higher rate, since a short solution
// tends to hide in one particular frame and starving it is fatal - and
// every search is resumable, so no burst ever wastes earlier work. A frame
// that exhausts a target can never find a shorter one either (its search
// space only shrinks), so it is never served again for that cube.
// ---------------------------------------------------------------------------

const STAGE1_LADDER = [
  { total: 19, budget: 75000 },
  { total: 20, budget: 200000 },
  { total: 21, budget: 700000 },
  { total: 22, budget: 1000000 },
];
const FALLBACK_LADDER = [
  { total: 22, budget: 30000000 }, { total: 24, budget: 80000000 },
  { total: 26, budget: 250000000 }, { total: 28, budget: 800000000 },
];
const QUANTUM = 100000;
const TOTAL_NODE_BUDGET = 106000000;
const TARGET_FLOOR = 14;
const FRAME_ORDER = [1, 3, 5, 0, 2, 4]; // inverse frames first

// Stage-B harvest budget per instance (by incumbent length): enough for the
// cheap hits (a frame whose short solution sits within ~1.5M nodes of search)
// without letting hopeless targets eat the bank.
function harvestFor(bestLen) {
  // Capped at 2.8M: on the practice set every harvest improvement landed
  // within 2.71M nodes of harvest spend per instance; the rest of the old
  // 5-7M caps bought nothing.
  return bestLen >= 17 ? 2800000 : 2000000;
}

function buildInstance(id, facelets) {
  const variants = [];
  for (let r = 0; r < 3; r++) {
    const frame = FRAMES[r];
    const c = fromFacelets(conjugateString(facelets, frame));
    variants.push({ cube: c, frame, inv: false, stage1: Infinity });
    variants.push({ cube: invertCube(c), frame, inv: true, stage1: Infinity });
  }
  for (const v of variants) { v.twist = twistCoord(v.cube); v.flip = flipCoord(v.cube); v.slice = sliceCoord(v.cube); }
  return {
    id, facelets, variants, h1sum: -1,
    bestMoves: null, bestLen: Infinity, spent: 0,
    target: 0, searches: [null, null, null, null, null, null],
    dead: [false, false, false, false, false, false], parked: false,
  };
}

function stageA(inst) {
  let tried = 0;
  for (const v of inst.variants) {
    tried++;
    if (inst.bestMoves !== null && inst.bestLen <= 18) break;
    if (inst.bestMoves !== null && inst.bestLen <= 19 && tried > 4) break;
    for (const a of STAGE1_LADDER) {
      const r = attemptOnce(v, a.total, a.budget);
      inst.spent += r.nodes;
      if (r.sol !== null) {
        const mapped = mapBack(v, r.sol);
        v.stage1 = mapped.length;
        if (mapped.length < inst.bestLen) { inst.bestLen = mapped.length; inst.bestMoves = mapped; }
        break;
      }
    }
  }
  if (inst.bestMoves === null) {
    const v = inst.variants[0];
    for (const a of FALLBACK_LADDER) {
      const r = attemptOnce(v, a.total, a.budget);
      inst.spent += r.nodes;
      if (r.sol !== null) { inst.bestLen = mapBack(v, r.sol).length; inst.bestMoves = mapBack(v, r.sol); break; }
    }
  }
  if (inst.bestMoves === null) throw new Error(inst.id + ': no solution found');
  inst.target = inst.bestLen - 1;
}

// Serve one instance round-robin over its live frame searches for up to
// `budget` nodes; returns the nodes actually used. Stops early on a hit
// (after retargeting) or when every frame is exhausted.
function serve(inst, budget) {
  let used = 0;
  while (used < budget) {
    let anyLive = false;
    for (const f of FRAME_ORDER) {
      if (used >= budget) break;
      if (inst.dead[f]) continue;
      const v = inst.variants[f];
      let s = inst.searches[f];
      if (s === null) {
        s = new FrameSearch(v.cube, v.twist, v.flip, v.slice, inst.target);
        inst.searches[f] = s;
      }
      anyLive = true;
      const w = v.inv ? 3 : 2;
      for (let rep = 0; rep < w && used < budget; rep++) {
        const before = s.ctr.nodes;
        const st = s.step(Math.min(QUANTUM, budget - used));
        const d = s.ctr.nodes - before;
        used += d; inst.spent += d;
        if (st === 'found') {
          const mapped = mapBack(v, s.found);
          if (mapped.length < inst.bestLen) { inst.bestLen = mapped.length; inst.bestMoves = mapped; }
          inst.target = inst.bestLen - 1;
          inst.searches = [null, null, null, null, null, null];
          return used;
        }
        if (st === 'exhausted') { inst.dead[f] = true; inst.searches[f] = null; break; }
      }
    }
    if (!anyLive || inst.dead.every(Boolean)) break;
  }
  return used;
}

const moveName = (m) => FACES[Math.floor(m / 3)] + ['', '2', "'"][m % 3];

T = buildMoveTables();
P = buildPruning(T);
// minCS[cp] = the smallest phase-2 corner distance over all slice perms:
// a lower bound on the phase-2 heuristic for any cube with this corner
// permutation, so a leaf with minCS[cp] > limit cannot solve in the limit
// and its edge coordinates need not be computed at all.
const minCS = new Uint8Array(N_PERM);
for (let cp = 0; cp < N_PERM; cp++) {
  let m = 255;
  for (let sp = 0; sp < N_SLICEPERM; sp++) { const v = P.pruneCS[cp * N_SLICEPERM + sp]; if (v < m) m = v; }
  minCS[cp] = m;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
const instances = ids.map((id) => buildInstance(id, readFileSync(join(I, id, 'cube.txt'), 'utf8').trim()));
for (const inst of instances) inst.h1sum = inst.variants.reduce((a, v) => a + hPhase1(v.twist, v.flip, v.slice), 0);

let bank = TOTAL_NODE_BUDGET;
for (const inst of instances) {
  stageA(inst);
  bank -= inst.spent;
}
// Harvest: a bounded round-robin campaign per instance at target best-1
// (retargeting on every hit), sized to catch the cheap frame hits. Each
// length target gets its own generation budget, so a target that turns out
// to be empty cannot eat the whole harvest.
function generationCap(target) {
  return target >= 18 ? 8000000 : target === 17 ? 5000000 : 2000000;
}
for (const inst of instances) {
  if (bank <= 0) break;
  let h = Math.min(harvestFor(inst.bestLen), bank);
  while (h > 0 && inst.bestLen > TARGET_FLOOR && !inst.dead.every(Boolean)) {
    const used = serve(inst, Math.min(h, generationCap(inst.target)));
    bank -= used; h -= used;
    if (used === 0) break;
  }
}
// Deep-dive stage: spend what is left of the bank on the one split the
// regular stages cannot afford - phase 1 as deep as the target allows with
// phase 2 = 6 (or 5), a single d1 level per frame at ~7M nodes. Frames are
// served in the usual order (inverse frames first) and each candidate gets
// one concentrated burst, since dive finds sit deep inside a frame's level
// (the practice set's phase-2 = 6 find landed 6.11M nodes into its first
// frame; its phase-2 = 5 finds landed 20.9M and 36.8M nodes into their
// instances' frame sequences). The phase-2 = 6 pass serves worst
// incumbents first with caps of 8M, then 6M; the phase-2 = 5 pass serves
// candidates by increasing total phase-1 distance (see the header) with a
// 40M per-instance cap inside a 62M sub-budget.
let diveBank = Math.min(bank, 80000000);
for (const p2dive of [6, 5]) {
  if (diveBank <= 0) break;
  if (p2dive === 5 && diveBank < 3000000) break;
  if (p2dive === 5) diveBank = Math.min(diveBank, 62000000);
  const cand = instances.filter((i) => i.bestLen - 1 - p2dive === 13 && i.bestLen > TARGET_FLOOR);
  // Phase-2 = 6 pass: worst incumbents first (as before). Phase-2 = 5 pass:
  // serve the cubes with the smallest total phase-1 distance over their six
  // frame variants first - they sit closest to G1 space, so a deep-split
  // short solution is most likely to exist for them, and the pass budget
  // (which cannot cover every candidate) is spent where it pays best.
  if (p2dive === 5) cand.sort((a, b) => a.h1sum - b.h1sum);
  else cand.sort((a, b) => b.bestLen - a.bestLen);
  let served = 0;
  for (const inst of cand) {
    const instCap = p2dive === 6 ? (served === 0 ? 8000000 : 6000000) : 40000000;
    served++;
    const total = inst.bestLen - 1;
    let instDive = 0;
    for (const f of FRAME_ORDER) {
      if (diveBank <= 0 || instDive >= instCap) break;
      const v = inst.variants[f];
      const s = new FrameSearch(v.cube, v.twist, v.flip, v.slice, total, total - p2dive);
      const st = s.step(Math.min(instCap, instCap - instDive, diveBank));
      instDive += s.ctr.nodes; diveBank -= s.ctr.nodes; bank -= s.ctr.nodes; inst.spent += s.ctr.nodes;
      if (st === 'found') {
        const mapped = mapBack(v, s.found);
        if (mapped.length < inst.bestLen) { inst.bestLen = mapped.length; inst.bestMoves = mapped; }
        break;
      }
    }
  }
}

for (const inst of instances) {
  const verify = fromFacelets(inst.facelets);
  for (const m of inst.bestMoves) applyInPlace(verify, MOVES[m]);
  if (!isSolvedCube(verify)) throw new Error(`${inst.id}: internal error, solution does not solve`);
  if (DEBUG) console.error(inst.id, 'len', inst.bestLen, 'nodes', inst.spent);
  mkdirSync(join(O, inst.id), { recursive: true });
  writeFileSync(join(O, inst.id, 'solution.txt'), inst.bestMoves.map(moveName).join(' ') + '\n');
}
