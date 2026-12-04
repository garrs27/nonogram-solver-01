// Nonogram solver: exact DP line solving, probing, and depth-first search.
//
// Every limit in this program is counted in line-solve calls ("work"), never
// in wall-clock time, and nothing here reads the clock, so two runs over the
// same input produce byte-identical output. A puzzle that cannot be finished
// inside its work budget is still answered with a valid-format grid built from
// the most-settled partial grid seen (unknown cells written as '.'), so no
// instance is ever left unanswered.
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Line solver: exact forward/backward DP over block placements.
//
// solveLine(line, clue, out) weighs every arrangement of the clue's blocks
// that is consistent with the known cells of `line`. It writes into `out` the
// value every surviving arrangement agrees on (UNKNOWN where they disagree)
// and returns true; it returns false when no arrangement fits at all.
// ---------------------------------------------------------------------------

const MAXL = 70; // longest possible line (70x70 puzzles)
let dpFwd = new Uint8Array(0);
let dpBwd = new Uint8Array(0);
let dpMark = new Int32Array(MAXL + 1);
let dpCanEmpty = new Uint8Array(MAXL);
let dpEmptyPref = new Int32Array(MAXL + 1);
let dpFilledPref = new Int32Array(MAXL + 1);

function growDp(L, k) {
  const need = (k + 1) * (L + 1);
  if (dpFwd.length < need) {
    dpFwd = new Uint8Array(need);
    dpBwd = new Uint8Array(need);
  }
}

export function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  growDp(L, k);
  const W = L + 1; // row stride of the DP tables
  const fwd = dpFwd;
  const bwd = dpBwd;

  dpEmptyPref[0] = 0;
  dpFilledPref[0] = 0;
  for (let i = 0; i < L; i++) {
    dpEmptyPref[i + 1] = dpEmptyPref[i] + (line[i] === EMPTY ? 1 : 0);
    dpFilledPref[i + 1] = dpFilledPref[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => dpEmptyPref[b] - dpEmptyPref[a] === 0;
  const noFilled = (a, b) => dpFilledPref[b] - dpFilledPref[a] === 0;

  // fwd[j * W + i] = 1 when blocks 0..j-1 can be placed inside cells [0, i).
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    fwd[base] = 0;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      // Cell i-1 is the gap after block j-1.
      if (fwd[base + i - 1] === 1 && line[i - 1] !== FILLED) ok = 1;
      // Or block j-1 ends exactly at i.
      if (!ok) {
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) {
            if (fwd[s] === 1) ok = 1;
          } else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1) {
            ok = 1;
          }
        }
      }
      fwd[base + i] = ok;
    }
  }
  if (fwd[k * W + L] !== 1) return false;

  // bwd[j * W + i] = 1 when blocks j..k-1 can be placed inside cells [i, L).
  for (let i = 0; i <= L; i++) bwd[k * W + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W;
    const next = (j + 1) * W;
    bwd[base + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      // Cell i is the gap before block j.
      if (line[i] !== FILLED && bwd[base + i + 1] === 1) ok = 1;
      // Or block j starts exactly at i.
      if (!ok) {
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) {
            if (bwd[k * W + e] === 1) ok = 1;
          } else if (e < L && line[e] !== FILLED && bwd[next + e + 1] === 1) {
            ok = 1;
          }
        }
      }
      bwd[base + i] = ok;
    }
  }

  // Cell c can stay empty when the blocks split around it: j blocks fit in
  // [0, c) and the remaining j..k-1 fit in [c+1, L).
  for (let c = 0; c < L; c++) {
    let can = 0;
    if (line[c] !== FILLED) {
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W + c] === 1 && bwd[j * W + c + 1] === 1) {
          can = 1;
          break;
        }
      }
    }
    dpCanEmpty[c] = can;
  }

  // Cell c can be filled when some block placement covers it: mark every
  // feasible placement's span with a difference array.
  dpMark.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left =
        j === 0
          ? fwd[s] === 1
          : s >= 1 && line[s - 1] !== FILLED && fwd[j * W + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1
          ? bwd[k * W + e] === 1
          : e < L && line[e] !== FILLED && bwd[(j + 1) * W + e + 1] === 1;
      if (!right) continue;
      dpMark[s]++;
      dpMark[e]--;
    }
  }

  let run = 0;
  for (let c = 0; c < L; c++) {
    run += dpMark[c];
    const canFill = run > 0;
    const canEmpty = dpCanEmpty[c] === 1;
    if (!canFill && !canEmpty) return false;
    out[c] = canFill && canEmpty ? UNKNOWN : canFill ? FILLED : EMPTY;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Whole-grid propagation. A puzzle is {width, height, rows, cols}; a grid is
// an Int8Array of width*height cells, row-major. The context ctx carries the
// deterministic work budget: ctx.work counts solveLine calls, ctx.limit caps
// them for one puzzle.
// ---------------------------------------------------------------------------

const lineBufA = new Int8Array(MAXL);
const lineBufB = new Int8Array(MAXL);

/** The run-length clue of one line of cells. */
export function lineClueOf(cells, n) {
  const out = [];
  let run = 0;
  for (let i = 0; i < n; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

/** Whether a grid with no UNKNOWN cell satisfies every clue. */
export function verifyGrid(P, grid) {
  const { width: W, height: H, rows, cols } = P;
  const col = new Int8Array(H);
  for (let y = 0; y < H; y++) {
    const clue = lineClueOf(grid.subarray(y * W, (y + 1) * W), W);
    if (clue.length !== rows[y].length) return false;
    for (let i = 0; i < clue.length; i++) if (clue[i] !== rows[y][i]) return false;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    const clue = lineClueOf(col, H);
    if (clue.length !== cols[x].length) return false;
    for (let i = 0; i < clue.length; i++) if (clue[i] !== cols[x][i]) return false;
  }
  return true;
}

/**
 * Line solving to a fixed point, starting from the given dirty lines (all of
 * them when the arrays are null). Returns 'solved', 'stuck' or
 * 'contradiction'; stops early with 'stuck' once the work budget is spent.
 * Every cell it writes is a sound deduction, even on an early stop.
 */
export function lineSolve(P, grid, ctx, dirtyRows, dirtyCols) {
  const { width: W, height: H, rows, cols } = P;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  let more = true;
  while (more) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        lineBufA[x] = grid[y * W + x];
        if (lineBufA[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++ctx.work > ctx.limit) return 'stuck';
      if (!solveLine(lineBufA.subarray(0, W), rows[y], lineBufB.subarray(0, W))) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (lineBufB[x] !== lineBufA[x]) {
          grid[y * W + x] = lineBufB[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        lineBufA[y] = grid[y * W + x];
        if (lineBufA[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++ctx.work > ctx.limit) return 'stuck';
      if (!solveLine(lineBufA.subarray(0, H), cols[x], lineBufB.subarray(0, H))) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (lineBufB[y] !== lineBufA[y]) {
          grid[y * W + x] = lineBufB[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verifyGrid(P, grid) ? 'solved' : 'contradiction';
}

/** Line solving with one cell forced, on a copy of the grid. */
function trial(P, grid, cell, value, ctx) {
  const g = grid.slice();
  g[cell] = value;
  const dr = new Uint8Array(P.height);
  const dc = new Uint8Array(P.width);
  dr[(cell / P.width) | 0] = 1;
  dc[cell % P.width] = 1;
  const status = lineSolve(P, g, ctx, dr, dc);
  return { grid: g, status };
}

/**
 * Probing: line solving, then every unknown cell is tried both ways on a
 * copy. A value that contradicts is ruled out (the other trial's grid is
 * adopted); cells both trials settle the same way are fixed; passes repeat
 * until a full pass moves nothing. Returns 'solved', 'stuck' or
 * 'contradiction'.
 */
export function probe(P, grid, ctx) {
  let status = lineSolve(P, grid, ctx, null, null);
  if (status !== 'stuck' || ctx.work > ctx.limit) return status;
  let moved = true;
  while (moved) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const a = trial(P, grid, cell, FILLED, ctx);
      if (a.status === 'solved') {
        grid.set(a.grid);
        return 'solved';
      }
      if (ctx.work > ctx.limit) return 'stuck';
      const b = trial(P, grid, cell, EMPTY, ctx);
      if (ctx.work > ctx.limit) return 'stuck';
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(b.grid);
        return 'solved';
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      let changed = false;
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        changed = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        changed = true;
      } else {
        let any = false;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            any = true;
          }
        }
        if (any) {
          changed = true;
          status = lineSolve(P, grid, ctx, null, null);
          if (status !== 'stuck') return status;
        }
      }
      if (changed) moved = true;
    }
  }
  return 'stuck';
}

/** The first unknown cell of the row or column with the fewest unknowns. */
function branchCell(P, grid) {
  const { width: W, height: H } = P;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  return best;
}

/**
 * Depth-first search with probing at every node, inside the work budget.
 * Returns {solution, best}: the solved grid when one is found, and the
 * settled partial grid with the fewest unknown cells seen along the way
 * (the fallback answer when the budget runs out).
 */
export function search(P, ctx) {
  let solution = null;
  let best = null;
  let bestUnknown = Infinity;
  let out = false;
  const settle = (g) => {
    const status = probe(P, g, ctx);
    if (ctx.work > ctx.limit) out = true;
    if (status === 'stuck') {
      let u = 0;
      for (let i = 0; i < g.length; i++) if (g[i] === UNKNOWN) u++;
      if (u < bestUnknown) {
        bestUnknown = u;
        best = g.slice();
      }
    }
    return status;
  };
  const visit = (g) => {
    if (out || solution) return;
    const status = settle(g);
    if (out || status === 'contradiction') return;
    if (status === 'solved') {
      solution = g;
      return;
    }
    const cell = branchCell(P, g);
    if (cell < 0) return;
    for (const v of [FILLED, EMPTY]) {
      const child = g.slice();
      child[cell] = v;
      visit(child);
      if (out || solution) return;
    }
  };
  visit(new Int8Array(P.width * P.height));
  return { solution, best };
}

// ---------------------------------------------------------------------------
// Driver: read every puzzle in the input dir, solve it inside its work cap,
// and write its solution file immediately.
// ---------------------------------------------------------------------------

/** Work caps per puzzle size tier (line-solve calls). Calibrated so the
 *  worst case over a 10-puzzle set stays well under the 60 s wall. */
export function capFor(width, height) {
  const area = width * height;
  if (area <= 900) return 30000;
  if (area <= 2500) return 200000;
  return 150000;
}

function parseClue(text) {
  const t = text.trim();
  if (t === '' || t === '0') return [];
  return t.split(/\s+/).map(Number);
}

function solvePuzzle(P) {
  const ctx = { work: 0, limit: capFor(P.width, P.height) };
  const { solution, best } = search(P, ctx);
  const grid = solution ?? best ?? new Int8Array(P.width * P.height);
  const lines = [];
  for (let y = 0; y < P.height; y++) {
    let s = '';
    for (let x = 0; x < P.width; x++) s += grid[y * P.width + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

function main() {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inputDir, { withFileTypes: true })
    .filter((d) => d.isDirectory() && existsSync(join(inputDir, d.name, 'puzzle.txt')))
    .map((d) => d.name)
    .sort();
  for (const id of ids) {
    const text = readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8');
    const lines = text.split('\n');
    const [width, height] = lines[0].trim().split(/\s+/).map(Number);
    const rows = [];
    const cols = [];
    for (let y = 0; y < height; y++) rows.push(parseClue(lines[1 + y] ?? ''));
    for (let x = 0; x < width; x++) cols.push(parseClue(lines[1 + height + x] ?? ''));
    const out = solvePuzzle({ width, height, rows, cols });
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), out);
  }
}

if (process.argv[1] && /main\.ts$/.test(process.argv[1])) main();
