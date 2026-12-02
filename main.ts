// Nonogram solver: exact line deduction (forward/backward placement DP),
// propagation to a fixed point, single-cell probing, then deterministic
// depth-first search that branches on the most constrained line — whole
// placements when there are few, else the most evenly split cell.
// Work is budgeted in line solves and DFS nodes, never by the clock,
// so two runs on the same set produce byte-identical output.
//
// Cell values: 0 = unknown, 1 = filled, 2 = empty.
// A puzzle: { w, h, rows, cols } where rows/cols are arrays of block-length arrays.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Parsing / output
// ---------------------------------------------------------------------------

export function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (s) => (s.trim() === '0' ? [] : s.trim().split(/\s+/).map(Number));
  const rows = [];
  const cols = [];
  for (let y = 0; y < h; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < w; x++) cols.push(clue(lines[1 + h + x]));
  return { w, h, rows, cols };
}

export function gridText(p, grid) {
  const out = [];
  for (let y = 0; y < p.h; y++) {
    let row = '';
    for (let x = 0; x < p.w; x++) row += grid[y * p.w + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

function cluesOfLine(cells) {
  const out = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

export function verify(p, grid) {
  for (let y = 0; y < p.h; y++) {
    const got = cluesOfLine(grid.subarray(y * p.w, (y + 1) * p.w));
    const want = p.rows[y];
    if (got.length !== want.length) return false;
    for (let i = 0; i < got.length; i++) if (got[i] !== want[i]) return false;
  }
  for (let x = 0; x < p.w; x++) {
    const col = new Array(p.h);
    for (let y = 0; y < p.h; y++) col[y] = grid[y * p.w + x];
    const got = cluesOfLine(col);
    const want = p.cols[x];
    if (got.length !== want.length) return false;
    for (let i = 0; i < got.length; i++) if (got[i] !== want[i]) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Scratch buffers, grown on demand, so the hot line routines allocate nothing.
// ---------------------------------------------------------------------------

const scratch = {
  preE: new Int32Array(0),
  preF: new Int32Array(0),
  F: new Uint8Array(0),
  B: new Uint8Array(0),
  FC: new Float64Array(0),
  BC: new Float64Array(0),
  canEmpty: new Uint8Array(0),
  fillMark: new Int32Array(0),
  fillCount: new Float64Array(0),
};

function ensureScratch(L, k) {
  if (scratch.preE.length < L + 1) {
    scratch.preE = new Int32Array(L + 1);
    scratch.preF = new Int32Array(L + 1);
    scratch.canEmpty = new Uint8Array(L);
    scratch.fillMark = new Int32Array(L + 1);
    scratch.fillCount = new Float64Array(L);
  }
  if (scratch.F.length < (k + 1) * (L + 1)) {
    scratch.F = new Uint8Array((k + 1) * (L + 1));
    scratch.FC = new Float64Array((k + 1) * (L + 1));
  }
  if (scratch.B.length < (k + 1) * (L + 2)) {
    scratch.B = new Uint8Array((k + 1) * (L + 2));
    scratch.BC = new Float64Array((k + 1) * (L + 2));
  }
}

// Prefix sums of known EMPTY / FILLED cells for one line (into scratch).
function prefixSums(line) {
  const L = line.length;
  const preE = scratch.preE;
  const preF = scratch.preF;
  preE[0] = 0;
  preF[0] = 0;
  for (let i = 0; i < L; i++) {
    preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
    preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
  }
  return {
    noEmpty: (a, b) => preE[b] - preE[a] === 0,
    noFilled: (a, b) => preF[b] - preF[a] === 0,
  };
}

// ---------------------------------------------------------------------------
// One line, solved exactly.
// `line` is the current cells, `clue` the block lengths, `out` receives the
// forced cells (unknown where placements disagree). Returns false on
// contradiction. Forward table F[j][i]: blocks 0..j-1 fit in [0, i).
// Backward table B[j][i]: blocks j..k-1 fit in [i, L).
// ---------------------------------------------------------------------------

export function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  ensureScratch(L, k);
  const { noEmpty, noFilled } = prefixSums(line);
  const F = scratch.F;
  const B = scratch.B;
  const W1 = L + 1;
  const W2 = L + 2;
  // The DP never writes F[j][0] (j>=1) or B[j][L] (j<k); clear the tables
  // so stale values from a previous, differently sized line cannot leak in.
  F.fill(0, 0, (k + 1) * W1);
  B.fill(0, 0, (k + 1) * W2);
  for (let i = 0; i <= L; i++) F[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (F[base + i - 1] && line[i - 1] !== FILLED) ok = 1;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = F[s] ? 1 : 0;
        else ok = s >= 1 && line[s - 1] !== FILLED && F[prev + s - 1] ? 1 : 0;
      }
      F[base + i] = ok;
    }
  }
  if (!F[k * W1 + L]) return false;
  for (let i = 0; i <= L; i++) B[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && B[base + i + 1]) ok = 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = B[k * W2 + e] ? 1 : 0;
        else ok = e < L && line[e] !== FILLED && B[next + e + 1] ? 1 : 0;
      }
      B[base + i] = ok;
    }
  }
  const canEmpty = scratch.canEmpty;
  for (let c = 0; c < L; c++) {
    canEmpty[c] = 0;
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (F[j * W1 + c] && B[j * W2 + c + 1]) { canEmpty[c] = 1; break; }
    }
  }
  const fillMark = scratch.fillMark;
  for (let c = 0; c <= L; c++) fillMark[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0
        ? F[s] === 1
        : s >= 1 && line[s - 1] !== FILLED && F[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1
        ? B[k * W2 + e] === 1
        : e < L && line[e] !== FILLED && B[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const canFill = run > 0;
    const canBeEmpty = canEmpty[c] === 1;
    if (!canFill && !canBeEmpty) return false;
    out[c] = canFill && canBeEmpty ? UNKNOWN : canFill ? FILLED : EMPTY;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Placement counting for one line: how many consistent placements exist
// (capped at `cap`), and for each cell, in how many of them it is filled.
// Returns the capped count, or 0 on contradiction.
// ---------------------------------------------------------------------------

export function lineStats(line, clue, cap) {
  const L = line.length;
  const k = clue.length;
  ensureScratch(L, k);
  const { noEmpty, noFilled } = prefixSums(line);
  const FC = scratch.FC;
  const BC = scratch.BC;
  const W1 = L + 1;
  const W2 = L + 2;
  // As in solveLine: the counting DP never writes FC[j][0] (j>=1) or
  // BC[j][L] (j<k); clear so stale values cannot leak in.
  FC.fill(0, 0, (k + 1) * W1);
  BC.fill(0, 0, (k + 1) * W2);
  const add = (a, b) => {
    const s = a + b;
    return s > cap ? cap : s;
  };
  for (let i = 0; i <= L; i++) FC[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let n = 0;
      if (line[i - 1] !== FILLED) n = FC[base + i - 1];
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) n = add(n, FC[s]);
        else if (s >= 1 && line[s - 1] !== FILLED) n = add(n, FC[prev + s - 1]);
      }
      FC[base + i] = n;
    }
  }
  const total = FC[k * W1 + L];
  if (total === 0) return { count: 0, fill: null };
  for (let i = 0; i <= L; i++) BC[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let n = 0;
      if (line[i] !== FILLED) n = BC[base + i + 1];
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (j === k - 1) n = add(n, BC[k * W2 + e]);
        else if (e < L && line[e] !== FILLED) n = add(n, BC[next + e + 1]);
      }
      BC[base + i] = n;
    }
  }
  const fill = scratch.fillCount;
  for (let c = 0; c < L; c++) fill[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      let left;
      if (j === 0) left = noFilled(0, s) ? 1 : 0;
      else left = s >= 1 && line[s - 1] !== FILLED ? FC[j * W1 + s - 1] : 0;
      if (!left) continue;
      const e = s + len;
      let right;
      if (j === k - 1) right = noFilled(e, L) ? 1 : 0;
      else right = e < L && line[e] !== FILLED ? BC[(j + 1) * W2 + e + 1] : 0;
      if (!right) continue;
      const ways = left * right > cap ? cap : left * right;
      for (let c = s; c < e; c++) {
        fill[c] = fill[c] + ways > cap ? cap : fill[c] + ways;
      }
    }
  }
  return { count: total, fill };
}

// Enumerate every consistent placement of one line (up to `cap`), each as a
// Uint8Array of FILLED/EMPTY over the line. Assumes the line is consistent.
export function linePlacements(line, clue, cap) {
  const L = line.length;
  const k = clue.length;
  const out = [];
  const cur = new Int8Array(L).fill(EMPTY);
  const rec = (j, pos) => {
    if (out.length >= cap) return;
    if (j === k) {
      // Tail must hold no FILLED cells.
      for (let i = pos; i < L; i++) if (line[i] === FILLED) return;
      out.push(cur.slice());
      return;
    }
    const len = clue[j];
    // Latest start: leave room for the remaining blocks plus separators.
    let minTail = 0;
    for (let t = j + 1; t < k; t++) minTail += clue[t] + 1;
    const last = L - len - minTail;
    for (let s = pos; s <= last; s++) {
      // Cells before the block must hold no FILLED cells.
      let ok = true;
      for (let i = pos; i < s; i++) if (line[i] === FILLED) { ok = false; break; }
      if (!ok) break;
      // Block cells must hold no EMPTY cells.
      for (let i = s; i < s + len; i++) if (line[i] === EMPTY) { ok = false; break; }
      if (!ok) continue;
      // Separator after the block (unless last) must not be FILLED.
      if (j < k - 1 && line[s + len] === FILLED) continue;
      const saved = cur.slice(s, s + len);
      for (let i = s; i < s + len; i++) cur[i] = FILLED;
      rec(j + 1, s + len + 1);
      for (let i = s; i < s + len; i++) cur[i] = saved[i - s];
      if (out.length >= cap) return;
    }
  };
  rec(0, 0);
  return out;
}

// ---------------------------------------------------------------------------
// Propagation to a fixed point. Returns 'solved' | 'stuck' | 'contradiction'.
// `work` counts line solves spent; stops early past `budget` (status 'stuck').
// `dirtyR`/`dirtyC` optionally seed the dirty sets (trial branches).
// ---------------------------------------------------------------------------

export function propagate(p, grid, budget, dirtyR, dirtyC) {
  const { w, h } = p;
  const rowDirty = dirtyR || new Uint8Array(h).fill(1);
  const colDirty = dirtyC || new Uint8Array(w).fill(1);
  const rowBuf = new Int8Array(w);
  const rowOut = new Int8Array(w);
  const colBuf = new Int8Array(h);
  const colOut = new Int8Array(h);
  let work = 0;
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < h; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < w; x++) {
        rowBuf[x] = grid[y * w + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(rowBuf, p.rows[y], rowOut)) return { status: 'contradiction', work };
      for (let x = 0; x < w; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * w + x] = rowOut[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < w; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < h; y++) {
        colBuf[y] = grid[y * w + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(colBuf, p.cols[x], colOut)) return { status: 'contradiction', work };
      for (let y = 0; y < h; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * w + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: 'stuck', work };
  return { status: verify(p, grid) ? 'solved' : 'contradiction', work };
}

// ---------------------------------------------------------------------------
// Probing: try every unknown cell both ways on a copy; a value that
// contradicts is ruled out, and cells both trials agree on are kept.
// Returns 'solved' | 'stuck' | 'contradiction'. Runs a bounded number of
// passes; each pass costs at most 2 trials per unknown cell.
// ---------------------------------------------------------------------------

export function probe(p, grid, budget) {
  let work = 0;
  let r = propagate(p, grid, budget);
  work += r.work;
  if (r.status !== 'stuck' || work > budget) return { status: r.status, work };
  const { w, h } = p;
  for (let pass = 0; pass < 2; pass++) {
    let moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const y = (cell / w) | 0;
      const x = cell % w;
      const trials = [];
      let solvedGrid = null;
      let contradiction = 0;
      for (const v of [FILLED, EMPTY]) {
        const g = grid.slice();
        g[cell] = v;
        const dr = new Uint8Array(h);
        const dc = new Uint8Array(w);
        dr[y] = 1;
        dc[x] = 1;
        const t = propagate(p, g, budget - work, dr, dc);
        work += t.work;
        if (work > budget) return { status: 'stuck', work };
        if (t.status === 'solved') { solvedGrid = g; break; }
        if (t.status === 'contradiction') { contradiction++; continue; }
        trials.push(g);
      }
      if (solvedGrid) {
        grid.set(solvedGrid);
        return { status: 'solved', work };
      }
      if (contradiction === 2) return { status: 'contradiction', work };
      if (contradiction === 1) {
        // The surviving trial is forced: its propagated deductions all hold.
        grid.set(trials[0]);
        moved = true;
        continue;
      }
      // Both trials stuck: keep cells they agree on.
      const a = trials[0];
      const b = trials[1];
      let changed = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && a[i] !== UNKNOWN && a[i] === b[i]) {
          grid[i] = a[i];
          changed = true;
        }
      }
      if (changed) {
        moved = true;
        const t2 = propagate(p, grid, budget - work);
        work += t2.work;
        if (t2.status !== 'stuck') return { status: t2.status, work };
        if (work > budget) return { status: 'stuck', work };
      }
    }
    if (!moved) break;
  }
  return { status: 'stuck', work };
}

// ---------------------------------------------------------------------------
// DFS: branch on the most constrained line. If it has few placements, try
// each placement; otherwise branch on its most evenly split unknown cell.
// Propagation inside the search is seeded with only the changed lines.
// ---------------------------------------------------------------------------

const PLACEMENT_BRANCH_MAX = 24;
const STAT_CAP = 4096;

function pickBranch(p, grid) {
  const { w, h } = p;
  // Only lines with few unknowns are worth counting placements for; the
  // rest are far too unconstrained to branch on. If no line qualifies,
  // fall back to the first unknown cell of the fewest-unknown line.
  let best = null;
  let fallback = null;
  let fallbackN = Infinity;
  const rowBuf = new Int8Array(w);
  const colBuf = new Int8Array(h);
  const consider = (kind, index, buf, clue, n) => {
    if (n > 0 && n < fallbackN) {
      fallbackN = n;
      fallback = { kind, index, first: -1 };
      for (let i = 0; i < buf.length; i++) {
        if (buf[i] === UNKNOWN) { fallback.first = kind === 'row' ? index * w + i : i * w + index; break; }
      }
    }
    if (n === 0 || n > 12) return;
    const { count, fill } = lineStats(buf, clue, STAT_CAP);
    if (count === 0) return;
    if (count === 1) return; // propagation would have settled this line
    if (!best || count < best.count) {
      best = { kind, index, count, fill: fill.slice(), line: buf.slice() };
    }
  };
  for (let y = 0; y < h; y++) {
    let unknown = 0;
    for (let x = 0; x < w; x++) {
      rowBuf[x] = grid[y * w + x];
      if (rowBuf[x] === UNKNOWN) unknown++;
    }
    consider('row', y, rowBuf, p.rows[y], unknown);
  }
  for (let x = 0; x < w; x++) {
    let unknown = 0;
    for (let y = 0; y < h; y++) {
      colBuf[y] = grid[y * w + x];
      if (colBuf[y] === UNKNOWN) unknown++;
    }
    consider('col', x, colBuf, p.cols[x], unknown);
  }
  if (best) return best;
  return fallback ? { kind: 'cell', cell: fallback.first } : null;
}

export function solvePuzzle(p) {
  const area = p.w * p.h;
  // Work budget in line solves, scaled by puzzle area. Tight on purpose:
  // the whole set shares one 60 s wall, so no single puzzle may burn it.
  const budget = 25000 + 12 * area;
  const grid = new Int8Array(area);
  let work = 0;
  // Probing gets its own smaller cap: on the large flat puzzles it leaves
  // almost everything unknown, and the search cannot finish those anyway.
  // Medium puzzles get a full probe (their probe is what solves them).
  const probeBudget = Math.min(budget, area <= 2500 ? 30000 : 10000 + 3 * area);
  const r0 = probe(p, grid, probeBudget);
  work += r0.work;
  if (r0.status === 'solved') return { grid, solved: true, work };
  if (r0.status === 'contradiction') return { grid, solved: false, work };
  // A puzzle still mostly unknown after probing is flat: propagation has
  // nothing to bite on and the search cannot finish it in budget. Bail out
  // early instead of burning the wall.
  let unknowns = 0;
  for (let i = 0; i < area; i++) if (grid[i] === UNKNOWN) unknowns++;
  if (unknowns > 0.85 * area) return { grid, solved: false, work };

  let nodes = 0;
  const nodeBudget = 8000 + 3 * area;
  let solution = null;
  let out = false;

  // dirtyRows/dirtyCols: arrays of line indexes to re-solve, or null for all.
  const visit = (g, dirtyRows, dirtyCols) => {
    if (out || solution) return;
    if (++nodes > nodeBudget) { out = true; return; }
    let dr = null;
    let dc = null;
    if (dirtyRows) { dr = new Uint8Array(p.h); for (const y of dirtyRows) dr[y] = 1; }
    if (dirtyCols) { dc = new Uint8Array(p.w); for (const x of dirtyCols) dc[x] = 1; }
    const r = propagate(p, g, budget - work, dr, dc);
    work += r.work;
    if (work > budget) { out = true; return; }
    if (r.status === 'contradiction') return;
    if (r.status === 'solved') { solution = g; return; }
    const branch = pickBranch(p, g);
    if (!branch) return;
    if (branch.kind === 'cell') {
      const cell = branch.cell;
      for (const v of [FILLED, EMPTY]) {
        const g2 = g.slice();
        g2[cell] = v;
        visit(g2, [(cell / p.w) | 0], [cell % p.w]);
        if (out || solution) return;
      }
      return;
    }
    if (branch.count <= PLACEMENT_BRANCH_MAX) {
      const clue = branch.kind === 'row' ? p.rows[branch.index] : p.cols[branch.index];
      const placements = linePlacements(branch.line, clue, PLACEMENT_BRANCH_MAX);
      for (const pl of placements) {
        const g2 = g.slice();
        if (branch.kind === 'row') {
          const y = branch.index;
          const changedCols = [];
          for (let x = 0; x < p.w; x++) {
            if (g2[y * p.w + x] !== pl[x]) changedCols.push(x);
            g2[y * p.w + x] = pl[x];
          }
          visit(g2, [y], changedCols);
        } else {
          const x = branch.index;
          const changedRows = [];
          for (let y = 0; y < p.h; y++) {
            if (g2[y * p.w + x] !== pl[y]) changedRows.push(y);
            g2[y * p.w + x] = pl[y];
          }
          visit(g2, changedRows, [x]);
        }
        if (out || solution) return;
      }
      return;
    }
    // Most evenly split unknown cell of the most constrained line.
    let cell = -1;
    let bestSplit = Infinity;
    let fillFirst = true;
    const L = branch.line.length;
    for (let i = 0; i < L; i++) {
      if (branch.line[i] !== UNKNOWN) continue;
      const split = Math.abs(branch.fill[i] * 2 - branch.count);
      if (split < bestSplit) {
        bestSplit = split;
        cell = branch.kind === 'row'
          ? branch.index * p.w + i
          : i * p.w + branch.index;
        fillFirst = branch.fill[i] * 2 >= branch.count;
      }
    }
    if (cell < 0) return;
    const order = fillFirst ? [FILLED, EMPTY] : [EMPTY, FILLED];
    for (const v of order) {
      const g2 = g.slice();
      g2[cell] = v;
      visit(g2, [(cell / p.w) | 0], [cell % p.w]);
      if (out || solution) return;
    }
  };
  visit(grid, null, null);
  if (solution) return { grid: solution, solved: true, work, nodes };
  // Budget exhausted: fall back to the best-effort grid (unknowns written
  // empty). Format-valid, 0 points, but the instance stays answered.
  return { grid, solved: false, work, nodes };
}

// ---------------------------------------------------------------------------
// Driver: one run over every instance directory in the input folder.
// ---------------------------------------------------------------------------

const __isEntry = !!process.argv[1] && process.argv[1].endsWith('/main.ts');
if (__isEntry) {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

  for (const id of readdirSync(I).sort()) {
    const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
    const p = parsePuzzle(text);
    const { grid, solved } = solvePuzzle(p);
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridText(p, grid));
    // Status goes to stderr only (stdout stays clean); never affects output.
    // eslint-disable-next-line no-console
    console.error(`${id}: ${p.w}x${p.h} ${solved ? 'SOLVED' : 'unsolved'}`);
  }
}
