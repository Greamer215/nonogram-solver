// Nonogram solver: exact line deduction (forward/backward placement DP),
// propagation to a fixed point, full single-cell probing to a fixed point
// at every search node, then deterministic depth-first search branching on
// the first unknown cell of the fewest-unknown line. Probing does nearly
// all the work: on the practice set the mid-size puzzle that plain
// propagation + search could not finish falls in a handful of nodes.
// Work is budgeted in line solves, never by the clock, so two runs on the
// same set produce byte-identical output.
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
// Search: depth-first, with full probing to a fixed point at every node.
// A probe tries every unknown cell both ways (propagation on a copy, seeded
// with the changed lines): a value that contradicts is ruled out and the
// surviving trial's deductions are adopted; cells both trials agree on are
// set. Branching picks the first unknown cell of the fewest-unknown line.
// All work is counted in line solves against a fixed budget, so the search
// is deterministic and two runs produce byte-identical output.
// ---------------------------------------------------------------------------

export function solvePuzzle(p, budget) {
  const { w, h } = p;
  let work = 0;
  let out = false;
  let solution = null;

  const trial = (g, cell, v) => {
    const g2 = g.slice();
    g2[cell] = v;
    const dr = new Uint8Array(h);
    const dc = new Uint8Array(w);
    dr[(cell / w) | 0] = 1;
    dc[cell % w] = 1;
    const t = propagate(p, g2, budget - work, dr, dc);
    work += t.work;
    if (work > budget) out = true;
    return { grid: g2, status: t.status };
  };

  // Full probing to a fixed point, in place on g.
  // Returns 'solved' | 'stuck' | 'contradiction'.
  const probeFix = (g) => {
    const r0 = propagate(p, g, budget - work);
    work += r0.work;
    if (work > budget) { out = true; return 'stuck'; }
    if (r0.status !== 'stuck') return r0.status;
    for (let moved = true; moved;) {
      moved = false;
      for (let cell = 0; cell < g.length; cell++) {
        if (g[cell] !== UNKNOWN) continue;
        const a = trial(g, cell, FILLED);
        if (a.status === 'solved') { g.set(a.grid); return 'solved'; }
        if (out) return 'stuck';
        const b = trial(g, cell, EMPTY);
        if (out) return 'stuck';
        if (b.status === 'solved' && a.status === 'contradiction') {
          g.set(b.grid);
          return 'solved';
        }
        if (a.status === 'contradiction' && b.status === 'contradiction') {
          return 'contradiction';
        }
        let changed = false;
        if (a.status === 'contradiction') { g.set(b.grid); changed = true; }
        else if (b.status === 'contradiction') { g.set(a.grid); changed = true; }
        else {
          for (let i = 0; i < g.length; i++) {
            if (g[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              g[i] = a.grid[i];
              changed = true;
            }
          }
          if (changed) {
            const t = propagate(p, g, budget - work);
            work += t.work;
            if (work > budget) { out = true; return 'stuck'; }
            if (t.status !== 'stuck') return t.status;
          }
        }
        if (changed) moved = true;
      }
    }
    return 'stuck';
  };

  const branchCell = (g) => {
    let best = -1;
    let bestCount = Infinity;
    for (let y = 0; y < h; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < w; x++) {
        if (g[y * w + x] === UNKNOWN) { n++; if (first < 0) first = y * w + x; }
      }
      if (n > 0 && n < bestCount) { bestCount = n; best = first; }
    }
    for (let x = 0; x < w; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < h; y++) {
        if (g[y * w + x] === UNKNOWN) { n++; if (first < 0) first = y * w + x; }
      }
      if (n > 0 && n < bestCount) { bestCount = n; best = first; }
    }
    return best;
  };

  const root = new Int8Array(w * h);
  const visit = (g) => {
    if (out || solution) return;
    const status = probeFix(g);
    if (out || status === 'contradiction') return;
    if (status === 'solved') { solution = g; return; }
    const cell = branchCell(g);
    if (cell < 0) return;
    for (const v of [FILLED, EMPTY]) {
      const g2 = g.slice();
      g2[cell] = v;
      visit(g2);
      if (out || solution) return;
    }
  };
  visit(root);
  if (solution) return { grid: solution, solved: true, work };
  // Budget exhausted or tree exhausted without a solution: fall back to the
  // root grid after probing (its set cells are all proven deductions;
  // unknowns are written empty). Format-valid, 0 points for this instance,
  // but the instance stays answered.
  return { grid: root, solved: false, work };
}

// ---------------------------------------------------------------------------
// Driver: one run over every instance directory in the input folder.
// Work budgets are line solves: a per-puzzle cap by size plus one global
// cap for the whole set, so the set's total work — and therefore its wall
// time — stays bounded no matter which instances turn out hard.
// ---------------------------------------------------------------------------

const WORK_CAP_SMALL = 150000; // puzzles up to 2600 cells
const WORK_CAP_LARGE = 25000; // larger puzzles: a bounded attempt
const WORK_CAP_GLOBAL = 380000;
const WORK_FLOOR = 2000; // enough for plain propagation deductions

const __isEntry = !!process.argv[1] && process.argv[1].endsWith('/main.ts');
if (__isEntry) {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

  let spent = 0;
  for (const id of readdirSync(I).sort()) {
    const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
    const p = parsePuzzle(text);
    const cap = p.w * p.h <= 2600 ? WORK_CAP_SMALL : WORK_CAP_LARGE;
    const budget = Math.max(WORK_FLOOR, Math.min(cap, WORK_CAP_GLOBAL - spent));
    const { grid, solved, work } = solvePuzzle(p, budget);
    spent += work;
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridText(p, grid));
    // Status goes to stderr only (stdout stays clean); never affects output.
    // eslint-disable-next-line no-console
    console.error(`${id}: ${p.w}x${p.h} ${solved ? 'SOLVED' : 'unsolved'}`);
  }
}
