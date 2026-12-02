// Nonogram solver: exact DP line solving + propagation, probing, and
// deterministic depth-first search. Node 22, stdlib only.
//
// Input:  /input/<id>/puzzle.txt  ("W H", then H row clues, then W column clues;
//         an empty clue is "0").
// Output: /output/<id>/solution.txt  ('#' filled, '.' empty, one line per row).
//
// Determinism: every budget is counted in work units (line solves), never in
// wall-clock time; no randomness, no network, no clock reads. If a puzzle is
// not solved within its budget the best partial grid is still written
// (unknown cells as '.') so every instance is answered.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const DEBUG = process.env.NONO_DEBUG === '1';
const log = (...a: unknown[]) => { if (DEBUG) console.error(...a); };

// ---------------------------------------------------------------------------
// Puzzle parsing
// ---------------------------------------------------------------------------

type Puzzle = {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
};

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (l: string | undefined): number[] => {
    const t = (l ?? '').trim();
    return t === '' || t === '0' ? [] : t.split(/\s+/).map(Number);
  };
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

function lineClue(grid: Int8Array, start: number, len: number, stride: number): number[] {
  const out: number[] = [];
  let run = 0;
  for (let i = 0; i < len; i++) {
    if (grid[start + i * stride] === FILLED) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

function sameClue(a: number[], b: number[]): boolean {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}

// ---------------------------------------------------------------------------
// Solver
// ---------------------------------------------------------------------------

type Status = 'solved' | 'stuck' | 'contradiction' | 'budget';

class Solver {
  W: number;
  H: number;
  rows: number[][];
  cols: number[][];
  work = 0; // line solves spent
  nodes = 0; // DFS nodes visited
  budget: number; // max line solves for this puzzle
  out = false; // budget exhausted

  maxL: number;
  maxK: number;
  // Reused scratch buffers (single-threaded, sequential use only).
  filledBefore: Int32Array;
  emptyBefore: Int32Array;
  fwd: Uint8Array;
  bwd: Uint8Array;
  canEmpty: Uint8Array;
  fillMark: Int32Array;
  rowBuf: Int8Array;
  rowOut: Int8Array;
  colBuf: Int8Array;
  colOut: Int8Array;

  constructor(p: Puzzle, budget: number) {
    this.W = p.width;
    this.H = p.height;
    this.rows = p.rows;
    this.cols = p.cols;
    this.budget = budget;
    this.maxL = Math.max(this.W, this.H);
    this.maxK = 0;
    for (const c of [...p.rows, ...p.cols]) if (c.length > this.maxK) this.maxK = c.length;
    const L = this.maxL;
    const K = this.maxK;
    this.filledBefore = new Int32Array(L + 1);
    this.emptyBefore = new Int32Array(L + 1);
    this.fwd = new Uint8Array((K + 1) * (L + 1));
    this.bwd = new Uint8Array((K + 1) * (L + 2));
    this.canEmpty = new Uint8Array(L);
    this.fillMark = new Int32Array(L + 1);
    this.rowBuf = new Int8Array(this.W);
    this.rowOut = new Int8Array(this.W);
    this.colBuf = new Int8Array(this.H);
    this.colOut = new Int8Array(this.H);
  }

  // Exact line solve: `out` gets the cells every placement agrees on.
  // Returns false on contradiction.
  // fwd[j][i]: blocks 0..j-1 fit inside cells [0, i).
  // bwd[j][i]: blocks j..k-1 fit inside cells [i, L).
  solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
    const L = line.length;
    const k = clue.length;
    const fb = this.filledBefore;
    const eb = this.emptyBefore;
    for (let i = 0; i < L; i++) {
      fb[i + 1] = fb[i] + (line[i] === FILLED ? 1 : 0);
      eb[i + 1] = eb[i] + (line[i] === EMPTY ? 1 : 0);
    }
    const W1 = L + 1;
    const W2 = L + 2;
    const fwd = this.fwd;
    const bwd = this.bwd;
    // The buffers are reused across calls, so the regions this call reads
    // must be rewritten first: in particular fwd[j][0] (j >= 1) and
    // bwd[j][L] (j < k) are never written by the recurrences below and must
    // read as 0, not as a stale value from an earlier line.
    fwd.fill(0, 0, (k + 1) * W1);
    bwd.fill(0, 0, (k + 1) * W2);
    for (let i = 0; i <= L; i++) fwd[i] = fb[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
        if (!ok) {
          const s = i - len;
          if (s >= 0 && eb[i] - eb[s] === 0) {
            if (j === 1) ok = fb[s] === 0;
            else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
          }
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = fb[L] - fb[i] === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
        if (!ok) {
          const e = i + len;
          if (e <= L && eb[e] - eb[i] === 0) {
            if (j === k - 1) ok = fb[L] - fb[e] === 0;
            else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
          }
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }
    const canEmpty = this.canEmpty;
    const fillMark = this.fillMark;
    canEmpty.fill(0, 0, L);
    fillMark.fill(0, 0, L + 1);
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
          canEmpty[c] = 1;
          break;
        }
      }
    }
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = 0; s + len <= L; s++) {
        if (eb[s + len] - eb[s] !== 0) continue;
        const left =
          j === 0
            ? fb[s] === 0
            : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right =
          j === k - 1
            ? fb[L] - fb[e] === 0
            : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        fillMark[s]++;
        fillMark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c];
      const f = run > 0;
      const e = canEmpty[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }

  // Propagate `grid` (in place) from the dirty lines.
  propagate(grid: Int8Array, dirtyRows: Uint8Array, dirtyCols: Uint8Array): Status {
    const { W, H } = this;
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!dirtyRows[y]) continue;
        dirtyRows[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          this.rowBuf[x] = grid[y * W + x];
          if (this.rowBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.budget) { this.out = true; return 'budget'; }
        if (!this.solveLine(this.rowBuf, this.rows[y]!, this.rowOut)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            grid[y * W + x] = this.rowOut[x];
            dirtyCols[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!dirtyCols[x]) continue;
        dirtyCols[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          this.colBuf[y] = grid[y * W + x];
          if (this.colBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.budget) { this.out = true; return 'budget'; }
        if (!this.solveLine(this.colBuf, this.cols[x]!, this.colOut)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            grid[y * W + x] = this.colOut[y];
            dirtyRows[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return this.verify(grid) ? 'solved' : 'contradiction';
  }

  verify(grid: Int8Array): boolean {
    const { W, H } = this;
    for (let y = 0; y < H; y++) {
      if (!sameClue(lineClue(grid, y * W, W, 1), this.rows[y]!)) return false;
    }
    for (let x = 0; x < W; x++) {
      if (!sameClue(lineClue(grid, x, H, W), this.cols[x]!)) return false;
    }
    return true;
  }

  allDirty(): [Uint8Array, Uint8Array] {
    return [new Uint8Array(this.H).fill(1), new Uint8Array(this.W).fill(1)];
  }

  // One trial: set `cell` to `value` on a copy, propagate from its lines.
  trial(grid: Int8Array, cell: number, value: number): { grid: Int8Array; status: Status } {
    const g = grid.slice();
    g[cell] = value;
    const dr = new Uint8Array(this.H);
    const dc = new Uint8Array(this.W);
    dr[(cell / this.W) | 0] = 1;
    dc[cell % this.W] = 1;
    const status = this.propagate(g, dr, dc);
    return { grid: g, status };
  }

  // Probing with a work cap: for each unknown cell, try both values; a
  // contradicting value is ruled out, cells both trials agree on are set.
  // Stops when a full pass moves nothing or the probe budget is spent.
  // The grid keeps whatever progress was made either way.
  probe(grid: Int8Array, probeBudget: number): Status {
    const startWork = this.work;
    let status = this.propagate(grid, ...this.allDirty());
    if (status !== 'stuck' || this.out) return status;
    for (let moved = true; moved && !this.out; ) {
      moved = false;
      for (let cell = 0; cell < grid.length && !this.out; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.work - startWork > probeBudget) return 'stuck';
        const a = this.trial(grid, cell, FILLED);
        if (a.status === 'solved') { grid.set(a.grid); return 'solved'; }
        if (this.out) return 'budget';
        const b = this.trial(grid, cell, EMPTY);
        if (this.out) return 'budget';
        if (b.status === 'solved' && a.status === 'contradiction') {
          grid.set(b.grid);
          return 'solved';
        }
        if (a.status === 'contradiction' && b.status === 'contradiction') {
          return 'contradiction';
        }
        let changed = false;
        if (a.status === 'contradiction') {
          grid.set(b.grid);
          changed = true;
        } else if (b.status === 'contradiction') {
          grid.set(a.grid);
          changed = true;
        } else {
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i];
              changed = true;
            }
          }
          if (changed) {
            const s = this.propagate(grid, ...this.allDirty());
            if (s !== 'stuck') return s;
          }
        }
        if (changed) moved = true;
      }
    }
    return this.out ? 'budget' : 'stuck';
  }

  // Branch cell: first unknown cell of the line (row or column) with the
  // fewest unknown cells.
  branchCell(grid: Int8Array): number {
    const { W, H } = this;
    let best = -1;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
      }
      if (n > 0 && n < bestCount) { bestCount = n; best = first; }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
      }
      if (n > 0 && n < bestCount) { bestCount = n; best = first; }
    }
    return best;
  }

  // Depth-first search. `grid` arrives propagated to a fixed point.
  // Returns a solved grid, or null when the budget ran out or the subtree
  // holds no solution.
  search(grid: Int8Array): Int8Array | null {
    this.nodes++;
    if (this.out) return null;
    let unknown = false;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN) { unknown = true; break; }
    }
    if (!unknown) return this.verify(grid) ? grid : null;
    const cell = this.branchCell(grid);
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      const dr = new Uint8Array(this.H);
      const dc = new Uint8Array(this.W);
      dr[(cell / this.W) | 0] = 1;
      dc[cell % this.W] = 1;
      const s = this.propagate(g, dr, dc);
      if (this.out) return null;
      if (s === 'contradiction') continue;
      if (s === 'solved') return g;
      const r = this.search(g);
      if (r) return r;
      if (this.out) return null;
    }
    return null;
  }

  // Solve one puzzle: a capped probing pass at the root, then DFS.
  solve(probeBudget: number): { grid: Int8Array; solved: boolean } {
    const grid = new Int8Array(this.W * this.H);
    const ps = this.probe(grid, probeBudget);
    if (ps === 'solved') return { grid, solved: true };
    if (ps === 'contradiction') return { grid, solved: false };
    if (this.out) return { grid, solved: false };
    const r = this.search(grid);
    if (r) return { grid: r, solved: true };
    return { grid, solved: false };
  }
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const lines: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let s = '';
    for (let x = 0; x < p.width; x++) s += grid[y * p.width + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
// Driver: one work budget for the whole set, counted in line solves, never
// in wall-clock time. Puzzles are solved smallest-first. Small/medium
// puzzles get a generous per-puzzle budget (they are the ones this solver
// reliably finishes); the largest tier gets a smaller best-effort budget so
// it cannot eat the whole run.
// ---------------------------------------------------------------------------

const GLOBAL_WORK_BUDGET = 500_000; // line solves across the whole set
const SMALL_BUDGET = 150_000; // per puzzle, area <= 2500
const BIG_BUDGET = 75_000; // per puzzle, area > 2500
const SMALL_PROBE_BUDGET = 120_000;
const BIG_PROBE_BUDGET = 25_000;

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const ids = readdirSync(I).sort();
const puzzles: { id: string; puzzle: Puzzle }[] = [];
for (const id of ids) {
  const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  puzzles.push({ id, puzzle: readPuzzle(text) });
}
// Smallest first: cheap wins bank work for the hard ones.
puzzles.sort((a, b) => a.puzzle.width * a.puzzle.height - b.puzzle.width * b.puzzle.height);

const results = new Map<string, { grid: Int8Array; solved: boolean }>();
let spent = 0;

for (const { id, puzzle } of puzzles) {
  const big = puzzle.width * puzzle.height > 2500;
  const cap = Math.min(big ? BIG_BUDGET : SMALL_BUDGET, GLOBAL_WORK_BUDGET - spent);
  if (cap <= 0) break;
  const solver = new Solver(puzzle, cap);
  const t0 = Date.now();
  const r = solver.solve(big ? BIG_PROBE_BUDGET : SMALL_PROBE_BUDGET);
  spent += solver.work;
  results.set(id, r);
  log(`${id} ${puzzle.width}x${puzzle.height} solved=${r.solved} work=${solver.work} nodes=${solver.nodes} ms=${Date.now() - t0}`);
}

for (const { id, puzzle } of puzzles) {
  const r = results.get(id) ?? { grid: new Int8Array(puzzle.width * puzzle.height), solved: false };
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, r.grid));
  log(`${id} final solved=${r.solved}`);
}
