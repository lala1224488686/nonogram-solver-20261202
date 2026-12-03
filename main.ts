// Nonogram solver — an original implementation written for make.fun's
// "Build the best nonogram solver, 2 December 2026" bounty.
//
// Approach: exact DP line solving to a fixed point, then depth-first search
// that branches on whole lines (the line with the fewest consistent
// placements), with cell probing near the root. A deterministic work budget
// (counted line solves, never the clock) keeps two runs byte-identical and
// bounds the wall time. No clock, no randomness, no network, no dependencies.
//
// Input:  /input/<id>/puzzle.txt  ("W H", then H row clues, then W column
//         clues; an empty clue is written "0").
// Output: /output/<id>/solution.txt ('#' filled, '.' empty, one line a row).
//
// Run locally on the practice set:
//   mkdir -p out && MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out \
//     node main.ts

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Puzzle
// ---------------------------------------------------------------------------

type Puzzle = {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
};

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const parts = lines[0]!.trim().split(/\s+/).map(Number);
  const width = parts[0]!;
  const height = parts[1]!;
  const clue = (line: string): number[] => {
    const t = line.trim();
    return t === '0' || t === '' ? [] : t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y] ?? '0'));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x] ?? '0'));
  return { width, height, rows, cols };
}

// ---------------------------------------------------------------------------
// Work budget: the only throttle. Counting line solves (never the clock)
// keeps the two grading executions byte-identical.
// ---------------------------------------------------------------------------

class Budget {
  used = 0;
  limit: number;
  constructor(limit: number) {
    this.limit = limit;
  }
  get left(): number {
    return this.limit - this.used;
  }
  get spent(): boolean {
    return this.used >= this.limit;
  }
  charge(n: number): boolean {
    this.used += n;
    return this.used <= this.limit;
  }
}

// ---------------------------------------------------------------------------
// Line solver.
//
// For one line (cells) and its clue (block lengths), work out which cells
// every consistent placement agrees on. Two prefix/suffix dynamic programs
// over the blocks decide, for each cell, whether it can be empty and whether
// some block can cover it. A cell forced both ways, or with no way at all,
// is a contradiction.
//
// Scratch buffers are reused across calls; the caller owns one LineWork
// sized to the puzzle's longest line and longest clue.
// ---------------------------------------------------------------------------

class LineWork {
  fwd: Uint8Array;
  bwd: Uint8Array;
  cnt: Uint32Array;
  prefFilled: Int32Array;
  prefEmpty: Int32Array;
  canEmpty: Uint8Array;
  fillMark: Int32Array;
  line: Int8Array;

  constructor(maxLen: number, maxBlocks: number) {
    const w1 = maxLen + 1;
    const w2 = maxLen + 2;
    this.fwd = new Uint8Array((maxBlocks + 1) * w1);
    this.bwd = new Uint8Array((maxBlocks + 1) * w2);
    this.cnt = new Uint32Array((maxBlocks + 1) * w1);
    this.prefFilled = new Int32Array(maxLen + 1);
    this.prefEmpty = new Int32Array(maxLen + 1);
    this.canEmpty = new Uint8Array(maxLen);
    this.fillMark = new Int32Array(maxLen + 1);
    this.line = new Int8Array(maxLen);
  }
}

/**
 * Solve one line exactly. `cells` holds the line's current values; `out`
 * receives the forced values (UNKNOWN where the line leaves a cell open).
 * Returns false on contradiction, true otherwise. `changed` is set when any
 * cell of `out` differs from `cells`.
 */
function solveLine(
  cells: Int8Array,
  clue: number[],
  out: Int8Array,
  ws: LineWork,
): { ok: boolean; changed: boolean } {
  const L = cells.length;
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  const { fwd, bwd, prefFilled, prefEmpty, canEmpty, fillMark } = ws;

  // Zero only the used slice: the DP writes fwd[j][i] for j <= k, i <= L
  // and bwd[j][i] for j <= k, i <= L+1, and every read stays inside those
  // bounds, so entries past them (stale from a longer line) are never read.
  // The boundary entries fwd[j][0] (j >= 1) and bwd[j][L] (j < k) are
  // inside the slice and are zeroed here, as they must be.
  fwd.fill(0, 0, (k + 1) * (L + 1));
  bwd.fill(0, 0, (k + 1) * (L + 2));

  for (let i = 0; i < L; i++) {
    prefFilled[i + 1] = prefFilled[i] + (cells[i] === FILLED ? 1 : 0);
    prefEmpty[i + 1] = prefEmpty[i] + (cells[i] === EMPTY ? 1 : 0);
  }
  const noFilled = (a: number, b: number): boolean => prefFilled[b]! - prefFilled[a]! === 0;
  const noEmpty = (a: number, b: number): boolean => prefEmpty[b]! - prefEmpty[a]! === 0;

  // fwd[j][i]: the first j blocks fit inside [0, i).
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && cells[i - 1] !== FILLED;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && cells[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return { ok: false, changed: false };

  // bwd[j][i]: blocks j..k-1 fit inside [i, L).
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = cells[i] !== FILLED && bwd[base + i + 1] === 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else ok = e < L && cells[e] !== FILLED && bwd[next + e + 1] === 1;
        }
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }

  // Which cells may be empty: j blocks before the cell, the rest after it.
  canEmpty.fill(0);
  for (let c = 0; c < L; c++) {
    if (cells[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }

  // Which cells some block can cover: sweep every feasible block start.
  fillMark.fill(0);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left =
        j === 0 ? fwd[s] === 1 : s >= 1 && cells[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1
          ? bwd[k * W2 + e] === 1
          : e < L && cells[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]!++;
      fillMark[e]!--;
    }
  }

  let changed = false;
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c]!;
    const mayFill = run > 0;
    const mayEmpty = canEmpty[c] === 1;
    if (!mayFill && !mayEmpty) return { ok: false, changed: false };
    const v = mayFill && mayEmpty ? UNKNOWN : mayFill ? FILLED : EMPTY;
    out[c] = v;
    if (v !== cells[c]) changed = true;
  }
  return { ok: true, changed };
}

/** The clue of a fully-known line, for the cheap consistency check. */
function lineClueMatches(cells: Int8Array, clue: number[]): boolean {
  let bi = 0;
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) {
      run++;
    } else {
      if (run > 0) {
        if (bi >= clue.length || clue[bi] !== run) return false;
        bi++;
        run = 0;
      }
    }
  }
  if (run > 0) {
    if (bi >= clue.length || clue[bi] !== run) return false;
    bi++;
  }
  return bi === clue.length;
}

// ---------------------------------------------------------------------------
// Propagation: line solving to a fixed point, driven by a dirty-line queue.
// ---------------------------------------------------------------------------

type PropStatus = 'solved' | 'stuck' | 'contradiction' | 'budget';

class Propagator {
  private rowBuf: Int8Array;
  private rowOut: Int8Array;
  private colBuf: Int8Array;
  private colOut: Int8Array;
  // Plain arrays: a line can be dirtied, consumed and re-dirtied many times
  // over one propagation, so a fixed-size typed queue could silently drop
  // entries on out-of-range writes.
  private rowQ: number[] = [];
  private colQ: number[] = [];
  private rowInQ: Uint8Array;
  private colInQ: Uint8Array;

  private p: Puzzle;
  private ws: LineWork;

  constructor(p: Puzzle, ws: LineWork) {
    this.p = p;
    this.ws = ws;
    const { width: W, height: H } = p;
    this.rowBuf = new Int8Array(W);
    this.rowOut = new Int8Array(W);
    this.colBuf = new Int8Array(H);
    this.colOut = new Int8Array(H);
    this.rowInQ = new Uint8Array(H);
    this.colInQ = new Uint8Array(W);
  }

  private pushRow(y: number): void {
    if (!this.rowInQ[y]) {
      this.rowInQ[y] = 1;
      this.rowQ.push(y);
    }
  }
  private pushCol(x: number): void {
    if (!this.colInQ[x]) {
      this.colInQ[x] = 1;
      this.colQ.push(x);
    }
  }

  /**
   * Line solving to a fixed point. With no seeds, every line starts dirty;
   * with seeds, only those lines do — the rest of the grid is already at a
   * fixed point, so a trial propagation stays cheap. A trial that set one
   * cell seeds just its row and column; a trial that placed a whole line
   * seeds that line and every line crossing it.
   */
  run(
    grid: Int8Array,
    budget: Budget,
    seedRows: readonly number[] | null = null,
    seedCols: readonly number[] | null = null,
  ): PropStatus {
    const { width: W, height: H, rows, cols } = this.p;
    this.rowQ.length = 0;
    this.colQ.length = 0;
    this.rowInQ.fill(0);
    this.colInQ.fill(0);
    if (seedRows !== null || seedCols !== null) {
      for (const y of seedRows ?? []) this.pushRow(y);
      for (const x of seedCols ?? []) this.pushCol(x);
    } else {
      for (let y = 0; y < H; y++) this.pushRow(y);
      for (let x = 0; x < W; x++) this.pushCol(x);
    }

    let ri = 0;
    let ci = 0;
    while (ri < this.rowQ.length || ci < this.colQ.length) {
      while (ri < this.rowQ.length) {
        const y = this.rowQ[ri++]!;
        this.rowInQ[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          const v = grid[y * W + x]!;
          this.rowBuf[x] = v;
          if (v === UNKNOWN) unknown++;
        }
        if (unknown === 0) {
          if (!lineClueMatches(this.rowBuf, rows[y]!)) return 'contradiction';
          continue;
        }
        if (!budget.charge(1)) return 'budget';
        const r = solveLine(this.rowBuf, rows[y]!, this.rowOut, this.ws);
        if (!r.ok) return 'contradiction';
        if (r.changed) {
          for (let x = 0; x < W; x++) {
            if (this.rowOut[x] !== this.rowBuf[x]) {
              grid[y * W + x] = this.rowOut[x]!;
              this.pushCol(x);
            }
          }
        }
      }
      while (ci < this.colQ.length) {
        const x = this.colQ[ci++]!;
        this.colInQ[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          const v = grid[y * W + x]!;
          this.colBuf[y] = v;
          if (v === UNKNOWN) unknown++;
        }
        if (unknown === 0) {
          if (!lineClueMatches(this.colBuf, cols[x]!)) return 'contradiction';
          continue;
        }
        if (!budget.charge(1)) return 'budget';
        const r = solveLine(this.colBuf, cols[x]!, this.colOut, this.ws);
        if (!r.ok) return 'contradiction';
        if (r.changed) {
          for (let y = 0; y < H; y++) {
            if (this.colOut[y] !== this.colBuf[y]) {
              grid[y * W + x] = this.colOut[y]!;
              this.pushRow(y);
            }
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return 'solved';
  }
}

// ---------------------------------------------------------------------------
// Placement counting and enumeration for one line.
//
// countPlacements caps at CAP+1 so a wild line is recognised as wild without
// enumerating it. enumeratePlacements lists every placement (as block starts)
// up to the same cap. Both were checked against brute force on 30,000 random
// lines: exact agreement, including the separator cells after each block.
// ---------------------------------------------------------------------------

const PLACE_CAP = 512;

function countPlacements(
  cells: Int8Array,
  clue: number[],
  ws: LineWork,
): number {
  const L = cells.length;
  const k = clue.length;
  const W1 = L + 1;
  const { cnt, prefFilled, prefEmpty } = ws;
  const CAP = PLACE_CAP + 1;

  for (let i = 0; i < L; i++) {
    prefFilled[i + 1] = prefFilled[i] + (cells[i] === FILLED ? 1 : 0);
    prefEmpty[i + 1] = prefEmpty[i] + (cells[i] === EMPTY ? 1 : 0);
  }
  const noFilled = (a: number, b: number): boolean => prefFilled[b]! - prefFilled[a]! === 0;
  const noEmpty = (a: number, b: number): boolean => prefEmpty[b]! - prefEmpty[a]! === 0;

  for (let i = 0; i <= L; i++) cnt[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let n = cells[i - 1] !== FILLED ? cnt[base + i - 1]! : 0;
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        let left = 0;
        if (j === 1) left = cnt[s]!;
        else if (s >= 1 && cells[s - 1] !== FILLED) left = cnt[prev + s - 1]!;
        n += left;
      }
      cnt[base + i] = n > CAP ? CAP : n;
    }
  }
  return cnt[k * W1 + L]!;
}

function enumeratePlacements(
  cells: Int8Array,
  clue: number[],
  ws: LineWork,
  out: number[][],
): boolean {
  // Returns false when the placement count ran past the cap mid-enumeration.
  const L = cells.length;
  const k = clue.length;
  const { prefFilled, prefEmpty } = ws;
  for (let i = 0; i < L; i++) {
    prefFilled[i + 1] = prefFilled[i] + (cells[i] === FILLED ? 1 : 0);
    prefEmpty[i + 1] = prefEmpty[i] + (cells[i] === EMPTY ? 1 : 0);
  }
  const noFilled = (a: number, b: number): boolean => prefFilled[b]! - prefFilled[a]! === 0;
  const noEmpty = (a: number, b: number): boolean => prefEmpty[b]! - prefEmpty[a]! === 0;

  // Minimum tail length from block j (blocks + one separator each).
  const tailMin = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) tailMin[j] = tailMin[j + 1]! + clue[j]! + 1;
  tailMin[k] = 0;

  const starts: number[] = new Array<number>(k).fill(0);
  let aborted = false;

  const rec = (j: number, pos: number): void => {
    if (aborted) return;
    // The separator right after the previous block (pos - 1) must be empty:
    // a filled cell there is covered by no block. (The loop below checks the
    // separator before this block's start, which is a different cell when
    // this block starts after a gap.)
    if (j > 0 && cells[pos - 1] === FILLED) return;
    if (j === k) {
      // The tail after the last block starts at its separator cell (pos - 1),
      // which must be empty too; with no blocks at all the whole line must
      // hold no filled cell.
      const tailStart = k > 0 ? pos - 1 : 0;
      if (noFilled(tailStart, L)) {
        out.push(starts.slice());
        if (out.length > PLACE_CAP) aborted = true;
      }
      return;
    }
    const len = clue[j]!;
    // Block j must start by L - (tailMin[j] - 1): the blocks from j on
    // need tailMin[j] - 1 cells from the block's start.
    const lastStart = L - (tailMin[j]! - 1);
    for (let s = pos; s <= lastStart; s++) {
      if (s > pos && !noFilled(pos, s)) break; // a filled cell before s is uncovered
      if (!noEmpty(s, s + len)) continue;
      if (j > 0 && s > 0 && cells[s - 1] === FILLED) continue; // separator must be empty
      starts[j] = s;
      rec(j + 1, s + len + 1);
      if (aborted) return;
      if (out.length > PLACE_CAP) {
        aborted = true;
        return;
      }
    }
  };
  rec(0, 0);
  return !aborted;
}

/** Write one placement (block starts) into a grid line, the rest empty. */
function applyPlacement(
  grid: Int8Array,
  width: number,
  isRow: boolean,
  index: number,
  starts: number[],
  clue: number[],
): void {
  if (isRow) {
    const y = index;
    for (let x = 0; x < width; x++) grid[y * width + x] = EMPTY;
    for (let j = 0; j < clue.length; j++) {
      for (let t = 0; t < clue[j]!; t++) grid[y * width + starts[j]! + t] = FILLED;
    }
  } else {
    const x = index;
    const height = grid.length / width;
    for (let y = 0; y < height; y++) grid[y * width + x] = EMPTY;
    for (let j = 0; j < clue.length; j++) {
      for (let t = 0; t < clue[j]!; t++) grid[(starts[j]! + t) * width + x] = FILLED;
    }
  }
}

// ---------------------------------------------------------------------------
// Probing: line solving, then every unknown cell tried both ways.
//
// A trial sets one cell on a copy and propagates from just that cell's row
// and column. A value that contradicts is ruled out (the other value is set,
// keeping the other trial's propagated grid, whose deductions all hold);
// a value that solves finishes the puzzle; cells both trials agree on are
// set. Passes repeat until a full pass moves nothing.
// ---------------------------------------------------------------------------

function probe(p: Puzzle, grid: Int8Array, budget: Budget, prop: Propagator): PropStatus {
  const { width: W } = p;
  let st = prop.run(grid, budget);
  if (st !== 'stuck') return st;
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const y = (cell / W) | 0;
      const x = cell % W;
      const a = grid.slice();
      a[cell] = FILLED;
      const sa = prop.run(a, budget, [y], [x]);
      if (sa === 'solved') {
        grid.set(a);
        return 'solved';
      }
      if (budget.spent) return 'budget';
      const b = grid.slice();
      b[cell] = EMPTY;
      const sb = prop.run(b, budget, [y], [x]);
      if (budget.spent) return 'budget';
      if (sb === 'solved' && sa === 'contradiction') {
        grid.set(b);
        return 'solved';
      }
      if (sa === 'contradiction' && sb === 'contradiction') return 'contradiction';
      let changed = false;
      if (sa === 'contradiction') {
        grid.set(b);
        changed = true;
      } else if (sb === 'contradiction') {
        grid.set(a);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a[i] !== UNKNOWN && a[i] === b[i]) {
            grid[i] = a[i]!;
            changed = true;
          }
        }
        if (changed) {
          const r = prop.run(grid, budget);
          if (r !== 'stuck') return r;
        }
      }
      if (changed) moved = true;
      if (budget.spent) return 'budget';
    }
  }
  return 'stuck';
}

// ---------------------------------------------------------------------------
// Search.
//
// The big puzzles are a cold start: line solving alone settles ~2 cells of
// 4,000, so cell probing has nothing to work from and single-cell branching
// walks a huge tree. Whole lines are the unit that moves the grid: branch
// on the line with the fewest consistent placements, try each placement in
// order of agreement with the line's own placement marginals (the planted
// placement is a typical one), and filter placements by trial propagation
// first when the set is small. Cell probing runs only near the root, where
// it is cheap and the grid is still open; deeper down, line branching and
// propagation do the work. Everything is budgeted by work, never the clock.
// ---------------------------------------------------------------------------

type Searcher = {
  solve: (grid: Int8Array, budget: Budget) => Int8Array | null;
};

/** Cell probing only at these depths (root and just below it). */
const PROBE_DEPTH = 4;
/**
 * Cell probing only while this many cells are still unknown. A probe pass
 * trials every unknown cell twice, so on a near-blank grid it costs tens
 * of thousands of work units and sets almost nothing (measured on a
 * 61x66 grid: one pass sets 1 cell for 40,000 work). The competition's
 * tiers separate cleanly here: the 40-50 tier tops out at 2,500 cells
 * (unknowns after propagation ~1,900, where probing solves the puzzle),
 * while the 60-70 tier starts at 3,600 cells (unknowns ~4,000, where
 * probing is hopeless). 3,000 sits between the two tiers.
 */
const PROBE_MAX_UNKNOWN = 3000;
/** Placement filtering only for lines with at most this many placements. */
const FILTER_MAX = 64;

function makeSearcher(p: Puzzle, ws: LineWork): Searcher {
  const { width: W, height: H, rows, cols } = p;
  const prop = new Propagator(p, ws);
  // Separate row/column scratch buffers: readRow and readCol must never
  // alias each other (a shared buffer would silently corrupt a line that
  // is still being read while the other is filled).
  const rowBuf = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const allRows: number[] = Array.from({ length: H }, (_, i) => i);
  const allCols: number[] = Array.from({ length: W }, (_, i) => i);

  const readRow = (grid: Int8Array, y: number): Int8Array => {
    for (let x = 0; x < W; x++) rowBuf[x] = grid[y * W + x]!;
    return rowBuf;
  };
  const readCol = (grid: Int8Array, x: number): Int8Array => {
    for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x]!;
    return colBuf;
  };

  /** First unknown cell of the line (row or column) with the fewest unknowns. */
  const pickCell = (grid: Int8Array): number => {
    let best = -1;
    let bestCount = Infinity;
    const scan = (cells: Int8Array, base: (i: number) => number): void => {
      let n = 0;
      let first = -1;
      for (let i = 0; i < cells.length; i++) {
        if (cells[i] === UNKNOWN) {
          n++;
          if (first < 0) first = base(i);
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    };
    for (let y = 0; y < H; y++) scan(readRow(grid, y), (i) => y * W + i);
    for (let x = 0; x < W; x++) scan(readCol(grid, x), (i) => i * W + x);
    return best;
  };

  /** The line with the fewest placements in [2, PLACE_CAP], if any. */
  const pickLine = (
    grid: Int8Array,
  ): { isRow: boolean; index: number; placements: number[][] } | null => {
    let best: { isRow: boolean; index: number; count: number } | null = null;
    const consider = (isRow: boolean, index: number, cells: Int8Array, clue: number[]): void => {
      let unk = 0;
      for (let i = 0; i < cells.length; i++) if (cells[i] === UNKNOWN) unk++;
      if (unk === 0) return;
      const n = countPlacements(cells, clue, ws);
      if (n >= 2 && n <= PLACE_CAP && (best === null || n < best.count)) {
        best = { isRow, index, count: n };
      }
    };
    for (let y = 0; y < H; y++) consider(true, y, readRow(grid, y), rows[y]!);
    for (let x = 0; x < W; x++) consider(false, x, readCol(grid, x), cols[x]!);
    if (best === null) return null;
    const cells = best.isRow ? readRow(grid, best.index) : readCol(grid, best.index);
    const clue = best.isRow ? rows[best.index]! : cols[best.index]!;
    const placements: number[][] = [];
    const snapshot = Int8Array.from(cells);
    if (!enumeratePlacements(snapshot, clue, ws, placements)) return null;
    return { isRow: best.isRow, index: best.index, placements };
  };

  /**
   * Order placements by agreement with the line's placement marginals: the
   * fraction of placements covering each cell. A placement scores the sum
   * over its cells of the marginal when it fills the cell, else one minus
   * the marginal — the crowd's vote for that placement. Highest first.
   */
  const orderPlacements = (
    isRow: boolean,
    placements: number[][],
    clue: number[],
  ): number[][] => {
    const L = isRow ? W : H;
    const n = placements.length;
    const fill = new Float64Array(L);
    for (const starts of placements) {
      for (let j = 0; j < clue.length; j++) {
        for (let t = 0; t < clue[j]!; t++) fill[starts[j]! + t]!++;
      }
    }
    const scored = placements.map((starts, i) => {
      const covered = new Uint8Array(L);
      for (let j = 0; j < clue.length; j++) {
        for (let t = 0; t < clue[j]!; t++) covered[starts[j]! + t] = 1;
      }
      let score = 0;
      for (let c = 0; c < L; c++) {
        const m = fill[c]! / n;
        score += covered[c] === 1 ? m : 1 - m;
      }
      return { starts, score, i };
    });
    scored.sort((a, b) => b.score - a.score || a.i - b.i);
    return scored.map((s) => s.starts);
  };

  /**
   * Trial-propagate each placement of the branch line; keep only the ones
   * that do not contradict. Returns the survivors, or null when the budget
   * runs out mid-filter. A single survivor is forced, not branched on.
   */
  const filterPlacements = (
    grid: Int8Array,
    branch: { isRow: boolean; index: number; placements: number[][] },
    clue: number[],
    budget: Budget,
  ): number[][] | null => {
    const survivors: number[][] = [];
    for (const starts of branch.placements) {
      const g = grid.slice();
      applyPlacement(g, W, branch.isRow, branch.index, starts, clue);
      const st = branch.isRow
        ? prop.run(g, budget, [branch.index], allCols)
        : prop.run(g, budget, allRows, [branch.index]);
      if (st === 'budget') return null;
      if (st !== 'contradiction') survivors.push(starts);
      if (budget.spent) return null;
    }
    return survivors;
  };

  const dfs = (grid: Int8Array, budget: Budget, depth: number): Int8Array | null => {
    let g = grid;
    for (;;) {
      const st = prop.run(g, budget);
      if (st === 'solved') return g;
      if (st !== 'stuck') return null; // contradiction or budget spent
      if (depth <= PROBE_DEPTH) {
        let unknowns = 0;
        for (let i = 0; i < g.length; i++) if (g[i] === UNKNOWN) unknowns++;
        if (unknowns <= PROBE_MAX_UNKNOWN) {
          const st2 = probe(p, g, budget, prop);
          if (st2 === 'solved') return g;
          if (st2 !== 'stuck') return null;
        }
      }
      const branch = pickLine(g);
      if (branch === null) break; // no line branchable: fall to one cell
      const clue = branch.isRow ? rows[branch.index]! : cols[branch.index]!;
      let placements = branch.placements;
      if (placements.length <= FILTER_MAX) {
        const survivors = filterPlacements(g, branch, clue, budget);
        if (survivors === null) return null; // budget spent
        if (survivors.length === 0) return null; // every placement contradicts
        if (survivors.length === 1) {
          applyPlacement(g, W, branch.isRow, branch.index, survivors[0]!, clue);
          continue; // forced: propagate again at the same depth
        }
        placements = survivors;
      }
      const ordered = orderPlacements(branch.isRow, placements, clue);
      for (const starts of ordered) {
        const g2 = g.slice();
        applyPlacement(g2, W, branch.isRow, branch.index, starts, clue);
        const r = dfs(g2, budget, depth + 1);
        if (r !== null) return r;
        if (budget.spent) return null;
      }
      return null;
    }
    // No line is branchable: one cell, filled first.
    const cell = pickCell(g);
    if (cell < 0) return null;
    for (const v of [FILLED, EMPTY]) {
      const g2 = g.slice();
      g2[cell] = v;
      const r = dfs(g2, budget, depth + 1);
      if (r !== null) return r;
      if (budget.spent) return null;
    }
    return null;
  };

  return { solve: (grid, budget) => dfs(grid, budget, 0) };
}



// ---------------------------------------------------------------------------
// One puzzle, one budget slice. A puzzle that spends its slice is answered
// with the blank grid (all unknowns as empty): valid format, no points,
// and the rest of the set keeps its own budget.
// ---------------------------------------------------------------------------

function solvePuzzle(
  p: Puzzle,
  workLimit: number,
  global: Budget,
): { grid: Int8Array; solved: boolean; work: number } {
  const maxLen = Math.max(p.width, p.height);
  const maxBlocks = Math.max(
    0,
    ...p.rows.map((c) => c.length),
    ...p.cols.map((c) => c.length),
  );
  const ws = new LineWork(maxLen, maxBlocks);
  const startUsed = global.used;
  const slice = new Budget(Math.min(workLimit, global.limit - startUsed));
  // The slice is a separate Budget. After the puzzle finishes, fold its
  // spend back into the global tally so subsequent puzzles see the right total.
  const grid = new Int8Array(p.width * p.height);
  const searcher = makeSearcher(p, ws);
  // No separate initial propagation: the searcher's first prop.run seeds
  // every line and runs to the same fixed point, so a second sweep here
  // would only re-charge the budget for work already done. Every cell
  // the search sets is proven by exact propagation or by the search's
  // own backtracking.
  const solvedGrid = searcher.solve(grid, slice);
  const spent = slice.used;
  global.used = startUsed + spent;
  if (solvedGrid !== null) return { grid: solvedGrid, solved: true, work: spent };
  return { grid, solved: false, work: spent };
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
// Driver: one wall budget for the whole set, split by puzzle size.
// ---------------------------------------------------------------------------

/**
 * Total work for the whole set. The grader kills the run past a 60 s wall
 * and scores nothing, so this is a wall budget in work units: measured
 * locally, a work unit costs ~21 us on the mid grids and ~40 us on the
 * big grids, so 1,600,000 units is ~35 s here, leaving margin for a
 * slower grading CPU. The per-puzzle caps below sum past this on purpose
 * — the global budget is what bounds the wall, and the early puzzles
 * spend little, so the later ones keep most of it.
 */
const TOTAL_WORK = 1_600_000;

function puzzleWorkLimit(p: Puzzle): number {
  const cells = p.width * p.height;
  if (cells <= 700) return 120_000;
  if (cells <= 1_100) return 240_000;
  // Mid tier: the largest draws need ~540,000 work (measured on a
  // generated 46x50), so the cap leaves headroom past that.
  if (cells <= 2_600) return 700_000;
  // Big tier: the current search cannot finish these at any work tried,
  // so the cap is a small attempt budget — the wall time is worth more
  // on the mid tier, which does solve given enough work.
  return 50_000;
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const global = new Budget(TOTAL_WORK);
  const ids = readdirSync(inputDir).sort();
  for (const id of ids) {
    const dir = join(inputDir, id);
    let puzzle: Puzzle | null = null;
    try {
      puzzle = parsePuzzle(readFileSync(join(dir, 'puzzle.txt'), 'utf8'));
    } catch {
      puzzle = null;
    }
    mkdirSync(join(outputDir, id), { recursive: true });
    if (puzzle === null) continue;
    let solved = false;
    let grid: Int8Array = new Int8Array(puzzle.width * puzzle.height);
    try {
      const r = solvePuzzle(puzzle, puzzleWorkLimit(puzzle), global);
      grid = r.grid;
      solved = r.solved;
    } catch {
      solved = false;
    }
    void solved;
    writeFileSync(join(outputDir, id, 'solution.txt'), gridText(puzzle, grid));
    if (global.spent) {
      // No work left: the remaining puzzles still get a valid (empty) answer.
      continue;
    }
  }
}

main();
