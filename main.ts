// Nonogram solver — written from scratch for make.fun nonogram-solver-01-run-20261202.
// Approach: exact DP line propagation (forward/backward pass over each row/column,
// computing exactly which cells are forced in every valid completion) iterated to a
// fixpoint, plus deterministic backtracking search over the most-constrained line:
// branch on a whole line's placements when there are few of them, else on one cell.
// Propagation is incremental (a branch re-runs only the lines crossing the cells it
// changed) and uses shared scratch buffers, so a search node is cheap.
// Deterministic by construction: fixed node budgets, fixed iteration orders, no
// clock reads, no randomness, no environment input. Plain JavaScript, Node built-ins
// only, nothing installed.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------- puzzle input
function parsePuzzle(text) {
  const lines = text.split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l) => {
    const t = (l ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  const cols = [];
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

// ---------------------------------------------------------------- scratch
// One shared set of work buffers, grown to the biggest line seen. solveLine,
// countLine and lineTables never run nested inside each other, so sharing is safe.
// Callers must consume solveLine's returned `forced` before the next solveLine.
let SC = null;
function scratch(n, k) {
  if (!SC || SC.n < n || SC.k < k) {
    const N = Math.max(n, 80);
    const K = Math.max(k, 48);
    SC = {
      n: N, k: K,
      pref: new Uint8Array((N + 1) * (K + 1)),
      suff: new Uint8Array((N + 1) * (K + 1)),
      emptyPref: new Int32Array(N + 1),
      diff: new Int32Array(N + 1),
      forced: new Int8Array(N),
      cnt: new Float64Array((N + 1) * (K + 1)),
    };
  }
  return SC;
}

// ---------------------------------------------------------------- line tables
// cells: Int8Array, -1 unknown, 0 empty, 1 filled. clues: block lengths.
// pref[i][b]: first i cells can be covered by the first b blocks.
// suff[i][b]: cells i..n-1 can be covered by blocks b..k-1.
function lineTables(clues, cells) {
  const n = cells.length;
  const k = clues.length;
  const W = k + 1;
  const S = scratch(n, k);
  const { pref, suff, emptyPref } = S;
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (cells[i] === 0 ? 1 : 0);
  const noEmpty = (a, b) => emptyPref[b] - emptyPref[a] === 0;
  pref[0] = 1; // pref[0][0]
  for (let i = 1; i <= n; i++) pref[i * W] = cells[i - 1] !== 1 && pref[(i - 1) * W] ? 1 : 0;
  for (let b = 1; b <= k; b++) {
    const len = clues[b - 1];
    for (let i = 0; i <= n; i++) {
      let v = 0;
      if (i > 0 && cells[i - 1] !== 1 && pref[(i - 1) * W + b]) v = 1;
      else {
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (s === 0) { if (pref[b - 1]) v = 1; } // pref[0][b-1]
          else if (cells[s - 1] !== 1 && pref[(s - 1) * W + (b - 1)]) v = 1;
        }
      }
      pref[i * W + b] = v;
    }
  }
  suff[n * W + k] = 1; // suff[n][k]
  for (let i = n - 1; i >= 0; i--) suff[i * W + k] = cells[i] !== 1 && suff[(i + 1) * W + k] ? 1 : 0;
  for (let b = k - 1; b >= 0; b--) {
    const len = clues[b];
    for (let i = n; i >= 0; i--) {
      let v = 0;
      if (i < n && cells[i] !== 1 && suff[(i + 1) * W + b]) v = 1;
      else {
        const e = i + len;
        if (e <= n && noEmpty(i, e)) {
          if (e === n) { if (suff[n * W + (b + 1)]) v = 1; }
          else if (cells[e] !== 1 && suff[(e + 1) * W + (b + 1)]) v = 1;
        }
      }
      suff[i * W + b] = v;
    }
  }
  return { n, k, W, pref, suff, noEmpty };
}

// Line-solve work budget: the true work unit. One solveLine call costs
// ~20-24 us consistently across puzzles, while one search node costs 6-40 ms
// depending on the propagation cascade size (78-1664 lines/node measured),
// so a node cap alone cannot bound the wall. solveLine decrements these;
// search stops when the per-puzzle or global line budget is exhausted.
// Deterministic: line solves are a fixed count per run, never the clock.
let LINES_LEFT = 0;
let LINES_TOTAL_LEFT = 0;

// Exact single-line propagation: which cells are forced in every valid completion.
function solveLine(clues, cells) {
  LINES_LEFT--;
  LINES_TOTAL_LEFT--;
  const n = cells.length;
  const T = lineTables(clues, cells);
  if (!T.pref[n * T.W + T.k]) return { ok: false, forced: null };
  const S = scratch(n, T.k);
  const { diff, forced } = S;
  for (let i = 0; i <= n; i++) diff[i] = 0;
  // Difference array: every valid block placement adds +1 over its span.
  for (let b = 0; b < T.k; b++) {
    const len = clues[b];
    for (let s = 0; s + len <= n; s++) {
      if (!T.noEmpty(s, s + len)) continue;
      let before;
      if (s === 0) before = b === 0;
      else before = cells[s - 1] !== 1 && T.pref[(s - 1) * T.W + b];
      if (!before) continue;
      const e = s + len;
      let after;
      if (e === n) after = b + 1 === T.k;
      else after = cells[e] !== 1 && T.suff[(e + 1) * T.W + (b + 1)];
      if (!after) continue;
      diff[s]++;
      diff[e]--;
    }
  }
  let run = 0;
  for (let p = 0; p < n; p++) {
    run += diff[p];
    if (cells[p] !== -1) { forced[p] = cells[p]; continue; }
    let canEmpty = 0;
    for (let b = 0; b <= T.k; b++) {
      if (T.pref[p * T.W + b] && T.suff[(p + 1) * T.W + b]) { canEmpty = 1; break; }
    }
    const canFill = run > 0;
    if (!canEmpty && !canFill) return { ok: false, forced: null };
    if (canFill && !canEmpty) forced[p] = 1;
    else if (canEmpty && !canFill) forced[p] = 0;
    else forced[p] = -1;
  }
  return { ok: true, forced };
}

// Forward counting DP: fwd[i][b] = ways to cover the first i cells with the
// first b blocks (capped at cap). Returned table uses stride W = k+1.
function countFwd(clues, cells, cap) {
  const n = cells.length;
  const k = clues.length;
  const W = k + 1;
  const S = scratch(n, k);
  const { cnt, emptyPref } = S;
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (cells[i] === 0 ? 1 : 0);
  const noEmpty = (a, b) => emptyPref[b] - emptyPref[a] === 0;
  cnt[0] = 1;
  for (let b = 1; b <= k; b++) cnt[b] = 0; // row 0 holds no block; never written below
  for (let i = 1; i <= n; i++) cnt[i * W] = cells[i - 1] !== 1 ? cnt[(i - 1) * W] : 0;
  for (let b = 1; b <= k; b++) {
    const len = clues[b - 1];
    for (let i = 1; i <= n; i++) {
      let v = cells[i - 1] !== 1 ? cnt[(i - 1) * W + b] : 0;
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (s === 0) v += cnt[b - 1]; // cnt[0][b-1]
        else if (cells[s - 1] !== 1) v += cnt[(s - 1) * W + (b - 1)];
      }
      cnt[i * W + b] = v >= cap ? cap : v;
    }
  }
  return cnt;
}

// Backward counting DP: bwd[i][b] = ways to cover cells i..n-1 with blocks b..k-1.
// Uses the same scratch `cnt` buffer, so callers must consume fwd before bwd.
function countBwd(clues, cells, cap) {
  const n = cells.length;
  const k = clues.length;
  const W = k + 1;
  const S = scratch(n, k);
  const { cnt, emptyPref } = S;
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (cells[i] === 0 ? 1 : 0);
  const noEmpty = (a, b) => emptyPref[b] - emptyPref[a] === 0;
  cnt[n * W + k] = 1;
  for (let i = n - 1; i >= 0; i--) cnt[i * W + k] = cells[i] !== 1 ? cnt[(i + 1) * W + k] : 0;
  for (let b = k - 1; b >= 0; b--) {
    const len = clues[b];
    for (let i = n; i >= 0; i--) {
      let v = i < n && cells[i] !== 1 ? cnt[(i + 1) * W + b] : 0;
      const e = i + len;
      if (e <= n && noEmpty(i, e)) {
        if (e === n) v += cnt[n * W + (b + 1)];
        else if (cells[e] !== 1) v += cnt[(e + 1) * W + (b + 1)];
      }
      cnt[i * W + b] = v >= cap ? cap : v;
    }
  }
  return cnt;
}

// For each cell, the fraction of the line's valid completions in which it is
// filled (0..1; already-known cells report their value). Exact up to the cap.
function cellFractions(clues, cells) {
  const n = cells.length;
  const k = clues.length;
  const W = k + 1;
  const CAP = 1e15;
  const fwd = countFwd(clues, cells, CAP).slice();
  const bwd = countBwd(clues, cells, CAP);
  const total = fwd[n * W + k];
  const frac = new Float64Array(n);
  const S = scratch(n, k);
  const { emptyPref } = S;
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (cells[i] === 0 ? 1 : 0);
  const noEmpty = (a, b) => emptyPref[b] - emptyPref[a] === 0;
  const diff = new Float64Array(n + 1);
  for (let b = 0; b < k; b++) {
    const len = clues[b];
    for (let s = 0; s + len <= n; s++) {
      if (!noEmpty(s, s + len)) continue;
      let pre;
      if (s === 0) pre = b === 0 ? 1 : 0;
      else pre = cells[s - 1] !== 1 ? fwd[(s - 1) * W + b] : 0;
      if (!pre) continue;
      const e = s + len;
      let suf;
      if (e === n) suf = b + 1 === k ? 1 : 0;
      else suf = cells[e] !== 1 ? bwd[(e + 1) * W + (b + 1)] : 0;
      if (!suf) continue;
      const w = pre * suf;
      diff[s] += w;
      diff[e] -= w;
    }
  }
  let run = 0;
  for (let p = 0; p < n; p++) {
    run += diff[p];
    if (cells[p] !== -1) frac[p] = cells[p];
    else frac[p] = total > 0 ? run / total : 0.5;
  }
  return frac;
}

// Number of valid completions of a line, capped at cap.
function countLine(clues, cells, cap) {
  const n = cells.length;
  const k = clues.length;
  const W = k + 1;
  const cnt = countFwd(clues, cells, cap);
  return cnt[n * W + k];
}

// Enumerate every valid completion of a line (each a full Int8Array), or null when
// there are more than limit of them. Deterministic order: empty cell first, then
// a block starting here, scanning left to right.
function placementsOf(clues, cells, limit) {
  const n = cells.length;
  const T = lineTables(clues, cells);
  if (!T.pref[n * T.W + T.k]) return [];
  const out = [];
  const cur = new Int8Array(n).fill(-1);
  const dfs = (pos, b) => {
    if (out.length > limit) return false;
    if (b === T.k) {
      for (let p = pos; p < n; p++) if (cells[p] === 1) return true; // dead end
      for (let p = pos; p < n; p++) cur[p] = 0;
      out.push(cur.slice());
      for (let p = pos; p < n; p++) cur[p] = -1;
      return out.length <= limit;
    }
    // Cell pos empty.
    if (pos < n && cells[pos] !== 1) {
      if (T.pref[pos * T.W + b] && T.suff[(pos + 1) * T.W + b]) {
        cur[pos] = 0;
        if (!dfs(pos + 1, b)) return false;
        cur[pos] = -1;
      }
    }
    // Block b starts at pos.
    const len = clues[b];
    const e = pos + len;
    if (e <= n && T.noEmpty(pos, e) && (pos === 0 || cells[pos - 1] !== 1) && (e === n || cells[e] !== 1)) {
      const before = pos === 0 ? b === 0 : !!T.pref[(pos - 1) * T.W + b];
      const after = e === n ? b + 1 === T.k : !!T.suff[(e + 1) * T.W + (b + 1)];
      if (before && after) {
        for (let p = pos; p < e; p++) cur[p] = 1;
        if (e < n) cur[e] = 0;
        if (!dfs(e + 1, b + 1)) return false;
        for (let p = pos; p < e; p++) cur[p] = -1;
        if (e < n) cur[e] = -1;
      }
    }
    return true;
  };
  dfs(0, 0);
  return out.length <= limit ? out : null;
}

// ---------------------------------------------------------------- propagation
// grid: Int8Array(W*H), -1 unknown, 0 empty, 1 filled. Worklist over lines;
// `initial` lists the lines to start dirty (null = all lines). A line is re-run
// only when a crossing cell changed. Mutates grid in place.
// Returns { ok, solved }.
function propagate(grid, W, H, rowClues, colClues, initial) {
  const N = H + W;
  const dirty = new Uint8Array(N);
  const queue = [];
  const mark = (li) => { if (!dirty[li]) { dirty[li] = 1; queue.push(li); } };
  if (initial) for (const li of initial) mark(li);
  else for (let i = 0; i < N; i++) mark(i);
  let head = 0;
  const buf = new Int8Array(Math.max(W, H));
  while (head < queue.length) {
    const li = queue[head++];
    if (!dirty[li]) continue;
    dirty[li] = 0;
    const isRow = li < H;
    const idx = isRow ? li : li - H;
    const len = isRow ? W : H;
    const clues = isRow ? rowClues[idx] : colClues[idx];
    for (let p = 0; p < len; p++) buf[p] = isRow ? grid[idx * W + p] : grid[p * W + idx];
    const res = solveLine(clues, buf.subarray(0, len));
    if (!res.ok) return { ok: false, solved: false };
    const forced = res.forced;
    for (let p = 0; p < len; p++) {
      if (buf[p] === -1 && forced[p] !== -1) {
        if (isRow) {
          grid[idx * W + p] = forced[p];
          mark(H + p);
        } else {
          grid[p * W + idx] = forced[p];
          mark(p);
        }
      }
    }
  }
  for (let i = 0; i < W * H; i++) if (grid[i] === -1) return { ok: true, solved: false };
  return { ok: true, solved: true };
}

// ---------------------------------------------------------------- search
const MAX_DEPTH = 500; // stack-safety backstop; branching always fixes >= 1 cell
const PLACEMENT_LIMIT = 64;

// Precondition: grid is at a fixpoint (propagated), not solved, no contradiction.
// Each call consumes one node. Children are propagated incrementally from the
// branch's changed cells only.
function search(grid, W, H, rowClues, colClues, budget, depth) {
  if (budget.nodes <= 0 || budget.perPuzzle <= 0 || LINES_LEFT <= 0 || LINES_TOTAL_LEFT <= 0 || depth >= MAX_DEPTH) return null;
  budget.nodes--;
  budget.perPuzzle--;
  // Most-constrained unfixed line: fewest unknown cells (rows first, lowest index).
  let best = null;
  for (let y = 0; y < H; y++) {
    let u = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === -1) u++;
    if (u > 0 && (!best || u < best.unknowns)) best = { isRow: true, idx: y, unknowns: u };
  }
  for (let x = 0; x < W; x++) {
    let u = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === -1) u++;
    if (u > 0 && (!best || u < best.unknowns)) best = { isRow: false, idx: x, unknowns: u };
  }
  if (!best) return grid; // solved (unreachable: caller checks the fixpoint)
  const n = best.isRow ? W : H;
  const cells = new Int8Array(n);
  const clues = best.isRow ? rowClues[best.idx] : colClues[best.idx];
  if (best.isRow) for (let x = 0; x < W; x++) cells[x] = grid[best.idx * W + x];
  else for (let y = 0; y < H; y++) cells[y] = grid[y * W + best.idx];
  const cnt = countLine(clues, cells, PLACEMENT_LIMIT + 1);
  if (cnt <= PLACEMENT_LIMIT) {
    const pls = placementsOf(clues, cells, PLACEMENT_LIMIT);
    if (pls) {
      for (const pl of pls) {
        const g2 = grid.slice();
        const dirty = [];
        if (best.isRow) {
          for (let x = 0; x < W; x++) {
            if (g2[best.idx * W + x] !== pl[x]) { g2[best.idx * W + x] = pl[x]; dirty.push(H + x); }
          }
        } else {
          for (let y = 0; y < H; y++) {
            if (g2[y * W + best.idx] !== pl[y]) { g2[y * W + best.idx] = pl[y]; dirty.push(y); }
          }
        }
        const prop = propagate(g2, W, H, rowClues, colClues, dirty);
        if (!prop.ok) continue;
        if (prop.solved) return g2;
        const r = search(g2, W, H, rowClues, colClues, budget, depth + 1);
        if (r) return r;
        if (budget.nodes <= 0 || budget.perPuzzle <= 0 || LINES_LEFT <= 0 || LINES_TOTAL_LEFT <= 0) return null;
      }
      return null;
    }
  }
  // Single-cell branch on the most balanced unknown cell of the chosen line:
  // the cell whose share of the line's completions is closest to half filled,
  // so the two branches split the search space most evenly. Try the likelier
  // value first.
  const frac = cellFractions(clues, cells);
  let p0 = -1;
  let bestGap = 2;
  for (let p = 0; p < n; p++) {
    if (cells[p] !== -1) continue;
    const gap = Math.abs(frac[p] - 0.5);
    if (gap < bestGap) { bestGap = gap; p0 = p; }
  }
  const order = frac[p0] >= 0.5 ? [1, 0] : [0, 1];
  for (const v of order) {
    const g2 = grid.slice();
    let dirty;
    if (best.isRow) { g2[best.idx * W + p0] = v; dirty = [best.idx, H + p0]; }
    else { g2[p0 * W + best.idx] = v; dirty = [p0, H + best.idx]; }
    const prop = propagate(g2, W, H, rowClues, colClues, dirty);
    if (!prop.ok) continue;
    if (prop.solved) return g2;
    const r = search(g2, W, H, rowClues, colClues, budget, depth + 1);
    if (r) return r;
    if (budget.nodes <= 0 || budget.perPuzzle <= 0 || LINES_LEFT <= 0 || LINES_TOTAL_LEFT <= 0) return null;
  }
  return null;
}

// ---------------------------------------------------------------- main
// Fixed work budgets (node counts, never the clock): per-puzzle cap by size plus
// one shared cap for the whole set, so the wall is bounded on any machine.
function nodeCap(width, height) {
  const m = Math.max(width, height);
  // Backstop only: the line-solve budget below is the real time bound, so
  // these are set high enough not to cut off a puzzle the line budget would
  // let through (e.g. set1 i005 solves in 555 nodes / ~150k lines).
  if (m <= 30) return 1000;
  if (m <= 50) return 5000;
  return 2000;
}
const GLOBAL_NODE_CAP = 15000;

// Per-puzzle line-solve caps by size (~20-24 us per solveLine; 550k lines
// total is ~13 s worst case). Medium gets 200k so a puzzle like set1 i005
// (~150-170k lines, 555 nodes) can solve, while a cascade-heavy puzzle like
// set3 i005 (~1664 lines/node) is cut off after ~120 nodes instead of
// burning 40 s on a 1000-node cap. Big puzzles get only 50k: none solved in
// 12 tries across practice + 3 generated sets, so there is no point letting
// them burn a large budget.
function lineCap(width, height) {
  const m = Math.max(width, height);
  if (m <= 30) return 20000;
  if (m <= 50) return 200000;
  return 50000;
}
const GLOBAL_LINE_CAP = 550000;

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const budget = { nodes: GLOBAL_NODE_CAP, perPuzzle: 0 };
LINES_TOTAL_LEFT = GLOBAL_LINE_CAP;

for (const id of readdirSync(INPUT).sort()) {
  const { width, height, rows, cols } = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
  const grid = new Int8Array(width * height).fill(-1);
  let out = grid;
  LINES_LEFT = Math.min(lineCap(width, height), LINES_TOTAL_LEFT);
  const prop = propagate(grid, width, height, rows, cols, null);
  if (prop.ok && !prop.solved) {
    budget.perPuzzle = Math.min(nodeCap(width, height), budget.nodes);
    const solved = search(grid, width, height, rows, cols, budget, 0);
    if (solved) out = solved;
    // else: best effort is the propagated fixpoint grid (unknowns written as '.')
  }
  const lines = [];
  for (let y = 0; y < height; y++) {
    let s = '';
    for (let x = 0; x < width; x++) s += out[y * width + x] === 1 ? '#' : '.';
    lines.push(s);
  }
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), lines.join('\n') + '\n');
}
