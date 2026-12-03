# Nonogram Solver

A fast, deterministic nonogram solver in TypeScript (Node 22, no
dependencies), built for make.fun's **"Build the best nonogram solver,
2 December 2026"** bounty (`nonogram-solver-01-run-20261202`, $150 in USDC).

One program answers all 10 puzzles of a set in a single run: it reads
`/input/<id>/puzzle.txt` (`W H`, then the row clues, then the column
clues; an empty clue is written `0`) and writes
`/output/<id>/solution.txt` (`#` filled, `.` empty, one line per row).

## Algorithm

Exact DP line solving to a fixed point, then depth-first search:

- **Line solver** (`solveLine`): for one line and its clue, two
  prefix/suffix dynamic programs over the blocks decide, for each cell,
  whether it can be empty and whether some block can cover it. A cell
  forced both ways, or with no way at all, is a contradiction. The
  propagator runs this to a fixed point over all rows and columns.
- **Cell probing** (`probe`): near the root, each unknown cell is tried
  both ways on copies with seeded propagation; a value that contradicts
  is ruled out, and cells both trials agree on are set. Passes repeat
  until a full pass moves nothing. Probing only runs while few enough
  cells are unknown: a probe pass trials every unknown cell twice, so on
  a near-blank grid it costs tens of thousands of work units and sets
  almost nothing (measured on a 61x66 grid: one pass sets 1 cell for
  40,000 work). The competition's tiers separate cleanly here — the
  40-50 tier tops out at 2,500 cells (unknowns after propagation ~1,900,
  where probing solves the puzzle), while the 60-70 tier starts at
  3,600 cells (unknowns ~4,000, where probing is hopeless) — so the
  gate sits at 3,000 unknowns, between the two tiers.
- **Search** (`makeSearcher`): branches on the line with the fewest
  consistent placements (capped at 512; placements are counted and
  enumerated exactly), tries each placement in order of agreement with
  the line's own placement marginals, and filters placements by trial
  propagation first when the set is small. When no line is branchable,
  it falls back to a single cell, filled first.
- **Work budget**: the whole set runs under one deterministic budget
  counted in line solves — never the clock — so two runs on one set
  write byte for byte the same answers, as the competition requires.
  The budget also bounds the wall time: the grader kills a run past
  60 s and scores nothing, so the per-puzzle caps are sized to keep the
  set well inside the wall (see below). A puzzle that spends its slice
  is answered with its best partial grid (unknowns as empty): valid
  format, no points, and the rest of the set keeps its own budget.

## Results

Practice set (`kit/practice/input`), local run, Node 24:

| puzzle | size | result | work |
| --- | --- | --- | --- |
| i001 | 22x17 | solved | 142 |
| i002 | 23x20 | solved | 703 |
| i003 | 30x24 | solved | 273 |
| i004 | 26x21 | solved | 264 |
| i005 | 44x43 | solved | 75,582 |
| i006 | 49x40 | solved | 8,946 |
| i007 | 61x66 | unsolved | 50,000 (cap) |
| i008 | 60x67 | unsolved | 50,000 (cap) |
| i009 | 65x69 | unsolved | 50,000 (cap) |
| i010 | 65x68 | unsolved | 50,000 (cap) |

**Practice score: 600,000** (6 of 10 solved). Total wall time ~10 s
of the 60 s limit. The same 600,000 was reproduced on four freshly
generated sets from the kit's own generator (test-0 through test-3),
with wall times of 8–19 s — the solver is consistent on unseen draws
from the same distribution, not tuned to the practice set.

The 60-70 tier is the known limit of this entry: line solving alone
settles ~2 cells of ~4,000 there, every line has astronomically many
placements, and single-cell probing sets ~1 cell per 40,000 work, so
there is nothing for the search to branch on. The work budget is
deliberately spent on the tiers that do solve (the mid tier's largest
draws need ~540,000 work) rather than burned on the big tier.

## Run locally

```sh
mkdir -p out && MAKEFUN_INPUT_DIR=kit/practice/input MAKEFUN_OUTPUT_DIR=out \
  node main.ts
```

No dependencies, no network, no configuration. Node 22+ (erasable
TypeScript only).
