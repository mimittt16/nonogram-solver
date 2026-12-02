# nonogram-solver

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/mimittt16/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/mimittt16/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A from-scratch nonogram solver in one dependency-free `main.ts` (Node 22).

How it works: every row and column is solved as a line — all placements
consistent with the fixed cells are enumerated (counting DP with BigInt) and
intersected to fix forced cells, iterated to a fixpoint. On top of that a
backtracking search branches on the most-constrained line (fewest placements)
or, when placements are many, on the unknown cell whose share of completions
is closest to half filled, with propagation after every guess. Work budgets
are fixed counts, never the clock, so two runs are byte-identical: the budget
is counted in line solves (one solveLine call costs ~20–24 µs on any puzzle,
while one search node costs 6–40 ms depending on the propagation cascade),
capped per puzzle by size and globally for the whole set.

Practice set: **500,000** (5/10 solved) vs house baseline line-guess 1.0.0
at 200,000 — total runtime ~14 s locally for all 10 puzzles (60 s wall).
Three extra generated sets score 500,000 / 400,000 / 400,000.
