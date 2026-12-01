# Pilot feasibility (Phase B)

Warehouse, first 32 seeds, post-breakdown instance at t0: map + broken robot cells as obstacles,
healthy robots start at their t0 positions, goals unchanged. LaCAM (no goal reassignment), time limit 10 s, 4 parallel workers. Certified = LaCAM solves all healthy robots and makespan <= 128 - t0.

LaCAM is anytime: it refines until the time limit, so results depend slightly on timing and may differ between runs.

No certificate does not mean unsolvable: LaCAM is incomplete within a time limit and not makespan-optimal.

| N | rho | k | instances | certified | no cert: BFS-unreachable | no cert: timeout | no cert: LaCAM failed | no cert: makespan long |
|---|---|---|---|---|---|---|---|---|
| 64 | 5% | 3 | 32 | 30 | 2 | 0 | 0 | 0 |
| 64 | 10% | 6 | 32 | 30 | 2 | 0 | 0 | 0 |
| 128 | 5% | 6 | 32 | 22 | 10 | 0 | 0 | 0 |
| 128 | 10% | 13 | 32 | 16 | 16 | 0 | 0 | 0 |

## BFS

| N | rho | instances with unreachable robots | unreachable robots (total) | of which goal under a broken robot |
|---|---|---|---|---|
| 64 | 5% | 2 | 2 | 2 |
| 64 | 10% | 2 | 3 | 3 |
| 128 | 5% | 10 | 12 | 12 |
| 128 | 10% | 16 | 24 | 23 |

## LaCAM

| N | rho | solved | makespan mean (min-max) | budget 128-t0 mean (min-max) | wall s mean (max) |
|---|---|---|---|---|---|
| 64 | 5% | 30/30 | 37.3 (19-80) | 99.8 (88-123) | 10.5 (11.6) |
| 64 | 10% | 30/30 | 37.6 (20-62) | 99.8 (88-123) | 10.6 (11.6) |
| 128 | 5% | 22/22 | 50.5 (31-60) | 104.4 (88-122) | 10.3 (10.4) |
| 128 | 10% | 16/16 | 52.5 (41-66) | 105.6 (88-122) | 10.3 (10.5) |

## Free 4-neighbors of broken cells

Counted on the static map with all broken cells as obstacles.

| N | rho | broken cells | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|---|---|
| 64 | 5% | 96 | 0 (0%) | 0 (0%) | 4 (4%) | 43 (45%) | 49 (51%) |
| 64 | 10% | 192 | 0 (0%) | 2 (1%) | 6 (3%) | 88 (46%) | 96 (50%) |
| 128 | 5% | 192 | 0 (0%) | 1 (1%) | 16 (8%) | 84 (44%) | 91 (47%) |
| 128 | 10% | 416 | 0 (0%) | 7 (2%) | 45 (11%) | 194 (47%) | 170 (41%) |

LaCAM total wall time: 4.4 min. Raw rows: `results/pilot/feasibility.jsonl`.
