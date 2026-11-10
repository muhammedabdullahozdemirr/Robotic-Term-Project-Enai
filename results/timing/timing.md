# Phase 1 timing (2026-11-11)

Apple M4, 16 GB, torch 2.10. Animation off. One warm-up episode excluded. Raw data: `episode_timing.jsonl`, `backends.jsonl`.

## Per step, single process

Mazes `validation-mazes-seed-000`, seed 0. ms per environment step (all agents).

| model | device | 16 agents | 32 agents | 64 agents |
|---|---|---|---|---|
| 2M | mps | 24 | 31 | 64 |
| 2M | cpu | 78 | 151 | 301 |
| 6M | mps | 41 | 85 | 162 |
| 6M | cpu | 204 | 409 | 822 |

CPU always runs torch with 1 thread: the upstream observation generator calls `omp_set_num_threads(1)`
(`mapf_gpt/observation_generator.h:115`), and torch shares the same OpenMP runtime. `--threads 6` has no effect.

Warehouse `wfi_warehouse`, 6M, mps: 136 ms/step (64 agents), 270 (128), 473 (192). About 2.1 to 2.5 ms per agent-step.

Puzzles `puzzle-00`, mps, ms/step: 2M 4 to 5, 6M 8 to 11, 85M 29 to 54 (2 to 4 agents).

## Parallel backends

6M, Mazes, 8 maps x {32, 64} agents = 16 episodes, wall time.

| backend | wall (s) |
|---|---|
| sequential, mps | 176 |
| batched, mps, batch 256 / 512 agents | 195 / 199 |
| batched, mps, batch 2048 | out of MPS memory |
| balanced_dask, cpu, 4 / 6 / 8 / 10 processes | 286 / 251 / 224 / 213 |
| balanced_dask, mps, 2 / 4 processes | 144 / 143 |

Fastest: `balanced_dask` with 2 processes on mps. More mps processes do not help (shared GPU).
