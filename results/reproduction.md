# Reproduction check

Released MAPF-GPT weights, official `eval_configs`, unchanged upstream code (`d630744`).
Success = all agents at their goals within 128 steps (CSR). 95% CI = mean ± 1.96·sd/√n.

## Table 1 (MAPF-GPT-6M)

| set | subset | episodes | ours (%) | paper (%) | diff | wall time |
|---|---|---|---|---|---|---|
| Random | first 32 maps, agents [8, 16, 24, 32, 48, 64] | 192 | 97.4 ± 2.3 | 97.6 | -0.2 | 10 min |
| Mazes | first 32 maps, agents [8, 16, 24, 32, 48, 64] | 192 | 87.0 ± 4.8 | 74.6 | +12.4 | 16 min |
| Warehouse | first 32 seeds, agents [32, 64, 96, 128, 160, 192] | 192 | 76.6 ± 6.0 | 94.1 | -17.5 | 82 min |
| Puzzles | full, agents [2, 3, 4] | 480 | 94.0 ± 2.1 | 94.0 | -0.0 | 1 min |

### Success by number of agents (6M)

| set | agents | episodes | ours (%) |
|---|---|---|---|
| Random | 8 | 32 | 100.0 ± 0.0 |
| Random | 16 | 32 | 100.0 ± 0.0 |
| Random | 24 | 32 | 100.0 ± 0.0 |
| Random | 32 | 32 | 100.0 ± 0.0 |
| Random | 48 | 32 | 100.0 ± 0.0 |
| Random | 64 | 32 | 84.4 ± 12.8 |
| Mazes | 8 | 32 | 100.0 ± 0.0 |
| Mazes | 16 | 32 | 96.9 ± 6.1 |
| Mazes | 24 | 32 | 96.9 ± 6.1 |
| Mazes | 32 | 32 | 84.4 ± 12.8 |
| Mazes | 48 | 32 | 81.2 ± 13.7 |
| Mazes | 64 | 32 | 62.5 ± 17.0 |
| Warehouse | 32 | 32 | 100.0 ± 0.0 |
| Warehouse | 64 | 32 | 100.0 ± 0.0 |
| Warehouse | 96 | 32 | 96.9 ± 6.1 |
| Warehouse | 128 | 32 | 96.9 ± 6.1 |
| Warehouse | 160 | 32 | 59.4 ± 17.3 |
| Warehouse | 192 | 32 | 6.2 ± 8.5 |
| Puzzles | 2 | 160 | 100.0 ± 0.0 |
| Puzzles | 3 | 160 | 93.8 ± 3.8 |
| Puzzles | 4 | 160 | 88.1 ± 5.0 |

## Table 6 (Puzzles, full set)

SoC is averaged over all episodes, including failed ones.

| agents | model | episodes | success ours | success paper | SoC ours | SoC paper | wall time |
|---|---|---|---|---|---|---|---|
| 2 | 85M | 160 | 1.00 ± 0.00 | 1.00 ± 0.00 | 11.81 ± 1.36 | 11.37 ± 1.27 | 6 min (all agents) |
| 2 | 6M | 160 | 1.00 ± 0.00 | 1.00 ± 0.00 | 13.38 ± 2.05 | 12.69 ± 2.28 | 1 min (all agents) |
| 2 | 2M | 160 | 0.99 ± 0.02 | 0.99 ± 0.02 | 19.28 ± 5.78 | 16.73 ± 5.42 | 1 min (all agents) |
| 3 | 85M | 160 | 0.95 ± 0.03 | 0.99 ± 0.01 | 41.66 ± 12.37 | 27.92 ± 6.59 | 6 min (all agents) |
| 3 | 6M | 160 | 0.94 ± 0.04 | 0.99 ± 0.02 | 48.58 ± 13.82 | 36.23 ± 9.73 | 1 min (all agents) |
| 3 | 2M | 160 | 0.92 ± 0.04 | 0.96 ± 0.03 | 59.52 ± 15.59 | 51.07 ± 14.00 | 1 min (all agents) |
| 4 | 85M | 160 | 0.92 ± 0.04 | 0.99 ± 0.02 | 90.36 ± 20.45 | 66.30 ± 12.52 | 6 min (all agents) |
| 4 | 6M | 160 | 0.88 ± 0.05 | 0.91 ± 0.04 | 121.94 ± 25.73 | 101.35 ± 21.01 | 1 min (all agents) |
| 4 | 2M | 160 | 0.86 ± 0.05 | 0.89 ± 0.05 | 126.26 ± 25.80 | 122.19 ± 24.64 | 1 min (all agents) |

## Setup

- Device: Apple M4 (arm64), 16 GB, `mps`, torch 2.10.0.
- Backend: `balanced_dask`, 2 processes. Total wall time: 2.0 h.
- pogema `2ed519e`, pogema-toolbox `8556e1f` (see `docs/SETUP.md`).
- Actions are sampled; the MPS random generator differs from CUDA, so exact numbers are not expected to match.
- Raw per-episode results: `results/reproduction/raw/`.

## Notes

- Random and Puzzles match the paper within the CI.
- Warehouse is 17.5 points lower. The drop is at 160 and 192 agents; up to 128 agents we get 98.4%. The paper's Figure 3 also shows MAPF-GPT falling behind SCRIMP above 128 agents, so Table 1 may use a different agent range or checkpoint. Not resolved.
- Mazes is 12.4 points higher. Table 1 is an ablation table and its 6M column may not be the released checkpoint. Not resolved.
- Table 6 success rates are 0 to 7 points lower and SoC is higher for 3 and 4 agents, mostly for 85M. Our SoC includes failed episodes; the paper's averaging rule is not stated.
