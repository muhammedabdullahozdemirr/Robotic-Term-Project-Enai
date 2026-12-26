# Robotic Term Project MAPF

YZV406E Robotics term project, Team EnAi.

We study how MAPF-GPT (Andreychuk et al., AAAI 2025) behaves when robots break down during execution in POGEMA.
At one onset step t0 a share rho of the robots stops forever. We make the policy more robust by only changing its
observations (M1): broken robots become obstacles in the cost-to-go and greedy-action tokens. There is no retraining;
we use the released 2M and 6M weights. We compare how robots learn about breakdowns (reported or inferred, global or
local) and three ways to show a broken neighbour in the observation (static copy, "no direction", hidden).

## Layout

```
enai/
  base/      upstream.py (paths to MAPF-GPT, map registration, weights), replay.py (env, scenarios, t0 rule, replay)
  method/    m1.py (M1 observation), belief.py (per-robot belief sets B_i, own-cell rule iii, fallback rule iv), variants.py (reported and
             inferred, global and local, detection metrics), ablations.py (ablation switches), tokens_hidden.py,
             tokens_nodir.py (token options), temporary.py (temporary breakdowns, d = 20)
  eval/      feasibility.py (LaCAM certificate), lacam.py (LaCAM loader), lacam_free.py (LaCAM without breakdowns),
             records.py (jsonl loading, CI), recovery.py (no-breakdown value, recovered share bootstrap),
             aggregate.py (per-scenario means, paired differences)
  run/       make_scenarios.py, runner.py (B1 and M1 episodes), core.py (information variants), ablation_runs.py,
             hidden_temporary.py, step_timing.py
  report/    tables.py (T1-T10), figures_core.py; fig_stall.py, fig_pogema.py, video_pogema.py (one scene,
             --methods B1 M1 GN HD, M1 = the table method; shared choice in methods.py)
  repro/     reproduce.py, summarize_reproduction.py (paper reproduction), device_check.py (MPS vs CPU)
  checks/    history_sensitivity.py (does the model use the action history), mechanism.py (wait rates near broken robots)
tests/       pytest tests (47)
scripts/     run_all.sh (all experiments in run order), make_zip.sh (submission archive)
env/         overrides.txt (pogema pins), requirements.lock.txt (exact environment of all runs)
docs/proposal/  first_round/ and second_round/ (submitted) project proposal
results/
  scenarios/<suite>/   breakdown scenarios, LaCAM certificates (feasibility.jsonl), LaCAM no-breakdown costs
  episodes/<suite>/    one row per episode, all methods
  final/               tables T1-T10 (CSV + vector PDF)
  figures/  reproduction/  checks/
  archive/pilot_v1/    pilot rows before the final protocol (used only by two tests, not by the tables)
  archive/figures_pilot/  first scene figure, drawn with the pilot M1
third_party/MAPF-GPT/  unmodified upstream code, git submodule pinned to d630744
```

Suites: `warehouse` (seeds 0-31, 64 and 128 robots), `mazes` (maps 0-31, 32 and 48 robots), `random` (maps 0-31,
32 and 64 robots), `warehouse_2m` (2M model, 128 robots), `warehouse_unseen` and `mazes_unseen` (seeds or maps 32-63).

## Setup

Tested on Apple M2 Pro, macOS 27.2, Python 3.10.13, uv 0.9.5, torch 2.10 with MPS.

```bash
git clone --recurse-submodules https://github.com/muhammedabdullahozdemirr/Robotic-Term-Project-Enai.git enai-mapf
cd enai-mapf
uv venv --python 3.10 .venv
source .venv/bin/activate
uv pip install -r env/requirements.lock.txt --override env/overrides.txt
cmake -S third_party/MAPF-GPT/dataset/lacam -B lacam-build -DCMAKE_BUILD_TYPE=Release
cmake --build lacam-build -j8
```

Without the lock file, the upstream route also works:
`uv pip install -r third_party/MAPF-GPT/docker/requirements.txt --override env/overrides.txt` and `uv pip install cmake pytest`.

Notes:

- The submodule must stay at `d630744`. Do not run `git submodule update --remote`.
- `env/overrides.txt` pins pogema `2ed519e` and pogema-toolbox `8556e1f`. The toolbox branch in the upstream
  requirements breaks `example.py`, and later pogema commits change the `soft` collision system used in evaluation.
- Weights (2M, 6M, 85M) download from Hugging Face on first use. The C++ observation generator compiles on first import
  (about 30 s). Homebrew `libomp` is optional.
- LaCAM builds as `liblacam.dylib` on macOS. `enai/eval/lacam.py` loads it from `lacam-build/` with ctypes, so the
  upstream wrapper is not used.
- Use `--device mps` (default). `--device cpu` works and is slower.

## Running

All commands run from the repository root with the venv active. `scripts/run_all.sh` lists every experiment in the
order it was run, with measured times (about 75 h in total on one M2 Pro). Every run command resumes and skips episodes
that are already in its output file, so with the committed results nothing is re-run.

| Table | Content | Inputs (steps in `run_all.sh`) | Time |
|---|---|---|---|
| T1 | main table: no breakdown, B1, M1 static, no direction, hidden | 2, 3, 4, 7, 8, 9 | about 32 h |
| T2 | information variants and detection metrics | 4, 5, 11, 13 | about 21 h |
| T3 | T sweep (T = 3, 5, 8) | 5, 6 | about 5 h more |
| T4 | ablations | 7 | about 6.3 h |
| T5 | temporary breakdowns | 10 | about 6.5 h |
| T6 | Random maps and the 2M model | 12 | about 1.5 h |
| T7 | remaining failures, distance to broken robots, LaCAM cost gap | 3, 4, 7, 8 | shared with T1 |
| T8 | hypotheses H1-H4 | inputs of T1, T2, T5 | - |
| T9 | runtime per step | 14 | 10 min |
| T10 | reached fraction (all healthy and reachable robots), strict success on certified instances | inputs of T1 | - |

Tables from the committed results (about 10 s), then the figures (about 8 min):

```bash
python -m enai.report.tables
python -m enai.report.figures_core
python -m enai.report.fig_stall --k 48
python -m enai.report.fig_stall --n 128 --seed 0 --rho 0.1 --methods B1 M1 GN --k 88
python -m enai.report.fig_pogema
python -m enai.report.fig_pogema --n 128 --seed 0 --rho 0.1 --methods B1 M1 GN --step 120
python -m enai.report.video_pogema
python -m enai.report.video_pogema --n 128 --seed 0 --rho 0.1 --methods B1 M1 GN
```

Two videos are committed in `results/figures/` (POGEMA rendering, side-by-side panels, stream 0, steps 0-128):

- `pogema_warehouse_N64_seed014_rho0.05_s0_B1-M1.mp4`: Warehouse, 64 robots, 5 % broken at t0 = 21. B1 fails with
  robots stuck next to a broken robot; M1 brings all reachable robots to their goals. Made by
  `python -m enai.report.video_pogema`.
- `pogema_warehouse_N128_seed000_rho0.1_s0_B1-M1-GN.mp4`: Warehouse, 128 robots, 10 % broken at t0 = 32. B1 and M1
  (static copy) fail; M1 (no direction) succeeds. Made by
  `python -m enai.report.video_pogema --n 128 --seed 0 --rho 0.1 --methods B1 M1 GN`.

Broken robots turn red at t0. A panel that finishes early holds its last frame.

Paper reproduction (official eval configs, about 2.8 h): step 1 of `run_all.sh`.

### Quick check on CPU (about 2 min)

```bash
python -m enai.run.runner --suite warehouse --agents 64 --seeds 2 --rhos 0.05 --device cpu --out /tmp/demo.jsonl
```

It runs B1 and M1 on two Warehouse scenarios with 64 robots and 5 % broken robots, and prints success and cost per
episode. On the first run the model weights download from Hugging Face; the "about 2 min" is the time after the
download has finished.

### Tests

```bash
python -m pytest
```

47 tests, about 30 min on MPS.

## Definitions

- **Reachable robot:** a healthy robot that is not on a goal held by a broken robot and is not cut off from its goal by
  broken robots (BFS at t0).
- **Success:** all reachable robots are at their goal at the end of the episode (128 steps).
- **Cost:** mean over reachable robots of the step of last arrival, counted from t0. A robot that never arrives gets the
  step budget.
- **No breakdown (same robots):** the rho = 0 run of the same instance and stream, scored on the robots that are
  reachable in the breakdown scenario.
- **Streams:** every scenario is run with up to three sampling streams (sampler reseeded at t0). Means are taken over
  streams inside a scenario first, then over scenarios.
- **Reached fraction:** share of robots at their goal at the end; T10 gives it over all healthy robots and over
  reachable robots only.
- **Strict success:** all healthy robots (not only the reachable ones) are at their goal. T10 reports it only on
  LaCAM-certified instances. A certificate needs every healthy robot to reach its goal, so there strict success and
  success are the same number.
- **Paired difference:** per scenario, A - B on the streams both methods share, then mean over scenarios.
- **Recovered share:** (M1 - B1) / (no breakdown - B1) in success, on the streams all three have.
- **95 % CI:** success rates and shares use a percentile bootstrap over scenarios (2000 samples); costs and paired
  differences use mean +- 1.96 sd / sqrt(n) over scenarios.

## Third-party code and licenses

`third_party/MAPF-GPT` is the unmodified upstream repository at commit `d630744`. Our code only imports it.

- MAPF-GPT, MIT license: Andreychuk, Yakovlev, Panov, Skrynnik. MAPF-GPT: Imitation Learning for Multi-Agent
  Pathfinding at Scale. AAAI 2025. https://github.com/CognitiveAISystems/MAPF-GPT
- POGEMA, MIT license (pogema-toolbox: Apache-2.0): Skrynnik et al. POGEMA: A Benchmark Platform for Cooperative
  Multi-Agent Pathfinding. ICLR 2025. https://github.com/Cognitive-AI-Systems/pogema
- LaCAM3 by Keisuke Okumura, as shipped in `third_party/MAPF-GPT/dataset/lacam/lacam3`: Okumura. Engineering LaCAM*:
  Towards Real-Time, Large-Scale, and Near-Optimal Multi-Agent Pathfinding. AAMAS 2024. https://github.com/Kei18/lacam3

Results in `results/final/` were produced from commit `089e987`.
