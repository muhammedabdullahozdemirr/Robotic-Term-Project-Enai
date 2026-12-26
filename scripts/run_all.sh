#!/usr/bin/env bash
# All experiments in the order they were run. Times: Apple M2 Pro, MPS, measured.
# Total about 75 h. Episode runs resume: finished episodes are skipped.
# Steps that would overwrite their output (reproduction, LaCAM certificates, checks) are skipped if it exists.
set -euo pipefail
cd "$(dirname "$0")/.."
once() { if [ -e "$1" ]; then echo "skip, $1 exists"; else shift; "$@"; fi; }
R=results/reproduction
E=results/episodes
W=(--suite warehouse --agents 128 64)
M=(--suite mazes --agents 48 32)
WU=(--suite warehouse_unseen --agents 128 64 --start 32 --seeds 32)
MU=(--suite mazes_unseen --agents 48 32 --start 32 --seeds 32)

# 1. Paper reproduction, official eval configs (about 2.8 h)
once $R/raw/05-puzzles python -m enai.repro.reproduce --sets 05-puzzles  # 8 min
once $R/raw/03-warehouse python -m enai.repro.reproduce --sets 01-random 02-mazes 03-warehouse --n 32  # 108 min
once $R/raw_mazes_rest python -m enai.repro.reproduce --sets 02-mazes --start 32 --n 96 \
  --out $R/raw_mazes_rest  # 54 min
once $R/raw_mazes_2m python -m enai.repro.reproduce --sets 02-mazes --models 2M --n 128 \
  --out $R/raw_mazes_2m  # 37 min
python -m enai.repro.summarize_reproduction  # <1 min

# 2. Scenarios: reference run, t0 rule, broken robots (about 25 min)
python -m enai.run.make_scenarios "${W[@]}"  # 6 min
python -m enai.run.make_scenarios "${M[@]}"  # 3 min
python -m enai.run.make_scenarios --suite random --agents 32 64  # 3 min
python -m enai.run.make_scenarios --suite warehouse_2m --agents 128  # 1 min
python -m enai.run.make_scenarios "${WU[@]}"  # 10 min
python -m enai.run.make_scenarios "${MU[@]}"  # 5 min

# 3. LaCAM feasibility certificate and no-breakdown LaCAM cost (about 35 min)
once results/scenarios/warehouse/feasibility.jsonl python -m enai.eval.feasibility "${W[@]}"  # 4 min
once results/scenarios/mazes/feasibility.jsonl python -m enai.eval.feasibility "${M[@]}"  # 3 min
once results/scenarios/random/feasibility.jsonl python -m enai.eval.feasibility --suite random --agents 32 64  # 3 min
once results/scenarios/warehouse_2m/feasibility.jsonl python -m enai.eval.feasibility --suite warehouse_2m --agents 128  # 1 min
once results/scenarios/warehouse_unseen/feasibility.jsonl python -m enai.eval.feasibility "${WU[@]}"  # 4 min
once results/scenarios/mazes_unseen/feasibility.jsonl python -m enai.eval.feasibility "${MU[@]}"  # 4 min
python -m enai.eval.lacam_free "${W[@]}"  # 3 min
python -m enai.eval.lacam_free "${M[@]}"  # 3 min
python -m enai.eval.lacam_free "${WU[@]}"  # 3 min
python -m enai.eval.lacam_free "${MU[@]}"  # 3 min

# 4. Core B1 and M1 (static copy), rho 5/10% and rho 0, three streams (about 7 h)
for s in 0 1 2; do
  python -m enai.run.runner "${W[@]}" --stream $s --out $E/warehouse/raw.jsonl  # 83 min
  python -m enai.run.runner "${W[@]}" --stream $s --rhos 0 --methods B1 --out $E/warehouse/raw.jsonl  # 14 min
  python -m enai.run.runner "${M[@]}" --stream $s --out $E/mazes/raw.jsonl  # 38 min
  python -m enai.run.runner "${M[@]}" --stream $s --rhos 0 --methods B1 --out $E/mazes/raw.jsonl  # 6 min
done

# 5. Information variants LR, GI, LI (T = 5), three streams (about 9.5 h)
for s in 0 1 2; do
  for X in W M; do
    if [ $X = W ]; then A=("${W[@]}"); f=$E/warehouse/variants.jsonl; else A=("${M[@]}"); f=$E/mazes/variants.jsonl; fi
    python -m enai.run.core "${A[@]}" --stream $s --T 5 --rhos 0.05 0.1 --methods LR GI LI --out $f  # W 105 min, M 53 min
    python -m enai.run.core "${A[@]}" --stream $s --T 5 --rhos 0 --methods GI LI --out $f  # W 25 min, M 11 min
  done
done

# 6. T sweep for the inferred variants, stream 0 (about 5 h)
for T in 3 8; do
  python -m enai.run.core "${W[@]}" --stream 0 --T $T --rhos 0.05 0.1 0 --methods GI LI --out $E/warehouse/tsweep_T$T.jsonl  # 100 min
  python -m enai.run.core "${M[@]}" --stream 0 --T $T --rhos 0.05 0.1 0 --methods GI LI --out $E/mazes/tsweep_T$T.jsonl  # 47 min
done

# 7. Ablations and token options, stream 0 (about 6.3 h)
for m in "GO GN" "CO GY" "HD HC" "X3"; do
  python -m enai.run.ablation_runs "${W[@]}" --stream 0 --rhos 0.05 0.1 --methods $m --out $E/warehouse/ablations.jsonl  # 33-82 min
  python -m enai.run.ablation_runs "${M[@]}" --stream 0 --rhos 0.05 0.1 --methods $m --out $E/mazes/ablations.jsonl  # 17-36 min
done

# 8. 'No direction' (GN) and hidden (HD) on core scenarios, streams 1 and 2 (about 3 h)
for s in 1 2; do
  python -m enai.run.ablation_runs "${W[@]}" --stream $s --rhos 0.05 0.1 --methods GN HD --out $E/warehouse/ablations.jsonl  # 63 min
  python -m enai.run.ablation_runs "${M[@]}" --stream $s --rhos 0.05 0.1 --methods GN HD --out $E/mazes/ablations.jsonl  # 28 min
done

# 9. Unseen scenarios: no breakdown, B1, M1, GN, HD, three streams (about 13.5 h)
for s in 0 1 2; do
  for X in WU MU; do
    if [ $X = WU ]; then A=("${WU[@]}"); f=warehouse_unseen; else A=("${MU[@]}"); f=mazes_unseen; fi
    python -m enai.run.runner "${A[@]}" --stream $s --rhos 0 --methods B1 --out $E/$f/raw.jsonl  # W 14 min, M 6 min
    python -m enai.run.runner "${A[@]}" --stream $s --out $E/$f/raw.jsonl  # W 83 min, M 35 min
    python -m enai.run.ablation_runs "${A[@]}" --stream $s --rhos 0.05 0.1 --methods GN HD --out $E/$f/ablations.jsonl  # W 71 min, M 29 min
  done
done

# 10. Temporary breakdowns (d = 20), three streams (about 6.5 h)
for s in 0 1 2; do
  python -m enai.run.hidden_temporary "${W[@]}" --stream $s --rhos 0.05 0.1 --methods TB1 TM1 THD --out $E/warehouse/temporary.jsonl  # 89 min
  python -m enai.run.hidden_temporary "${M[@]}" --stream $s --rhos 0.05 0.1 --methods TB1 TM1 THD --out $E/mazes/temporary.jsonl  # 40 min
done

# 11. Local-reported and global-inferred with hiding (LRH, GIH) (about 2.5 h)
python -m enai.run.hidden_temporary "${W[@]}" --stream 0 --T 5 --rhos 0.05 0.1 --methods LRH GIH --out $E/warehouse/hidden_variants.jsonl  # 69 min
python -m enai.run.hidden_temporary "${M[@]}" --stream 0 --T 5 --rhos 0.05 0.1 --methods LRH GIH --out $E/mazes/hidden_variants.jsonl  # 32 min
for s in 0 1 2; do
  python -m enai.run.hidden_temporary "${W[@]}" --stream $s --T 5 --rhos 0 --methods GIH --out $E/warehouse/hidden_variants.jsonl  # 13 min
  python -m enai.run.hidden_temporary "${M[@]}" --stream $s --T 5 --rhos 0 --methods GIH --out $E/mazes/hidden_variants.jsonl  # 7 min
done

# 12. Random maps and the 2M model: no breakdown, B1, M1, HD, stream 0 (about 1.5 h)
for X in "random 64 32" "warehouse_2m 128"; do
  set -- $X; S=$1; shift
  python -m enai.run.runner --suite $S --agents "$@" --stream 0 --rhos 0 --methods B1 --out $E/$S/raw.jsonl  # 4 min
  python -m enai.run.runner --suite $S --agents "$@" --stream 0 --out $E/$S/raw.jsonl  # 24-32 min
  python -m enai.run.ablation_runs --suite $S --agents "$@" --stream 0 --rhos 0.05 0.1 --methods HD --out $E/$S/ablations.jsonl  # 11-13 min
done

# 13. Local-reported and global-inferred with 'no direction' (LRN, GIN) (about 2 h)
python -m enai.method.tokens_nodir "${W[@]}" --stream 0 --rhos 0 0.05 0.1 --methods GIN --out $E/warehouse/nodir_variants.jsonl  # 41 min
python -m enai.method.tokens_nodir "${W[@]}" --stream 0 --rhos 0.05 0.1 --methods LRN --out $E/warehouse/nodir_variants.jsonl  # 31 min
python -m enai.method.tokens_nodir "${M[@]}" --stream 0 --rhos 0 0.05 0.1 --methods GIN --out $E/mazes/nodir_variants.jsonl  # 20 min
python -m enai.method.tokens_nodir "${M[@]}" --stream 0 --rhos 0.05 0.1 --methods LRN --out $E/mazes/nodir_variants.jsonl  # 15 min
for s in 1 2; do
  python -m enai.method.tokens_nodir "${W[@]}" --stream $s --T 5 --rhos 0 --methods GIN --out $E/warehouse/nodir_variants.jsonl  # 13 min
  python -m enai.method.tokens_nodir "${M[@]}" --stream $s --T 5 --rhos 0 --methods GIN --out $E/mazes/nodir_variants.jsonl  # 7 min
done

# 14. Runtime per step, idle machine (10 min)
python -m enai.run.step_timing --suite warehouse --n 128 --seeds 0 1 2 --rho 0.1 --device mps --out $E/timing.jsonl

# 15. Checks: device, action history, mechanism (about 75 min)
once results/checks/devcheck.json python -m enai.repro.device_check devcheck  # 5 min
once results/checks/history_test.json python -m enai.checks.history_sensitivity  # 20 s
once results/checks/check_a.jsonl python -m enai.checks.mechanism --part a  # 5 min, CPU
python -m enai.checks.mechanism --part b  # 64 min, CPU

# 16. Tables and figures (about 8 min)
python -m enai.report.tables  # 10 s
python -m enai.report.figures_core  # 6 s
T3=(--n 128 --seed 0 --rho 0.1 --methods B1 M1 GN)
python -m enai.report.fig_stall --k 48  # 30 s
python -m enai.report.fig_stall "${T3[@]}" --k 88  # 1 min
python -m enai.report.fig_pogema  # 30 s
python -m enai.report.fig_pogema "${T3[@]}" --step 120  # 1 min
python -m enai.report.video_pogema  # 1 min
python -m enai.report.video_pogema "${T3[@]}"  # 3 min
