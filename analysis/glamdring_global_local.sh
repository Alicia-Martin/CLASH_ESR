#!/bin/bash
# Global/local fits for CLASH on the cluster (fit_mixed_params_clash.py).
#
# Run from analysis/.
# Usage:  bash glamdring_global_local.sh <stage>      stages, in order:
#   check    verify the combined data/covariance pair (must say "0 wrong")
#   screen   all candidates, cheap settings                     (~150-400 s per candidate)
#   select   candidates within MARGIN nats of the best DL -> $OUT/cands_full.txt
#   full     converged fits of those, twice (seed 0 and seed 1)  (~15-35 min per candidate)
#   certify  seeds agree within 0.01 nats? the rest -> $OUT/cands_rerun.txt
#   rerun    another full run of the non-converged ones (seed 2); then certify again with
#            RUNS="full_s0 full_s1 rerun_s2"
#   table    final table: $OUT/final/global_local_final.csv, global_local_best100.txt
#
# Submit each MPI stage through the queue, e.g. (adapt to your usual addqueue line):
#   addqueue -s -q <queue> -n <NP> -m 4 /bin/bash glamdring_global_local.sh screen
# Every stage is resumable: re-submitting skips candidates already in
# <outdir>/intermediate_results/results_rank_<r>.txt (same NP needed for the split).
# Memory: ~1-2 GB per rank (the codelen integral fallback is chunked).
set -euo pipefail

NP=${NP:-64}                      # MPI ranks
MARGIN=${MARGIN:-10}              # nats above the best DL kept after the screen
CANDS=${CANDS:-results_sqrt_grid/reoptimised/final_combined_dedup/gl_ref0/global_local_funcs_duplicate.txt}
OUT=${OUT:-results_sqrt_grid/reoptimised/global_local_fits}
PY=${PY:-python}

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export XLA_FLAGS=--xla_cpu_multi_thread_eigen=false

DATA=${DATA:-../data/CLASH_fixed_cosmo/all_clash_esd.txt}   # pair written by make_combined_clash_data.py
COV=${COV:-../data/CLASH_fixed_cosmo/all_clash_cov_matrix.npy}
FIT="$PY fit_mixed_params_clash.py --optimiser joint --num-points 5000 --data $DATA --cov $COV"
stage=${1:?stage: check|screen|select|full|certify|rerun|table}
mkdir -p "$OUT"

case $stage in
  check)
    # checks the combined pair against the per-cluster files in esr/data_fixed_cosmo/
    $PY make_combined_clash_data.py --check "$DATA" "$COV" --data-dir ../data/CLASH_fixed_cosmo ;;
  screen)
    $PY make_combined_clash_data.py --check "$DATA" "$COV" --data-dir ../data/CLASH_fixed_cosmo | tail -1 | grep -q " 0 wrong" || { echo "data/cov pair is mispaired: $DATA $COV"; exit 1; }
    mpirun -np "$NP" $FIT --cands "$CANDS" --outdir "$OUT/screen" --mode screen --seed 0 ;;
  select)
    $PY gl_stages.py select --screen "$OUT/screen" ${TOP:+--top "$TOP"} --margin "$MARGIN" --out "$OUT/cands_full.txt" ;;
  full)
    mpirun -np "$NP" $FIT --cands "$OUT/cands_full.txt" --outdir "$OUT/full_s0" --mode full --seed 0
    mpirun -np "$NP" $FIT --cands "$OUT/cands_full.txt" --outdir "$OUT/full_s1" --mode full --seed 1 ;;
  certify)
    RUNS=${RUNS:-"full_s0 full_s1"}
    $PY gl_stages.py certify --runs $(for r in $RUNS; do echo "$OUT/$r"; done) --out "$OUT/cands_rerun.txt" ;;
  rerun)
    SEED=${SEED:-2}
    mpirun -np "$NP" $FIT --cands "$OUT/cands_rerun.txt" --outdir "$OUT/rerun_s$SEED" --seed "$SEED" \
        --n-random 60 --n-inner 60 ;;           # profile polish on (default)
  table)
    RUNS=${RUNS:-"full_s0 full_s1"}
    $PY gl_stages.py table --runs $(for r in $RUNS; do echo "$OUT/$r"; done) --out "$OUT/final" ;;
  *) echo "unknown stage $stage"; exit 1 ;;
esac
