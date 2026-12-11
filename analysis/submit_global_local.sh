#!/bin/bash
# submit_global_local.sh -- the global/local fits on the cluster as NJOBS separate 1-core jobs
# (like the HSC batch), instead of one MPI job: no mpirun, no NP, no network between nodes.
# Each job fits every NJOBS-th candidate (fit_mixed_params_clash.py --job J --njobs NJOBS) and
# writes <outdir>/intermediate_results/results_rank_J.txt. A candidate already in any results
# file is skipped, so submitting the same stage again only redoes what is missing.
#
#   bash submit_global_local.sh screen 300      # 300 jobs; then wait for them to finish
#   bash submit_global_local.sh progress        # how many candidates are done
#   bash submit_global_local.sh select          # light stages run here directly, no queue
#   bash submit_global_local.sh full 100
#   bash submit_global_local.sh certify
#   bash submit_global_local.sh rerun 100       # only if certify listed candidates to rerun
#   SEED=3 bash submit_global_local.sh rerun 20 # another rerun (new seed -> new outdir rerun_s3)
#   bash submit_global_local.sh table
#
# Settings (environment variables, defaults below): PY, QUEUE, MEM, CANDS, OUT, DATA, COV, WARM, MARGIN.
set -euo pipefail
cd "$(dirname "$0")"
HERE=$PWD

stage=${1:?stage: screen|progress|select|full|certify|rerun|table}
njobs=${2:-300}
PY=${PY:-$(command -v python3)}
QUEUE=${QUEUE:-redwood}
MEM=${MEM:-4}
CANDS=${CANDS:-$HERE/results_sqrt_grid/reoptimised/final_combined_dedup/gl_ref0/global_local_funcs_duplicate.txt}
OUT=${OUT:-$HERE/results_sqrt_grid/reoptimised/global_local_fits}
DATA=${DATA:-$HERE/../data/CLASH_fixed_cosmo/all_clash_esd.txt}
COV=${COV:-$HERE/../data/CLASH_fixed_cosmo/all_clash_cov_matrix.npy}
WARM=${WARM:-$HERE/results_sqrt_grid/reoptimised/final_combined}   # re-optimised per-cluster ESR fits (warm starts, aifeyn)
export PY CANDS OUT DATA COV MARGIN=${MARGIN:-10}

check_inputs() {
    [ -x "$PY" ] || { echo "no python at PY=$PY"; exit 1; }
    [ -f "$1" ] || { echo "candidate file not found: $1 (set CANDS=...)"; exit 1; }
    [ -f "$WARM/final_9.dat" ] || { echo "no final_9.dat in WARM=$WARM (set WARM=...)"; exit 1; }
    "$PY" make_combined_clash_data.py --check "$DATA" "$COV" --data-dir ../data/CLASH_fixed_cosmo | tail -1 \
        | grep -q " 0 wrong" || { echo "data/cov pair is mispaired: $DATA $COV"; exit 1; }
    echo "candidates: $(wc -l < "$1") in $1; data/cov pair OK"
}

submit() {   # submit <cands> <outdir> <extra fit args...>
    local cands=$1 outdir=$2; shift 2
    check_inputs "$cands"
    mkdir -p "$outdir/intermediate_results"
    for ((j = 0; j < njobs; j++)); do
        addqueue -q "$QUEUE" -n 1 -m "$MEM" /usr/bin/env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
            OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 XLA_FLAGS=--xla_cpu_multi_thread_eigen=false \
            "$PY" "$HERE/fit_mixed_params_clash.py" --optimiser joint --num-points 5000 \
            --data "$DATA" --cov "$COV" --warm "$WARM" --cands "$cands" --outdir "$outdir" \
            --job "$j" --njobs "$njobs" "$@"
    done
    echo "submitted $njobs jobs -> $outdir"
}

progress() {   # progress <cands> <outdir>
    local done=0
    if ls "$2"/intermediate_results/results_rank_*.txt >/dev/null 2>&1; then
        done=$(cat "$2"/intermediate_results/results_rank_*.txt | grep -c .)
    fi
    echo "$2: $done of $(wc -l < "$1") candidates done"
}

case $stage in
  screen)   submit "$CANDS" "$OUT/screen" --mode screen --seed 0 ;;
  progress)
    progress "$CANDS" "$OUT/screen"
    for r in full_s0 full_s1; do [ -d "$OUT/$r" ] && progress "$OUT/cands_full.txt" "$OUT/$r"; done
    for r in "$OUT"/rerun_s*; do [ -d "$r" ] && progress "$OUT/cands_rerun.txt" "$r"; done
    true ;;
  full)
    submit "$OUT/cands_full.txt" "$OUT/full_s0" --mode full --seed 0
    submit "$OUT/cands_full.txt" "$OUT/full_s1" --mode full --seed 1 ;;
  rerun)    SEED=${SEED:-2}; submit "$OUT/cands_rerun.txt" "$OUT/rerun_s$SEED" --seed "$SEED" --n-random 60 --n-inner 60 ;;
  select|certify|table) bash glamdring_global_local.sh "$stage" ;;
  *) echo "unknown stage $stage"; exit 1 ;;
esac
