#!/bin/zsh
# =============================================================================
# Local re-optimisation and verification of the CLASH ESR results (see the README,
# "CLASH pipeline"). Every step is resumable: rerunning skips finished work. Needs zsh.
#
#   ./reproduce_all.sh                 # everything, into a FRESH working dir
#   ./reproduce_all.sh <step>          # one step: reopt|overnight|profiles|deep|certify|
#                                      #   gridart|likfront|likcert|tables|universal|globallocal
#
# Runtime on an 8-core laptop: ~2 nights for everything (overnight ~12 h, deep ~4 h,
# certify ~2 h, likfront ~5 h, likcert ~2 h, globallocal ~night); the rest minutes.
# Seeds are per function (reopt_top.fn_seed), so results do not depend on job order or
# on resuming. JAX on CPU is deterministic for a given seed.
# =============================================================================
set -e
C=${0:A:h}                                         # this directory (analysis/)
cd $C

# --- environments (both needed) ---
PY=${PY:-python3}                              # jax + numpy 2 (reads the pkls)
PQ=${PQ:-python3}         # has quadax (adaptive quadrature)

# --- where results go: a fresh dir per reproduction, outside synced folders.
#     Tables are copied to $OVERNIGHT_MIRROR. ---
export OVERNIGHT_OUT=${OVERNIGHT_OUT:-$HOME/clash_reproduce}
export OVERNIGHT_MIRROR=${OVERNIGHT_MIRROR:-$C/results_sqrt_grid/reproduce}   # paper outputs (originals: results_sqrt_grid/reoptimised)
export OVERNIGHT_B1_PASS1=$OVERNIGHT_OUT/B1_pass1.jsonl
export OVERNIGHT_MAX_BATCHES=3          # global batches B1-B3 (top 300 by reported DL)
export RESCORE_OUT=$OVERNIGHT_OUT
CERT_ENV=(REOPT_STAGEA_MAXITER=150 REOPT_STAGEA_GTOL=1e-4)   # cheap stage-A for 1000-restart passes
mkdir -p $OVERNIGHT_OUT $OVERNIGHT_MIRROR
ONLY=$1
log() { echo "$(date '+%m-%d %H:%M:%S')  REPRODUCE: $1" | tee -a $OVERNIGHT_OUT/progress.log }


if [ -z "$ONLY" ] || [ "$ONLY" = reopt ]; then
  log "1. B1 pass 1: top 100 by reported DL, stored fit + 10 jitter + 30 random starts/cluster"
  $PY -u reopt_top.py --top 100 --workers 7 --random 30 --out $OVERNIGHT_OUT/b1pass1
  cp $OVERNIGHT_OUT/b1pass1/reopt.jsonl $OVERNIGHT_B1_PASS1
fi
if [ -z "$ONLY" ] || [ "$ONLY" = overnight ]; then
  log "2. converge B1, standard profiles, top-10 per complexity (+extensions), B2, B3"
  $PY -u overnight.py
fi
if [ -z "$ONLY" ] || [ "$ONLY" = profiles ]; then
  log "3. continue unconverged profiles (300-1000 random starts/pass, tol 0.01, <=8 passes)"
  $PY -u continue_profiles.py
fi
if [ -z "$ONLY" ] || [ "$ONLY" = deep ]; then
  log "4. deep screen: calibrate on B2/B3, screen reported ranks 300-1000, promote DL_screen < 168.6"
  $PY -u deep_screen.py calibrate --workers 7
  $PY -u deep_screen.py screen --from 300 --to 1000 --workers 7
  $PY -u deep_screen.py promote --threshold 168.6 --workers 7
fi
if [ -z "$ONLY" ] || [ "$ONLY" = percomp ]; then
  log "4b. per-complexity top-30 for comps 5-8 (Pareto: best NEW function per complexity)"
  $PY -u percomp_extend.py --comps 5,6,7,8 --top 30 --workers 7
fi
if [ -z "$ONLY" ] || [ "$ONLY" = certify ]; then
  log "5. certify top-15 distinct fits + Pareto bests + profiles (1000 restarts/cluster)"
  env $CERT_ENV $PY -u certify.py
fi
if [ -z "$ONLY" ] || [ "$ONLY" = gridart ]; then
  log "6. re-score GRID-ART functions by adaptive quadrature over their pinned sub-models"
  $PQ -u rescore_gridart.py 7
fi
if [ -z "$ONLY" ] || [ "$ONLY" = likfront ]; then
  log "7. best-likelihood front: 30 lowest stored -logL per comp 5-10, re-scored + quadrature-checked"
  $PY -u likelihood_front.py screen --n 30 --workers 7
  $PQ -u likelihood_front.py quad --top 5
fi
if [ -z "$ONLY" ] || [ "$ONLY" = likcert ]; then
  log "8. certify the best-likelihood function(s) per complexity (1000 restarts/cluster)"
  env $CERT_ENV $PY -u certify_likelihood.py
fi
if [ -z "$ONLY" ] || [ "$ONLY" = tables ]; then
  log "9. tables, best50.txt, paper-style Pareto plot"
  $PY -c "import overnight; overnight.build_tables()"
  $PY write_best50_txt.py
  $PY pareto_plot_clash.py          # adapted from MIGHTEE_ESR/pareto_plot_mightee.py
fi
if [ -z "$ONLY" ] || [ "$ONLY" = universal ]; then
  log "10. universal vs mixture profiles (mixture_global.py solvers)"
  $PY mixture_global.py --self-test
  $PY mixture_global_reopt.py --export-inputs        # inputs json from this run's working files
  $PY mixture_global_reopt.py --restarts 20 --out $OVERNIGHT_MIRROR/universal
fi
if [ -z "$ONLY" ] || [ "$ONLY" = globallocal ]; then
  log "11. global/local: shortlist, then joint fits of the candidates"
  $PY global_local_shortlist.py --top 60 --workers 7
  $PY global_local_candidates_full.py --ref-rank 5 --workers 7   # get_global_local.py criterion
  $PY global_local_fit.py run --cands global_local_candidates.csv --random 10 --workers 6
fi
log "done"
