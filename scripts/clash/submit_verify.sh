#!/bin/bash
# One job per (CLASH cluster, complexity). Cores per comp are chosen so that no rank gets 0
# functions (get_functions gives everything to the last rank when there are fewer functions
# than cores) and the big comps are split evenly.
# Usage, from the ESR root on the cluster:
#   bash submit_verify.sh clash_top300 verify_top300
#   bash submit_verify.sh clash_screen_200_1000 verify_screen
#   NCORE_9=28 NCORE_10=52 bash submit_verify.sh clash_top300 verify_top300   # more cores
#   NCONV_MAX=30 NITER_MAX=400 NCORE_9=42 NCORE_10=103 COMPS="9 10" \
#       bash submit_verify.sh clash_top300 verify_top300   # faster: <= 2 functions per core and
#                                                          # capped convergence counts
FN_SET=$1
RUN=$2
PY=${PY:-python3}
CLUSTERS=${CLUSTERS:-"rxj2248 a611 macsj0717 rxj2129 rxj1347 macsj0329 macsj1720 macsj0416 ms2137 macsj0429
rxj1532 macsj1931 macsj1115 a2261 macsj0744 a383 a209 macsj1206 macsj1149 macsj0647"}
COMPS=${COMPS:-"5 7 8 9 10"}
# clash_top300 has 2 / 6 / 3 / 84 / 206 functions in comps 5 / 7 / 8 / 9 / 10
declare -A NC=([5]=${NCORE_5:-2} [7]=${NCORE_7:-6} [8]=${NCORE_8:-3} [9]=${NCORE_9:-14} [10]=${NCORE_10:-26})

for c in $CLUSTERS; do
  for k in $COMPS; do
    # addqueue -n starts the MPI processes itself: no mpirun here
    addqueue -q redwood -n ${NC[$k]} -m 4 $PY run_verify_clash.py $c --comps $k \
      --fn-set $FN_SET --run-name $RUN --resume \
      ${NCONV_MAX:+--nconv-max $NCONV_MAX} ${NITER_MAX:+--niter-max $NITER_MAX}
  done
done
