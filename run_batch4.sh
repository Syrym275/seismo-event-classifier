#!/bin/bash
# run_batch4.sh - last batch before the defense, most important first. Safe to re-run: finished runs are skipped.
#   0. GPU test of the new code
#   1. hybrid (CNN + 36 physics features), CNN + RNN, CNN + transformer: first run of each
#   2. unseen regions: hybrid, spectrogram CNN from scratch, spectrogram CNN with US pretraining, first run of each
#   3. ablation: first run of each
#   4. runs 2 and 3 of everything, in the same order
# Log: results/run_batch4_log.txt
set -o pipefail
cd "$(dirname "$0")"
source ~/venv/bin/activate
mkdir -p results
LOG=results/run_batch4_log.txt
FAILED=0
step() { echo "===== $1 $(date)" | tee -a $LOG; shift; "$@" 2>&1 | tee -a $LOG || { echo "STEP FAILED: $*" | tee -a $LOG; FAILED=1; }; }

step "0. GPU test" python -u train_cnn.py gru_scratch trf_scratch hyb_scratch spec_pre_C --quick --force
step "0. GPU test, regions" python -u train_cnn.py hyb_scratch spec_scratch spec_ft_C --holdout kz --quick --force
step "0. GPU test, ablation" python -u train_cnn.py scratch --ablate nofilter --quick --force
[ $FAILED = 0 ] || { echo "GPU TEST FAILED - see $LOG" | tee -a $LOG; exit 1; }
echo "===== GPU TEST PASSED" | tee -a $LOG

for s in 0 1,2; do
    step "models, seeds $s" python -u train_cnn.py hyb_scratch gru_scratch trf_scratch --seeds $s
    step "unseen regions, seeds $s" python -u train_cnn.py hyb_scratch spec_ft_C spec_scratch --holdout kz,kg,xj,tj --seeds $s
    for x in zonly nofilter noaug noweight; do
        step "ablation $x, seeds $s" python -u train_cnn.py scratch --ablate $x --seeds $s
    done
    echo "===== SEEDS $s DONE $(date)" | tee -a $LOG
done
[ $FAILED = 0 ] && echo "===== ALL DONE $(date)" | tee -a $LOG || echo "===== FINISHED WITH ERRORS $(date)" | tee -a $LOG
