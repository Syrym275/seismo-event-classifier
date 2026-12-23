#!/bin/bash
# run_batch3.sh - third batch of GPU work. Needs results/pre_C, pre_C_s1 and pre_C_s2 from the earlier batches.
#   0. short GPU test of the new code (stops here if broken)
#   1. unseen regions: train without one region, test on it; plus a same-size control that includes the region
#   2. other ways to fine-tune the PNW set C model, with 100 / 10 / 5 % of the Asia train events
#   3. spectrogram CNN: scratch, and pretrained on PNW set C
# Safe to re-run: finished runs are skipped. Log: results/run_batch3_log.txt, tables: results/analysis/7*, 8*, 9*
set -o pipefail
cd "$(dirname "$0")"
source ~/venv/bin/activate
mkdir -p results
LOG=results/run_batch3_log.txt
FAILED=0
step() { echo "===== $1 $(date)" | tee -a $LOG; shift; "$@" 2>&1 | tee -a $LOG || { echo "STEP FAILED: $*" | tee -a $LOG; FAILED=1; }; }

for s in "" _s1 _s2; do
    [ -f results/pre_C$s/model_best.pt ] || { echo "results/pre_C$s/model_best.pt is missing" | tee -a $LOG; exit 1; }
done

step "0. GPU test" python -u train_cnn.py pre_C ft_C_freeze ft_C_layerwise spec_scratch spec_pre_C spec_ft_C --quick --force
step "0. GPU test, regions" python -u train_cnn.py scratch --holdout kz --quick --force
step "0. GPU test, control" python -u train_cnn.py scratch --holdout kz --control --quick --force
[ $FAILED = 0 ] || { echo "GPU TEST FAILED - see $LOG" | tee -a $LOG; exit 1; }
echo "===== GPU TEST PASSED" | tee -a $LOG

R=kz,kg,xj,tj
step "1a. unseen regions" python -u train_cnn.py scratch ft_C --holdout $R --seeds 0,1,2
step "1b. same-size controls" python -u train_cnn.py scratch ft_C --holdout $R --control --seeds 0,1,2
step "2. fine-tuning modes" python -u train_cnn.py scratch_lowlr ft_C_lowlr ft_C_freeze ft_C_head ft_C_layerwise --fracs 1,0.1,0.05 --seeds 0,1,2
step "3. spectrogram CNN" python -u train_cnn.py spec_scratch spec_pre_C spec_ft_C --seeds 0,1,2
step "4. tables" python -u analyze_batch3.py results
[ $FAILED = 0 ] && echo "===== ALL DONE $(date)" | tee -a $LOG || echo "===== FINISHED WITH ERRORS $(date)" | tee -a $LOG
