#!/bin/bash
# run_overnight.sh - everything for tonight, in order:
#   1. 1-minute GPU test (tiny run; stops here if something is broken)
#   2. classic baseline (no neural networks)
#   3. CNN: scratch, then pretrain + fine-tune for PNW sets C, A, B, D, E
# Safe to re-run: finished experiments are skipped. Log: results/run_log.txt, table: results/summary.csv
set -o pipefail
cd "$(dirname "$0")"
source ~/venv/bin/activate
mkdir -p results
LOG=results/run_log.txt
echo "===== start $(date)" | tee -a $LOG

python -u train_cnn.py scratch --quick --force 2>&1 | tee -a $LOG || { echo "GPU TEST FAILED - see $LOG" | tee -a $LOG; exit 1; }

if [ ! -f results/classic/metrics.csv ]; then
    python -u baseline_classic.py 2>&1 | tee -a $LOG || echo "classic baseline FAILED, continuing with CNN" | tee -a $LOG
fi

python -u train_cnn.py all 2>&1 | tee -a $LOG
echo "===== end $(date)" | tee -a $LOG
