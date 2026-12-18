#!/bin/bash
# run_heavy.sh - second batch of GPU work (about 7-9 hours), in order of importance:
#   0. 2-minute GPU test of the new code (stops here if broken)
#   1. repeat scratch + pretrain/fine-tune A-E with seeds 1 and 2   (seed 0 = yesterday's run)
#   2. self-supervised pretraining (SimCLR) on Asia 2019-2021, then fine-tune it (ft_SSL), seeds 0,1,2
#   3. learning curves: scratch vs ft_C vs ft_SSL with 5/10/25/50% of Asia train events, seeds 0,1,2
#   4. earthquake undersampling (keep 60% of train earthquake events): scratch and ft_C, seeds 0,1,2
# Safe to re-run: finished runs are skipped. Log: results/run_heavy_log.txt
# Tables: results/summary.csv (every run), results/summary_mean.csv (averaged over seeds)
set -o pipefail
cd "$(dirname "$0")"
source ~/venv/bin/activate
mkdir -p results
LOG=results/run_heavy_log.txt
echo "===== start $(date)" | tee -a $LOG

{ python -u ssl_pretrain.py --quick --force && python -u train_cnn.py scratch ft_SSL --quick --force --fracs 0.5; } 2>&1 \
    | tee -a $LOG || { echo "GPU TEST FAILED - see $LOG" | tee -a $LOG; exit 1; }

echo "===== 1. seeds 1,2 $(date)" | tee -a $LOG
python -u train_cnn.py all --seeds 1,2 2>&1 | tee -a $LOG

echo "===== 2. self-supervised $(date)" | tee -a $LOG
python -u ssl_pretrain.py 2>&1 | tee -a $LOG
python -u train_cnn.py ft_SSL --seeds 0,1,2 2>&1 | tee -a $LOG

echo "===== 3. learning curves $(date)" | tee -a $LOG
python -u train_cnn.py scratch ft_C ft_SSL --fracs 0.05,0.1,0.25,0.5 --seeds 0,1,2 2>&1 | tee -a $LOG

echo "===== 4. undersampling $(date)" | tee -a $LOG
python -u train_cnn.py scratch ft_C --eq-keep 0.6 --seeds 0,1,2 2>&1 | tee -a $LOG

echo "===== end $(date)" | tee -a $LOG
