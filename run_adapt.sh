#!/bin/bash
# run_adapt.sh - adaptation to unseen regions, next to run_batch4.sh. Waveform CNN first; the spectrogram CNN follows as soon as
# run_batch4.sh has trained its networks. Safe to re-run. Log: results/run_adapt_log.txt
cd "$(dirname "$0")"
source ~/venv/bin/activate
LOG=results/run_adapt_log.txt
python -u adapt_region.py 2>&1 | tee -a $LOG
echo "===== WAVEFORM DONE $(date)" | tee -a $LOG
for s in "" _s1 _s2; do
    until [ -f results/spec_scratch_no-tj$s/DONE ]; do sleep 60; done
    python -u adapt_region.py --arch spec 2>&1 | tee -a $LOG
    echo "===== SPECTROGRAM$s DONE $(date)" | tee -a $LOG
done
echo "===== ADAPT ALL DONE $(date)" | tee -a $LOG
