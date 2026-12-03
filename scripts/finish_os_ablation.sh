#!/usr/bin/env bash
set -euo pipefail
cd /home/usr1/myjob/RASC-Fuse
source /home/usr1/miniconda3/etc/profile.d/conda.sh
conda activate useful
mkdir -p results/ablation/logs
python run.py train --profile osdataset --variant no_rfl --gpu 0 --epochs 20 --output-root results/ablation/osdataset/train > results/ablation/logs/os-retrain-no-rfl.log 2>&1 &
pid0=$!
python run.py train --profile osdataset --variant full --gpu 1 --epochs 20 --output-root results/ablation/osdataset/train > results/ablation/logs/os-retrain-full.log 2>&1 &
pid1=$!
wait "$pid0"
wait "$pid1"
python scripts/run_ablation.py --profile osdataset --gpus 0,1 --split val --eval-only --force > results/ablation/logs/os-reevaluate.log 2>&1
python summarize_ablation.py
python scripts/build_ablation_process.py
cp results/ablation/osdataset/val_summary.csv figures/osdataset_ablation_validation.csv
printf '%s
' 'CORRECTED_OS_ABLATION_READY'
