#!/bin/bash
set -eu
cd ~/myjob/benchmarks/rasc_comparison
py=~/miniconda3/envs/useful/bin/python
for ds in RoadScene OSDataset; do
 (
 while ! grep -q '^COMPLETE' "cdd-$ds.log"; do
  if grep -q 'Traceback' "cdd-$ds.log"; then exit 1; fi
  sleep 5
 done
 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$py" ~/myjob/rasc_os_shared/shared_edge/model/evaluate_fusion.py --dataset "$ds" --test_dataroot ~/myjob/C2RF-fusion/dataset/test --fused_dir "$PWD/results/$ds/CDDFuse" --output_dir "$PWD/metrics" --experiment CDDFuse --device cpu > "eval-$ds.log" 2>&1
 ) &
done
wait
