#!/usr/bin/env bash
set -euo pipefail
cd /home/usr1/myjob/RASC-Fuse
while kill -0 3119873 2>/dev/null; do sleep 30; done
grep -q CORRECTED_OS_ABLATION_READY results/ablation/logs/os-corrected-pipeline.log
source /home/usr1/miniconda3/etc/profile.d/conda.sh
conda activate useful
python scripts/build_os_method.py
tar -czf figures/ablation_execution_logs.tar.gz results/ablation/roadscene/logs results/ablation/osdataset/logs results/ablation/logs/os-no-rmsc.log results/ablation/logs/os-retrain-full.log results/ablation/logs/os-retrain-no-rfl.log results/ablation/logs/os-corrected-pipeline.log
python - <<'PY'
import csv
from pathlib import Path
r=list(csv.DictReader(Path('figures/ablation_validation.csv').open()))
assert len(r)==15 and len([x for x in r if x['dataset']=='OSDataset'])==6
print('VERIFIED_ABLATION_ROWS',len(r))
PY
git add ABLATION_REPORT.md OSDATASET_ABLATION_METHOD.md scripts/build_ablation_process.py scripts/build_os_method.py scripts/publish_corrected_os.sh figures/ablation_validation.csv figures/ablation_process.csv figures/ablation_loss_trace.csv figures/ablation_execution_logs.tar.gz figures/osdataset_ablation_validation.csv figures/*_ablation_training.png figures/*_ablation_training.pdf figures/*_ablation_heatmap.png figures/*_ablation_heatmap.pdf
git commit -m 'Publish corrected OSDataset ablation process and evidence'
for attempt in 1 2 3; do GIT_TERMINAL_PROMPT=0 git push origin rasc-fuse && exit 0; sleep 20; done
exit 1
