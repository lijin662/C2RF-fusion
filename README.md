# RASC-Fuse

One fusion network for aligned visible–infrared and optical–SAR pairs. The selected checkpoint uses **EDR → CIG → DSR** with RFL supervision and CCR disabled. Based on [C2RF](https://github.com/QinglongYan-hub/C2RF).

| Held-out set | Pairs | Metrics improved vs. retrained C2RF |
| --- | ---: | ---: |
| RoadScene | 23 | 12/12 |
| OSDataset | 1,696 | 12/12 |

## Code and results

- [Model implementation](joint_release/model/) · [Modules](joint_release/model/modules/) · [Configurations](joint_release/configs/)
- [Joint training, inference and evaluation](run.py)
- [Five-model comparison](joint_release/benchmarks/comparison12.csv) · [Complexity and latency](joint_release/benchmarks/complexity.csv) · [Benchmark scripts](joint_release/benchmarks/)
- [Test metrics](joint_release/results/test_comparison.csv) · [Validation ablations](joint_release/results/ablation_val.csv)
- [Methods and results (Chinese PDF)](docs/RASC-Fuse.pdf) · [XeLaTeX source](docs/RASC-Fuse.tex) · [Editable architecture diagrams](docs/RASC-Fuse_Architecture_and_Modules.pptx)

## Portable execution

```bash
conda activate useful
pip install -r requirements.txt
python run.py train --data-root /path/to/dataset --output outputs/train
python run.py train --data-root /path/to/dataset --checkpoint /path/to/initial.pt --output outputs/continue
python run.py evaluate --data-root /path/to/dataset --checkpoint /path/to/joint.pt --output outputs/test --gpu 0
```

Expected layout is `dataset/{train,test}/{RoadScene,OSDataset}/{ir,vi}`. Optical/visible images use vi, SAR/infrared images use ir. Inputs must be aligned. Training mixes both domains in one network and writes a checkpoint under `outputs/train/OSDataset/shared/latest.pt`. Inference and evaluation load that exact checkpoint for both datasets and record SHA-256 in shared_checkpoint.json. Both use EDR, CIG and DSR, with CCR disabled. Pass native training options after the launcher options, for example `--batch_size 16 --precision bf16 --n_ep_Fu 20`. Run `python run.py --help` or add `--dry-run` to inspect commands.

A supplied initialization checkpoint must use the compatible C2RF fusion state format. Starting from scratch runs reconstruction then joint fusion training. It does not reproduce the historical selected checkpoint without the original initialization weights and schedule. External benchmark adapters retain external model dependencies and are separate from this portable main-model workflow.

Historical validation ablations include CCR. Original experiment drivers remain available in Git history. Data, trained weights and logs are not distributed here.
