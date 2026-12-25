# RASC-Fuse

One fusion network for aligned visible–infrared and optical–SAR pairs. The selected checkpoint uses **EDR → CIG → DSR** with RFL supervision and CCR disabled. Based on [C2RF](https://github.com/QinglongYan-hub/C2RF).

| Held-out set | Pairs | Metrics improved vs. retrained C2RF |
| --- | ---: | ---: |
| RoadScene | 23 | 12/12 |
| OSDataset | 1,696 | 12/12 |

## Code and results

- [Model implementation](joint_release/model/) · [Modules](joint_release/model/modules/) · [Configurations](joint_release/configs/)
- [Joint training](joint_release/joint_same_checkpoint.py) · [Held-out evaluation](joint_release/joint_heldout.py) · [Ablation reporting](joint_release/ablation_report.py)
- [Five-model comparison](joint_release/benchmarks/comparison12.csv) · [Complexity and latency](joint_release/benchmarks/complexity.csv) · [Benchmark scripts](joint_release/benchmarks/)
- [Test metrics](joint_release/results/test_comparison.csv) · [Validation ablations](joint_release/results/ablation_val.csv)
- [Methods and results (Chinese PDF)](docs/RASC-Fuse.pdf) · [XeLaTeX source](docs/RASC-Fuse.tex) · [Editable architecture diagrams](docs/RASC-Fuse_Architecture_and_Modules.pptx)

## Reproduction scope

Read the [experiment notes](joint_release/README.md) first. The drivers depend on the original experiment checkout, prepared data and external weights. Set RASC_ORIGINAL to that checkout. Joint continuation expects seed43/train/OSDataset/os_cig/latest.pt under the parent of the experiment root. The requirements file covers the base environment. External adapters assume the server directory layout and separate [CDDFuse](https://github.com/Zhaozixiang1228/MMIF-CDDFuse), [IFCNN](https://github.com/uzeful/IFCNN) and [SeAFusion](https://github.com/Linfeng-Tang/SeAFusion) repositories and pretrained weights. No datasets, logs or checkpoints are included.

The validation ablations use 22 and 952 pairs. Full includes CCR. The selected model is w/o CCR. EDR and DSR removals were measured with CCR active. CIG and RFL were held fixed. Latency was measured on a shared RTX 5090.

[Original experiment checkout](https://github.com/lijin662/C2RF-fusion/tree/4601260) · [C2RF baseline](https://github.com/lijin662/C2RF-fusion/tree/60b0fd7)
