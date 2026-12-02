# RASC-Fuse

**Reliability-Adaptive Structure and Contrast Fusion** for RoadScene visible/infrared and OSDataset optical/SAR pairs. This directory is the paper experiment package. It has a frozen original C2RF baseline and a separate configurable proposed model. Datasets and checkpoints remain outside this directory and are not intended for GitHub.

## Layout

- baseline/: original project code frozen at commit 64ce45e. SOURCE_COMMIT identifies the exact revision.
- model/: one configurable encoder, fusion layer, decoder, loss, and data pipeline for both datasets. The dataset loader applies optical/SAR calibration only to OSDataset.
- model/modules/improvements/: implementation of frequency experts, complementary gating, and reliability loss.
- model/modules/rasc/: named paper-module registry and domain-specific image calibration scripts.
- configs/: RoadScene and OSDataset module switches, selected checkpoints, and equal-budget ablation training settings.
- run.py: common training, inference, evaluation, and ablation-plan entry point.
- scripts/run_ablation.py: trains each structural/loss ablation from random initialization, evaluates on identical paired images, and exports a CSV.
- figures.py: deterministic qualitative grids, validation-metric plot, and architecture diagram (PNG and PDF).

## Paper module names

| Name | Meaning | RoadScene | OSDataset | Implementation |
|---|---|---:|---:|---|
| RMSC | Radiometric and modality-specific speckle calibration | off | on | model/modules/rasc/modality_calibration.py |
| RDFE | Reliability-aware detail and frequency experts | on | off | model/modules/improvements/frequency_detail.py |
| CIG | Complementary interaction gate | on | off | model/modules/improvements/complementary_gate.py |
| RFL | Reliability-guided fusion loss | on | on | model/modules/improvements/reliability_loss.py |
| DLC | Domain-aware luminance calibration | off | on | model/modules/rasc/domain_calibration.py |
| DDC | Detail and source calibration | on | off | model/modules/rasc/detail_calibration.py and source_consistency.py |

The model is configured per dataset; these rows do not imply one identical parameter set for both modalities. RMSC and DLC are deterministic input/output processing; RDFE and CIG change the network, and RFL changes training. The selected OSDataset checkpoint uses the baseline fusion block with RMSC, RFL and DLC. The selected RoadScene checkpoint uses RDFE, CIG, RFL and DDC.

## Run selected models

From the repository root on the server:

    conda activate useful
    python paper/RASC-Fuse/run.py infer --profile roadscene --split val --gpu 0
    python paper/RASC-Fuse/run.py infer --profile osdataset --split val --gpu 1

For the original C2RF checkpoints, add --variant baseline. Replace val with test when reporting the held-out split. Output contains fused images, metrics12.json, and run_config.json under paper/RASC-Fuse/results/. The metric protocol is c2rf-gray12-v1; lower MSE is better and all other reported metrics are higher-is-better.

## Ablations

    python paper/RASC-Fuse/run.py ablate-plan --profile roadscene
    python paper/RASC-Fuse/run.py ablate-plan --profile osdataset
    python paper/RASC-Fuse/scripts/run_ablation.py --profile roadscene --gpus 0,1 --epochs 20 --split val
    python paper/RASC-Fuse/scripts/run_ablation.py --profile osdataset --gpus 0,1 --epochs 20 --split val

Use --dry-run to inspect commands. Use --max-steps 1 with --epochs 1 for a pipeline smoke test only. Each trainable variant starts with --random_init and uses the same profile seed, optimizer, epoch budget, data split, and 12-metric evaluator. Postprocessing ablations reuse the corresponding trained checkpoint. The summary is results/ablation/<profile>/val_summary.csv, with per-run logs and exact source fingerprints.

A single variant can be run with run.py train --profile roadscene --variant no_cig --gpu 0, followed by run.py infer --profile roadscene --variant no_cig --checkpoint <trained-latest.pt> --split val --gpu 0. Architecture and loss ablations require their own checkpoint; swapping modules on a trained checkpoint is not a valid ablation.

## Figures

    python paper/RASC-Fuse/figures.py

This writes PNG and PDF versions of RoadScene/OSDataset qualitative grids, validation metric changes, and a model diagram to figures/. The qualitative grids use seed 42 and save selected_examples.json. They use previously evaluated images and assert the source fingerprint matches within each comparison.

## Evidence and limits

The selected OS v65 and Road v66 outputs have 12/12 mean metric improvements over the original C2RF baseline on the inspected validation and test splits. These splits were inspected during development, so the current comparisons are exploratory rather than independent paper evidence. OS v76 data augmentation/low-frequency loss and v77 learned residual refinement were tested separately; neither improved all metrics over v65 and neither is enabled in RASC-Fuse. A paper claim about novelty or SOTA requires independent comparisons under a matched protocol and full ablation training.

## Figures

Run python figures.py from this directory to regenerate paired qualitative panels, the 12-metric validation chart, and the architecture overview in figures/. Panels use fixed validation examples and include optical/visible, SAR/infrared, original C2RF baseline, RASC-Fuse output, and absolute difference. The plotted validation metrics use inspected validation splits; a fresh held-out evaluation is required for final paper claims.
