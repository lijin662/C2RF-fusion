# Ablation experiment process

## Purpose

This experiment tests which parts of RASC-Fuse contribute to fusion quality under a fixed training budget. It is separate from the selected final-checkpoint comparison against the historical C2RF baseline. Keep those tables separate in the paper.

## Execution flow

~~~mermaid
flowchart LR
 A[Paired train/val data] --> B[Freeze split and seed]
 B --> C[Choose module mask]
 C --> D[Train 20 epochs]
 D --> E[Save checkpoint and loss log]
 E --> F[Fuse the same validation pairs]
 F --> G[Compute 12 metrics]
 G --> H[Compare with same-budget baseline]
 H --> I[Plot curves and ablation heatmap]
~~~

## What is fixed

The experiments use conda environment useful, seed 42, batch size 16, crop 256, AdamW, learning rate 1e-4, weight decay 1e-4, bf16, 8 workers, 20 epochs with 3 reconstruction warmup epochs. The dataset-specific loss weights and preprocessing are in configs/roadscene.json and configs/osdataset.json. RoadScene uses 22 validation pairs; OSDataset uses 952. Each dataset has a source fingerprint in the CSV to verify that all variants were evaluated on identical pairs.

## Train and evaluate

RoadScene: python scripts/run_ablation.py --profile roadscene --gpus 0,1 --epochs 20 --split val

OSDataset: python scripts/run_ablation.py --profile osdataset --gpus 0,1 --epochs 20 --split val

The runner defines a module mask for every variant. The train variants use independent random initialization. An output-only ablation may reuse a trained checkpoint: RoadScene no_DDC shares the RDFE+CIG+RFL checkpoint with full; OSDataset no_DLC shares the full checkpoint. The checkpoint source is explicitly recorded in figures/ablation_process.csv. Never call an inference-only switch a retrained ablation.

## Evidence files

- figures/ablation_process.csv: dataset, variant, enabled modules, trained checkpoint, epoch count, log, and validation fingerprint.
- figures/ablation_loss_trace.csv: observed batch losses from the original logs.
- figures/ablation_validation.csv: per-variant mean of all 12 metrics.
- figures/*_ablation_training.png/pdf: per-variant training traces.
- figures/*_ablation_heatmap.png/pdf: relative validation changes from the new same-budget baseline.
- figures/ablation_execution_logs.tar.gz: source training and evaluation logs, after both datasets are complete.

Loss curves with different loss definitions have different scales; compare their within-run convergence and use the common 12-metric protocol for between-variant quality. The primary final-checkpoint result is in figures/validation_baseline_vs_rasc.csv. The test split participated in earlier model selection, so independent holdout evaluation is still needed for a formal paper claim.
