# RoadScene ablation procedure

All 9 variants use the same 22-pair validation set and source fingerprint. Training variants are random-initialized for 20 epochs with the useful environment. Frozen original C2RF is documented separately as the historical baseline; this table uses a newly trained same-budget baseline.

## Fixed setup

| Setting | Value |
|---|---|
| batch_size | 16 |
| workers | 8 |
| crop_size | 256 |
| epochs | 20 |
| warmup_epochs | 3 |
| lr | 0.0001 |
| optimizer | adamw |
| weight_decay | 0.0001 |
| seed | 42 |
| precision | bf16 |
| structure_weight | 15 |
| gradient_weight | 26 |
| contrast_weight | 6 |
| detail_weight | 8 |
| reliability_floor | 0.85 |

## Experimental sequence

1. Train baseline, RFL, RDFE+RFL, RDFE+CIG+RFL, no_RFL, no_RDFE, and no_CIG separately.
2. For no_DDC and full, reuse the RDFE+CIG+RFL checkpoint and change only the output calibration.
3. Fuse all 22 validation pairs and compute the same 12 grayscale metrics with identical source fingerprints.
4. Save checkpoint and log provenance in figures/roadscene_ablation_process.csv; batch-level loss observations in figures/roadscene_ablation_loss_trace.csv.
5. Plot the loss history and metric changes from the corresponding CSV files. Different loss definitions are not directly comparable by magnitude.

## Observed result

The complete variant improves 12/12 metrics over the retrained same-budget baseline. Removing RFL reduces all 12 relative metrics. Removing RDFE, CIG, or DDC changes metrics in both directions, so these modules have metric-specific contributions rather than universal gains. The validation set has only 22 pairs; repeat seeds and an independent holdout would strengthen the paper.

## Reproduce

Activate conda environment useful, then run python scripts/run_ablation.py --profile roadscene --gpus 0,1 --epochs 20 --split val.
