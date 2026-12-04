# OSDataset ablation procedure

All 6 variants use the same 952-pair validation set and source fingerprint. The 20-epoch same-budget baseline is distinct from the historical C2RF checkpoint used in the main result.

## Fixed training setup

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
| structure_weight | 22 |
| gradient_weight | 24 |
| contrast_weight | 13 |
| detail_weight | 13 |
| reliability_floor | 1.0 |

## Module and checkpoint matrix

| Variant | Training checkpoint | RMSC | RFL | DLC | Procedure |
|---|---|---:|---:|---:|---|
| baseline | baseline | 0 | 0 | 0 | trained |
| rfl | rfl | 0 | 1 | 0 | trained |
| no_rfl | no_rfl | 1 | 0 | 1 | trained |
| no_dlc | full | 1 | 1 | 0 | shared checkpoint / output ablation |
| no_rmsc | no_rmsc | 0 | 1 | 1 | trained |
| full | full | 1 | 1 | 1 | trained |

## Experimental sequence

1. Train baseline, RFL-only, no_RFL, no_RMSC, and full separately from random initialization for 20 epochs.
2. For no_DLC, reuse the full checkpoint and disable only the output calibration.
3. Evaluate each variant on the same 952 paired validation images using the same 12-metric protocol.
4. Retain exact checkpoint paths, batch loss traces, and source fingerprint in figures/ablation_process.csv and figures/ablation_loss_trace.csv.
5. Plot training curves by variant and metric changes relative to the retrained baseline. Different loss definitions cannot be compared by raw loss magnitude.

## Observed comparison

Full improves 10/12 metrics over the retrained baseline.
Full improves 8/12 metrics over no_rfl.
Full improves 8/12 metrics over no_rmsc.
Full improves 8/12 metrics over no_dlc.

The detailed values, including regressions, are in figures/ablation_validation.csv. This is a module-effect experiment; the separate final selected checkpoint is assessed in figures/validation_baseline_vs_rasc.csv. All comparisons here use one seed, so repeated seeds would strengthen inference.

## Reproduce

Activate conda environment useful. Then run python scripts/run_ablation.py --profile osdataset --gpus 0,1 --epochs 20 --split val after checking the data and checkpoint paths.
