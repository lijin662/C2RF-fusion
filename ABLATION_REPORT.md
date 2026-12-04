# Ablation validation report

All values below are from executed validation metrics. A missing variant remains missing, and no result is estimated.

## RoadScene

Variants: baseline, full, no_cig, no_ddc, no_rdfe, no_rfl, rdfe_cig_rfl, rdfe_rfl, rfl

Full model beats baseline on 12/12 metrics: EN, SD, SF, MI, AG, CC, SCD, SSIM, VIF, Qabf, MSE, PSNR.

## OSDataset

Variants: baseline, full, no_dlc, no_rfl, no_rmsc, rfl

Full model beats baseline on 10/12 metrics: SD, SF, MI, AG, SCD, SSIM, VIF, Qabf, MSE, PSNR.

Detailed values: figures/ablation_validation.csv. Training logs and checkpoints remain under ignored results/ablation/.
