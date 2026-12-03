# Reliability-guided fusion loss (RFL)

This note describes the implemented loss in model/modules/improvements/reliability_loss.py, used by the model/train_Fu.py runner when loss_type is reliability. It is a method description for the paper, not a claim of mathematical novelty.

Let V denote the luminance of the visible/optical input, I the infrared/SAR input, and F the fused output. The reliability map is computed from the infrared/SAR source without learned labels. A 5x5 Gaussian blur (sigma 1.2) forms a coherent gradient. A 5x5 local average of Sobel magnitude produces coherent energy E_c and raw energy E_r. The confidence is c = clip(E_c/(E_r+1e-6),0,1), and the reliability map is r = floor + (1-floor)c. The floor is configured per dataset (RoadScene 0.85; OSDataset 1.0 in the ablation profiles).

The base terms in the code are:

- Intensity: L_int = 0.2 L1(I,F) + L1(V,F).
- Gradient: L_grad = L1(max(Sobel(V), r Sobel(I)), Sobel(F)).
- Structure: L_ssim = SSIM_loss(V,F) + SSIM_loss(I,F), passed through the configured structure_term function.
- Contrast: a differentiable contrast/statistics term implemented in the same loss class.
- Detail: an L1 loss on spatial gradients. At each location, the target selects the source gradient with larger reliability-weighted squared magnitude.

The code combines these as L = 5 L_int + w_g L_grad + w_s structure_term(L_ssim) + w_c L_contrast + w_d L_detail. RoadScene uses (w_s,w_g,w_c,w_d)=(15,26,6,8); OSDataset uses (22,24,13,13). These values are taken from configs/roadscene.json and configs/osdataset.json. The no_RFL variants use the baseline loss and are trained separately with the same 20-epoch budget.

The gradient confidence is heuristic. It does not establish that a source gradient is physically correct. Training curves across baseline and RFL use different loss definitions, so their absolute scales cannot be interpreted as direct quality scores. Use the held-out fusion metrics and visual examples for that comparison.
