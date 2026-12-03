"""Write an evidence-backed OSDataset ablation methods section."""
import csv,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
fig=ROOT/'figures'
rows=[r for r in csv.DictReader((fig/'ablation_process.csv').open()) if r['dataset']=='OSDataset']
metrics={r['variant']:r for r in csv.DictReader((fig/'ablation_validation.csv').open()) if r['dataset']=='OSDataset'}
assert len(rows)==len(metrics)==6
assert len({r['source_fingerprint'] for r in rows})==1
cfg=json.loads((ROOT/'configs/osdataset.json').read_text())
keys=['EN','SD','SF','MI','AG','CC','SCD','SSIM','VIF','Qabf','MSE','PSNR']
def wins(a,b):
 return [k for k in keys if (float(a[k])<float(b[k]) if k=='MSE' else float(a[k])>float(b[k]))]
text=['# OSDataset ablation procedure','','All 6 variants use the same 952-pair validation set and source fingerprint. The 20-epoch same-budget baseline is distinct from the historical C2RF checkpoint used in the main result.','','## Fixed training setup','','| Setting | Value |','|---|---|']
text += [f'| {k} | {v} |' for k,v in cfg['train'].items()]
text += ['','## Module and checkpoint matrix','','| Variant | Training checkpoint | RMSC | RFL | DLC | Procedure |','|---|---|---:|---:|---:|---|']
for r in rows:
 text.append('| '+ ' | '.join([r['variant'],r['trained_variant'],r['RMSC'],r['RFL'],r['DLC'],r['experiment_type']])+' |')
text += ['','## Experimental sequence','','1. Train baseline, RFL-only, no_RFL, no_RMSC, and full separately from random initialization for 20 epochs.','2. For no_DLC, reuse the full checkpoint and disable only the output calibration.','3. Evaluate each variant on the same 952 paired validation images using the same 12-metric protocol.','4. Retain exact checkpoint paths, batch loss traces, and source fingerprint in figures/ablation_process.csv and figures/ablation_loss_trace.csv.','5. Plot training curves by variant and metric changes relative to the retrained baseline. Different loss definitions cannot be compared by raw loss magnitude.','','## Observed comparison','','Full improves '+str(len(wins(metrics['full'],metrics['baseline'])))+'/12 metrics over the retrained baseline.']
for v in ('no_rfl','no_rmsc','no_dlc'):
 text.append('Full improves '+str(len(wins(metrics['full'],metrics[v])))+'/12 metrics over '+v+'.')
text += ['','The detailed values, including regressions, are in figures/ablation_validation.csv. This is a module-effect experiment; the separate final selected checkpoint is assessed in figures/validation_baseline_vs_rasc.csv. All comparisons here use one seed, so repeated seeds would strengthen inference.','','## Reproduce','','Activate conda environment useful. Then run python scripts/run_ablation.py --profile osdataset --gpus 0,1 --epochs 20 --split val after checking the data and checkpoint paths.']
(ROOT/'OSDATASET_ABLATION_METHOD.md').write_text(chr(10).join(text)+chr(10))
print('OS_METHOD_READY',len(rows))
