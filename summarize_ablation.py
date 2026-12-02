"""Summarize completed validation ablations without fabricating missing runs."""
import csv
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
BASE=ROOT/'results'/'ablation'
METRICS=('EN','SD','SF','MI','AG','CC','SCD','SSIM','VIF','Qabf','MSE','PSNR')
rows=[]
for profile,dataset in [('roadscene','RoadScene'),('osdataset','OSDataset')]:
 for path in sorted((BASE/profile/'val').glob('*/final/*/selected/metrics12.json')):
  variant=path.relative_to(BASE/profile/'val').parts[0]
  data=json.loads(path.read_text())
  assert data['dataset']==dataset
  rows.append(dict(dataset=dataset,split='val',variant=variant,pairs=data['pairs'],fingerprint=data['source_fingerprint'],**{k:data['mean'][k] for k in METRICS}))
out=ROOT/'figures'/'ablation_validation.csv'
with out.open('w',newline='') as file:
 writer=csv.DictWriter(file,fieldnames=['dataset','split','variant','pairs','fingerprint']+list(METRICS));writer.writeheader();writer.writerows(rows)
report=['# Ablation validation report','','All values below are from executed validation metrics. A missing variant remains missing, and no result is estimated.','']
for dataset in ('RoadScene','OSDataset'):
 subset=[row for row in rows if row['dataset']==dataset]
 report += ['## '+dataset,'','Variants: '+', '.join(x['variant'] for x in subset),'']
 names={r['variant']:r for r in subset}
 if 'baseline' in names and 'full' in names:
  b,f=names['baseline'],names['full']
  assert b['pairs']==f['pairs'] and b['fingerprint']==f['fingerprint']
  winners=[k for k in METRICS if (f[k]<b[k] if k=='MSE' else f[k]>b[k])]
  report+=['Full model beats baseline on '+str(len(winners))+'/12 metrics: '+', '.join(winners)+'.','']
report+=['Detailed values: figures/ablation_validation.csv. Training logs and checkpoints remain under ignored results/ablation/.']
(ROOT/'ABLATION_REPORT.md').write_text(chr(10).join(report)+chr(10))
print('SUMMARY',len(rows),out)
