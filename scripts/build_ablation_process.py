"""Build paper process artifacts from completed logs and metrics only."""
import csv, json, re, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import run
from scripts import run_ablation as ab
DATA=ROOT/'results/ablation';OUT=ROOT/'figures';OUT.mkdir(exist_ok=True)
MODS=list(run.MODULES)
REGEX=re.compile(r'Epoch ([0-9]+)/([0-9]+) [|] (reconstruction|fusion) [|] batch ([0-9]+)/([0-9]+) [|] loss ([0-9.]+)')
loss_rows=[];process=[];metric_rows=list(csv.DictReader((OUT/'ablation_validation.csv').open()))
for profile,dataset in [('roadscene','RoadScene'),('osdataset','OSDataset')]:
 cfg=run.config(profile)
 for variant in ab.EVAL[profile]:
  flags=run.variant_modules(cfg,variant)
  source=ab.REUSE[profile].get(variant,variant)
  trained=source in ab.TRAIN[profile]
  log=DATA/profile/'logs'/('train-'+source+'.log')
  if profile=='osdataset' and source=='no_rmsc':log=DATA/'logs/os-no-rmsc.log'
  if profile=='osdataset' and source in ('full','no_rfl'):log=DATA/'logs'/('os-retrain-'+source.replace('_','-')+'.log')
  ckpt=DATA/profile/'train'/dataset/source/'latest.pt'
  metric=next((r for r in metric_rows if r['dataset']==dataset and r['variant']==variant),None)
  if metric is None:raise RuntimeError('missing metrics: '+profile+'/'+variant)
  if not log.exists() or not ckpt.exists():raise RuntimeError('missing training provenance: '+str(log)+' '+str(ckpt))
  observations=[]
  for line in log.read_text().splitlines():
   match=REGEX.search(line)
   if match:
    epoch,total,stage,batch,batches,loss=match.groups()
    observations.append(dict(dataset=dataset,trained_variant=source,epoch=int(epoch),total_epochs=int(total),stage=stage,batch=int(batch),batches=int(batches),loss=float(loss)))
  if not observations:raise RuntimeError('missing loss trace: '+str(log))
  for item in observations:
   if item not in loss_rows:loss_rows.append(item)
  process.append(dict(dataset=dataset,variant=variant,trained_variant=source,experiment_type='trained' if variant==source else 'shared checkpoint / output ablation',checkpoint=str(ckpt.relative_to(ROOT)),log=str(log.relative_to(ROOT)),epochs=max(x['epoch'] for x in observations),train_batches_per_epoch=max(x['batches'] for x in observations),val_pairs=metric['pairs'],source_fingerprint=metric['fingerprint'],**{m:int(bool(flags.get(m))) for m in MODS}))
fields=['dataset','variant','trained_variant','experiment_type','checkpoint','log','epochs','train_batches_per_epoch','val_pairs','source_fingerprint']+MODS
with (OUT/'ablation_process.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(process)
with (OUT/'ablation_loss_trace.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=['dataset','trained_variant','epoch','total_epochs','stage','batch','batches','loss']);w.writeheader();w.writerows(loss_rows)
for dataset,profile in [('RoadScene','roadscene'),('OSDataset','osdataset')]:
 fig,ax=plt.subplots(figsize=(9,4.5))
 variants=sorted({r['trained_variant'] for r in loss_rows if r['dataset']==dataset})
 for variant in variants:
  points=[r for r in loss_rows if r['dataset']==dataset and r['trained_variant']==variant and r['stage']=='fusion']
  by_epoch={}
  for p in points:by_epoch.setdefault(p['epoch'],[]).append(p['loss'])
  ax.plot(sorted(by_epoch),[sum(by_epoch[e])/len(by_epoch[e]) for e in sorted(by_epoch)],marker='o',markersize=2,label=variant)
 ax.set(xlabel='Epoch',ylabel='Logged fusion loss (epoch mean)',title=dataset+' training traces')
 ax.legend(fontsize=7,ncol=2);ax.grid(alpha=.25);fig.tight_layout()
 for ext in ('png','pdf'):fig.savefig(OUT/(profile+'_ablation_training.'+ext),dpi=220)
 plt.close(fig)
metrics=['EN','SD','SF','MI','AG','CC','SCD','SSIM','VIF','Qabf','MSE','PSNR']
for dataset,profile in [('RoadScene','roadscene'),('OSDataset','osdataset')]:
 rows=[r for r in metric_rows if r['dataset']==dataset];base=next(r for r in rows if r['variant']=='baseline')
 fig,ax=plt.subplots(figsize=(12,max(3.5,len(rows)*.48)))
 matrix=[]
 for r in rows:
  matrix.append([(float(r[k])-float(base[k]))/abs(float(base[k]))*100*(-1 if k=='MSE' else 1) for k in metrics])
 lim=max(1,max(abs(v) for row in matrix for v in row));im=ax.imshow(matrix,cmap='RdBu',vmin=-lim,vmax=lim,aspect='auto')
 ax.set_xticks(range(len(metrics)),metrics);ax.set_yticks(range(len(rows)),[r['variant'] for r in rows]);ax.set_title(dataset+' validation change vs retrained baseline (%)')
 fig.colorbar(im,ax=ax,label='Improvement (%)');fig.tight_layout()
 for ext in ('png','pdf'):fig.savefig(OUT/(profile+'_ablation_heatmap.'+ext),dpi=220)
 plt.close(fig)
assert len(process)==len(metric_rows)==15
print('PROCESS_READY',len(process),len(loss_rows))
