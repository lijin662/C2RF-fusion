from pathlib import Path
import os,sys,json,subprocess,concurrent.futures,time,hashlib
root=Path(__file__).resolve().parents[2];code=Path(__file__).resolve().parent;os.chdir(root)
out=root/'result/road-flooding';out.mkdir(exist_ok=True)
print('RUNNING RoadScene balanced structure refinement on GPU0',flush=True)

for _ in range(180):
 if (root/'result/os-v9-throughput/COMPLETE').exists():break
 time.sleep(10)
else:raise RuntimeError('Throughput test incomplete')
bench=json.loads((root/'result/os-v9-throughput/results.json').read_text())
valid=[d for d in bench if 'images_per_second' in d and d['peak_gib']<28]
assert valid,'No stable benchmark configuration'
chosen=max(valid,key=lambda d:d['images_per_second'])
runs=[dict(name='road-flood-'+mode+'-s42',gpu=0,mi=1.0,structure=8.5,mode=mode) for mode in ['none','fixed','adaptive']]
plan=dict(runs=runs,throughput=chosen,seed=42,warmup=0,maximum_epochs=50,validation_epochs=[10],stop='stop at all12 validation improvements or two checks without rank improvement',selection='fewest regressions, then best worst relative margin, then most improvements',baseline='result/RoadScene/road-baseline/latest.pt',floor=.85,gradient=18,contrast=6,detail=4,structure=5)
(out/'plan.json').write_text(json.dumps(plan,indent=2))
(out/'code_hashes.json').write_text(json.dumps({str(p.relative_to(code)):hashlib.sha256(p.read_bytes()).hexdigest() for p in code.rglob('*.py')},indent=2))
def call(script,args,log):
 cmd=[sys.executable,'-u',str(code/script),*map(str,args)];log.write('RUN '+repr(cmd)+chr(10));log.flush();subprocess.run(cmd,cwd=root,stdout=log,stderr=subprocess.STDOUT,check=True)
def evaluate(name,checkpoint,gpu,split,log,baseline=False):
 gpu=1  # Evaluation GPU; training remains GPU0
 args=['--dataset','RoadScene','--device','cuda','--gpu',gpu,'--experiment',name,'--output_dir',out/split,'--test_dataroot',root/'dataset'/split,'--fusion_type','baseline' if baseline else 'moe_freq','--interaction_type','baseline' if baseline else 'complementary']
 call('fuse.py',args+['--fusion_checkpoint',checkpoint],log)
 call('evaluate_fusion.py',['--dataset','RoadScene','--experiment',name,'--output_dir',out/split,'--test_dataroot',root/'dataset'/split],log)
 return json.loads((out/split/'RoadScene'/name/'metrics12.json').read_text())
def compare(b,c):
 for k in ['dataset','protocol','pairs','source_fingerprint']:assert b[k]==c[k],k
 return {k:(c['mean'][k]-v)*(1 if b['directions'][k]=='higher' else -1)/max(abs(v),1e-12) for k,v in b['mean'].items()}
def rank(m):
 v=list(m.values());return (sum(x<-1e-10 for x in v),-min(v),-sum(x>1e-10 for x in v))
with (out/'baseline-val.log').open('w') as log:baseline=evaluate('root-baseline',root/plan['baseline'],0,'val',log,True)
def train(r):
 name=r['name'];dest=root/'result/RoadScene'/name
 best=None;stale=0;history=[]
 with (out/(name+'.log')).open('w') as log:
  for epoch in plan['validation_epochs']:
   args=['--dataset','RoadScene','--device','cuda','--gpu',r['gpu'],'--experiment',name,'--fusion_type','moe_freq','--interaction_type','complementary','--loss_type','reliability','--reliability_floor',.85,'--gradient_weight',22,'--contrast_weight',6,'--detail_weight',8,'--flood_mode',r['mode'],'--structure_weight',r['structure'],'--mi_weight',r['mi'],'--batch_size',16,'--nThreads',8,'--crop_size',256,'--n_ep_Fu',50,'--warmup_epochs',0,'--lr',2e-6,'--optimizer','adam','--precision','fp32','--seed',42,'--ema_decay',0,'--model_save_freq',10,'--stop_after_epoch',epoch]
   if epoch!=10:args+=['--resume',dest/'latest.pt']
   if not (dest/('epoch_%04d.pt'%epoch)).exists():call('train_Fu.py',args,log)
   checkpoint=dest/('epoch_%04d.pt'%epoch);assert checkpoint.exists()
   metrics=evaluate(name+'-ep'+str(epoch),checkpoint,r['gpu'],'val',log);m=compare(baseline,metrics)
   row=dict(name=name,epoch=epoch,checkpoint=str(checkpoint),margins=m,rank=rank(m));history.append(row)
   if best is None or rank(m)<tuple(best['rank']):best=row;stale=0
   else:stale+=1
   (out/(name+'-history.json')).write_text(json.dumps(history,indent=2));print('VALIDATED',name,epoch,rank(m),flush=True)
   if all(v>1e-10 for v in m.values()) or stale>=2:break
 return best
with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:best=list(pool.map(train,runs))
selected=min(best,key=lambda d:(tuple(d['rank']),d['name']));(out/'selection.json').write_text(json.dumps(dict(selected=selected,candidates=best,rule=plan['selection']),indent=2))
with (out/'selected-test.log').open('w') as log:test=evaluate(selected['name']+'-ep'+str(selected['epoch']),Path(selected['checkpoint']),0,'test',log)
b=json.loads((root/'result/RoadScene/road-baseline-metrics12/metrics12.json').read_text());m=compare(b,test)
d=dict(selected=selected,baseline=b['mean'],candidate=test['mean'],relative_improvements=m,improved_count=sum(v>1e-10 for v in m.values()),all_12_improved=all(v>1e-10 for v in m.values()),plan=plan,limitation='fixed seed42, batch/precision and training schedule may differ from original baseline; validation selected model; no SOTA claim')
(out/'FINAL.json').write_text(json.dumps(d,indent=2));(out/'COMPLETE').write_text('complete');print('FINAL',json.dumps(d),flush=True)
