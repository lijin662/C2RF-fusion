import csv,json
from pathlib import Path
base=Path.home()/'myjob/rasc_os_shared/shared_edge/joint_same_checkpoint/heldout_test'
rows=[]
for ds in ['RoadScene','OSDataset']:
    for model,variant in [('C2RF','baseline'),('RASC-Fuse','joint_encoder_decoder'),('CDDFuse',None),('IFCNN',None),('SeAFusion',None)]:
        path=base/ds.lower()/variant/'final'/ds/'selected/metrics12.json' if variant else Path('metrics')/ds/model/'metrics12.json'
        r=json.loads(path.read_text())
        signature=(r['protocol'],r['source_fingerprint'],r['pairs'])
        if model=='C2RF': ref=signature
        assert signature==ref,(ds,model)
        rows.append(dict(dataset=ds,model=model,pairs=r['pairs'],**r['mean']))
with open('comparison12.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
rows=[json.loads(p.read_text()) for p in sorted(Path('.').glob('complexity-*.json'))]
assert len(rows)==5
with open('complexity.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('REPORT_READY',flush=True)
