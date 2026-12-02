"""Generate auditable qualitative candidates with identical red ROIs."""
from pathlib import Path
import json, random
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'C2RF-fusion'
PROFILES={
 'roadscene':('RoadScene','result/road-flooding/val/RoadScene/root-baseline/metrics12.json','result/road-v66-val/RoadScene/road-v66-source02/metrics12.json'),
 'osdataset':('OSDataset','result/round-20261121-baseline-recheck/OSDataset/os-original-baseline-recheck/metrics12.json','result/round-20261125-v65-val/OSDataset/os-v65-adaptive/metrics12.json')}
OUT=ROOT/'figures'/'candidates';OUT.mkdir(parents=True,exist_ok=True)
FONT=ImageFont.load_default()
def load(path):
 with Image.open(path) as im:return im.convert('RGB')
def edge(im):return np.asarray(im.convert('L').filter(ImageFilter.FIND_EDGES),dtype=np.float32)
def roi(base,improved):
 b=edge(base);p=edge(improved);h,w=b.shape;side=max(48,min(h,w)//4);step=max(16,side//2)
 candidates=[]
 for y in range(0,h-side+1,step):
  for x in range(0,w-side+1,step):
   diff=p[y:y+side,x:x+side].mean()-b[y:y+side,x:x+side].mean()
   candidates.append((diff,x,y,side))
 return max(candidates) if candidates else (0,0,0,min(h,w))
def panel(name,imgs,rect,score,target):
 tile=256;head=26;gap=8;canvas=Image.new('RGB',(3*(tile+gap)+gap,2*(tile+gap+head)+gap),(255,255,255));d=ImageDraw.Draw(canvas)
 labels=['Source A','Source B','C2RF baseline','RASC-Fuse','Baseline ROI','RASC-Fuse ROI']
 x,y,side=rect
 views=imgs+[imgs[2].crop((x,y,x+side,y+side)),imgs[3].crop((x,y,x+side,y+side))]
 for i,(label,im) in enumerate(zip(labels,views)):
  col=i%3;row=i//3;px=gap+col*(tile+gap);py=gap+row*(tile+gap+head)
  d.text((px,py),label,fill=(0,0,0),font=FONT)
  show=im.resize((tile,tile));canvas.paste(show,(px,py+head))
  if i in (2,3):
   sx=tile/im.width;sy=tile/im.height
   d.rectangle((px+round(x*sx),py+head+round(y*sy),px+round((x+side)*sx),py+head+round((y+side)*sy)),outline=(255,0,0),width=3)
 d.text((gap,2*(tile+gap+head)-4),name+' | local edge gain '+format(score,'.2f'),fill=(0,0,0),font=FONT)
 canvas.save(target)
for profile,(dataset,bmetric,pmetric) in PROFILES.items():
 b=json.loads((SOURCE/bmetric).read_text());p=json.loads((SOURCE/pmetric).read_text());assert b['source_fingerprint']==p['source_fingerprint']
 src=SOURCE/'dataset'/'val'/dataset;bd=Path(b['fused_dir']);pd=Path(p['fused_dir'])
 names=sorted({q.name for q in (src/'vi').glob('*.png')} & {q.name for q in (src/'ir').glob('*.png')} & {q.name for q in bd.glob('*.png')} & {q.name for q in pd.glob('*.png')})
 chosen=random.Random(2026).sample(names,min(12,len(names)));records=[]
 folder=OUT/profile;folder.mkdir(parents=True,exist_ok=True)
 for name in chosen:
  imgs=[load(src/'vi'/name),load(src/'ir'/name),load(bd/name),load(pd/name)]
  score,x,y,side=roi(imgs[2],imgs[3]);target=folder/name
  panel(name,imgs,(x,y,side),score,target)
  records.append({'file':name,'roi':[x,y,side,side],'local_edge_gain':round(float(score),3),'panel':str(target.relative_to(ROOT))})
 (folder/'index.json').write_text(json.dumps(records,indent=2)+chr(10))
 print(profile,len(records))
