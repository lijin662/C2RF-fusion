import argparse
from pathlib import Path
import cv2
import numpy as np
p=argparse.ArgumentParser()
p.add_argument('--source',type=Path,required=True)
p.add_argument('--destination',type=Path,required=True)
p.add_argument('--amount',type=float,default=0.08)
a=p.parse_args()
if not 0<=a.amount<=0.3: p.error('amount must be in [0, 0.3]')
files=sorted(a.source.glob('*.png'))
if not files: raise ValueError('No PNG files found')
a.destination.mkdir(parents=True,exist_ok=True)
for f in files:
 image=cv2.imread(str(f),cv2.IMREAD_COLOR)
 if image is None: raise ValueError(str(f))
 ycc=cv2.cvtColor(image,cv2.COLOR_BGR2YCrCb)
 y=ycc[:,:,0].astype(np.float32)
 detail=y-cv2.GaussianBlur(y,(0,0),1.0)
 ycc[:,:,0]=np.clip(np.rint(y+a.amount*detail),0,255).astype(np.uint8)
 if not cv2.imwrite(str(a.destination/f.name),cv2.cvtColor(ycc,cv2.COLOR_YCrCb2BGR)): raise OSError(f.name)
print('processed',len(files))
