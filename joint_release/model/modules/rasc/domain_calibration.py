import argparse
import json
from pathlib import Path
import cv2
import numpy as np
p=argparse.ArgumentParser()
p.add_argument('--fused',type=Path,required=True)
p.add_argument('--source_root',type=Path,required=True)
p.add_argument('--destination',type=Path,required=True)
p.add_argument('--threshold',type=float,default=100.0)
p.add_argument('--dark_clahe',type=float,default=0.015)
p.add_argument('--bright_clahe',type=float,default=0.03)
p.add_argument('--dark_source',type=float,default=0.02)
p.add_argument('--bright_source',type=float,default=0.012)
a=p.parse_args()
files=sorted(a.fused.glob('*.png'))
if not files: raise ValueError('No PNG inputs')
a.destination.mkdir(parents=True,exist_ok=True)
clahe=cv2.createCLAHE(clipLimit=1.5,tileGridSize=(8,8))
counts={'dark':0,'bright':0}
for f in files:
 fused=cv2.imread(str(f),cv2.IMREAD_COLOR)
 vi=cv2.imread(str(a.source_root/'vi'/f.name),cv2.IMREAD_GRAYSCALE)
 ir=cv2.imread(str(a.source_root/'ir'/f.name),cv2.IMREAD_GRAYSCALE)
 if fused is None or vi is None or ir is None or fused.shape[:2]!=vi.shape or vi.shape!=ir.shape: raise ValueError(f.name)
 dark=float(vi.mean())<a.threshold
 counts['dark' if dark else 'bright']+=1
 amount=a.dark_clahe if dark else a.bright_clahe
 alpha=a.dark_source if dark else a.bright_source
 ycc=cv2.cvtColor(fused,cv2.COLOR_BGR2YCrCb)
 y=ycc[:,:,0]
 y=np.rint((1-amount)*y.astype(np.float32)+amount*clahe.apply(y).astype(np.float32)).clip(0,255).astype(np.uint8)
 ycc[:,:,0]=y
 enhanced=cv2.cvtColor(ycc,cv2.COLOR_YCrCb2BGR)
 ycc=cv2.cvtColor(enhanced,cv2.COLOR_BGR2YCrCb)
 midpoint=(vi.astype(np.float32)+ir.astype(np.float32))*0.5
 ycc[:,:,0]=np.rint((1-alpha)*ycc[:,:,0].astype(np.float32)+alpha*midpoint).clip(0,255).astype(np.uint8)
 out=cv2.cvtColor(ycc,cv2.COLOR_YCrCb2BGR)
 if not cv2.imwrite(str(a.destination/f.name),out): raise OSError(f.name)
(a.destination.parent/'adaptive_config.json').write_text(json.dumps({'threshold':a.threshold,'dark_clahe':a.dark_clahe,'bright_clahe':a.bright_clahe,'dark_source':a.dark_source,'bright_source':a.bright_source,'counts':counts},indent=2)+chr(10))
print('processed',len(files),counts)
