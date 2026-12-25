import argparse, hashlib, json, sys
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn
ROOT=Path.home()/'myjob'
def build(name):
    if name=='IFCNN':
        from types import SimpleNamespace
        sys.path.insert(0,str(ROOT/'benchmarks/IFCNN/Code'))
        from model import IFCNN
        model=IFCNN(nn.ModuleDict({"conv1":nn.Conv2d(3,64,7,stride=2,padding=3,bias=False)}),fuse_scheme=0)
        weight=ROOT/'benchmarks/IFCNN/Code/snapshots/IFCNN-MAX.pth'
    else:
        sys.path.insert(0,str(ROOT/'benchmarks/SeAFusion'))
        from FusionNet import FusionNet
        model=FusionNet(output=1)
        weight=ROOT/'benchmarks/SeAFusion/model/Fusion/fusionmodel_final.pth'
    model.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True),strict=True)
    return model
@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(); p.add_argument('model',choices=['IFCNN','SeAFusion']); p.add_argument('dataset'); p.add_argument('gpu',type=int); a=p.parse_args()
    device=torch.device(f'cuda:{a.gpu}'); torch.cuda.set_device(device)
    model=build(a.model).to(device).eval()
    source=ROOT/'C2RF-fusion/dataset/test'/a.dataset
    out=Path(__file__).parent/'results'/a.dataset/a.model; out.mkdir(parents=True,exist_ok=True)
    names=sorted(x.name for x in (source/'ir').glob('*.png'))
    assert set(names)=={x.name for x in (source/'vi').glob('*.png')}
    for i,name in enumerate(names):
        inputs=[]
        for modality in ['ir','vi']:
            image=cv2.imread(str(source/modality/name),cv2.IMREAD_GRAYSCALE)
            inputs.append(torch.from_numpy(image.astype(np.float32)/255)[None,None].to(device))
        if a.model=='IFCNN':
            f=model(*(x.repeat(1,3,1,1) for x in inputs)).clamp(0,1)
            f=(f[:,0:1]*0.299+f[:,1:2]*0.587+f[:,2:3]*0.114)
        else:
            f=model(inputs[1],inputs[0]).clamp(0,1)
        assert torch.isfinite(f).all()
        assert cv2.imwrite(str(out/name),np.rint(f.squeeze().cpu().numpy()*255).astype(np.uint8))
        if i%50==0: print('PROGRESS',i+1,len(names),flush=True)
    print('COMPLETE',len(names),flush=True)
if __name__=='__main__': main()
