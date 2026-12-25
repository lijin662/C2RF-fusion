import argparse, hashlib, json, sys
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn
ROOT=Path.home()/'myjob'
REPO=ROOT/'benchmarks/MMIF-CDDFuse'
sys.path.insert(0,str(REPO))
from net import Restormer_Encoder, Restormer_Decoder, BaseFeatureExtraction, DetailFeatureExtraction
class CDDFuse(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=Restormer_Encoder()
        self.decoder=Restormer_Decoder()
        self.base=BaseFeatureExtraction(dim=64,num_heads=8)
        self.detail=DetailFeatureExtraction(num_layers=1)
        weight=REPO/'models/CDDFuse_IVF.pth'
        state=torch.load(weight,map_location='cpu',weights_only=True)
        for module,key in [(self.encoder,'DIDF_Encoder'),(self.decoder,'DIDF_Decoder'),(self.base,'BaseFuseLayer'),(self.detail,'DetailFuseLayer')]:
            module.load_state_dict({k.removeprefix('module.'):v for k,v in state[key].items()})
    def forward(self,ir,vi):
        vb,vd,_=self.encoder(vi)
        ib,id,_=self.encoder(ir)
        f,_=self.decoder(vi,self.base(vb+ib),self.detail(vd+id))
        return f
@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(); p.add_argument('dataset'); p.add_argument('gpu',type=int); a=p.parse_args()
    device=torch.device(f'cuda:{a.gpu}'); torch.cuda.set_device(device)
    model=CDDFuse().to(device).eval()
    source=ROOT/'C2RF-fusion/dataset/test'/a.dataset
    out=Path(__file__).parent/'results'/a.dataset/'CDDFuse'; out.mkdir(parents=True,exist_ok=True)
    names=sorted(x.name for x in (source/'ir').glob('*.png'))
    assert set(names)=={x.name for x in (source/'vi').glob('*.png')}
    for i,name in enumerate(names):
        inputs=[]
        for modality in ['ir','vi']:
            image=cv2.imread(str(source/modality/name),cv2.IMREAD_GRAYSCALE)
            inputs.append(torch.from_numpy(image.astype(np.float32)/255)[None,None].to(device))
        f=model(*inputs); f=(f-f.min())/(f.max()-f.min()).clamp_min(1e-8)
        assert torch.isfinite(f).all()
        assert cv2.imwrite(str(out/name),np.rint(f.squeeze().cpu().numpy()*255).astype(np.uint8))
        if i%50==0: print('PROGRESS',i+1,len(names),flush=True)
    print('COMPLETE',len(names),flush=True)
if __name__=='__main__': main()
