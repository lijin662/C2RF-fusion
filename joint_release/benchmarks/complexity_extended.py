import argparse, json, os, sys, statistics
from pathlib import Path
import torch
from torch.profiler import profile, ProfilerActivity
p=argparse.ArgumentParser(); p.add_argument('model',choices=['CDDFuse','C2RF','RASC-Fuse','IFCNN','SeAFusion']); p.add_argument('gpu',type=int); args=p.parse_args()
root=Path.home()/'myjob'; shared=root/'rasc_os_shared/shared_edge'; device=torch.device(f'cuda:{args.gpu}')
torch.cuda.set_device(device)
if args.model in ('IFCNN','SeAFusion'):
    from external import build
    model=build(args.model)
elif args.model=='CDDFuse':
    from cdd import CDDFuse
    model=CDDFuse()
else:
    os.environ['RASC_STAGE_REFINEMENT']='both' if args.model=='RASC-Fuse' else ''
    os.environ['RASC_CCR']='0'
    sys.path.insert(0,str(shared/'model' if args.model=='RASC-Fuse' else root/'RASC-Fuse/baseline'))
    from utils.fusion import FusionModel,load_checkpoint
    if args.model=='RASC-Fuse':
        model=FusionModel(fusion_type='baseline',interaction_type='complementary')
        ckpt=shared/'joint_same_checkpoint/train/OSDataset/joint_encoder_decoder/joint.pt'
    else:
        model=FusionModel()
        ckpt=root/'RASC-Fuse/results/ablation/roadscene/train/RoadScene/baseline/latest.pt'
    model.load_state_dict(load_checkpoint(ckpt,'cpu')['model'])
model=model.to(device).eval()
inputs=[torch.rand(1,1,256,256,device=device) for _ in range(2)]
if args.model=='IFCNN':
    inputs=[x.repeat(1,3,1,1) for x in inputs]
with torch.inference_mode():
    for _ in range(20): model(*inputs)
    torch.cuda.synchronize(device)
    ms=[]
    for _ in range(100):
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record(); model(*inputs); b.record(); b.synchronize(); ms.append(a.elapsed_time(b))
    with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],with_flops=True) as prof:
        model(*inputs); torch.cuda.synchronize(device)
    flops=sum(e.flops or 0 for e in prof.key_averages())
report=dict(model=args.model,gpu=torch.cuda.get_device_name(device),gpu_index=args.gpu,parameters=sum(p.numel() for p in model.parameters()),flops_conv_matmul=flops,latency_median_ms=statistics.median(ms),latency_mean_ms=statistics.mean(ms),input='two 1x1x256x256 FP32 tensors',warmup=20,iterations=100,concurrent_gpu_usage='possible, repeat on idle GPU for paper')
print(json.dumps(report),flush=True)
Path(f'complexity-{args.model}.json').write_text(json.dumps(report,indent=2)+'\n')
