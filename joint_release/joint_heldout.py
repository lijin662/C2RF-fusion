import csv, hashlib, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from paired import ROOT, ORIGINAL, PROFILES, run
from joint_same_checkpoint import config
from continue_optimization import metrics, same_input
from encoder_decoder_experiment import wait_gpu

SOURCE = ROOT/'joint_same_checkpoint/train/OSDataset/joint_encoder_decoder/joint.pt'
OUT = ROOT/'joint_same_checkpoint/heldout_test'

def lane(profile, gpu):
    wait_gpu(gpu)
    with (OUT/f'{profile}.log').open('w') as out:
        subprocess.run([sys.executable, '-u', __file__, profile, str(gpu)], stdout=out, stderr=subprocess.STDOUT, check=True)

def evaluate(profile,gpu):
    dataset=run.NAMES[profile]
    original = ORIGINAL/'results/ablation'/profile/'train'/dataset/'baseline/latest.pt'
    native=run.invoke
    def invoke(parts,dry_run=False,env=None):
        env=dict(os.environ if env is None else env)
        env.update(RASC_STAGE_REFINEMENT=('both' if variant=='joint_encoder_decoder' else ''),RASC_SHARED_RESIDUAL='0',RASC_JOINT_TRAIN='0')
        native(parts,dry_run,env)
    run.invoke=invoke
    for variant,checkpoint in [('joint_encoder_decoder',SOURCE),('baseline',original)]:
        cfg=config(profile)
        if variant=='baseline':
            run.HERE=ORIGINAL
            cfg['modules']=dict.fromkeys(cfg['modules'],False)
        args=SimpleNamespace(profile=profile,variant=variant,gpu=gpu,dry_run=False,split='test',checkpoint=checkpoint,output_root=OUT/profile/variant)
        run.run_infer(args,cfg,cfg['modules'])

if __name__=='__main__':
    if len(sys.argv)>1:
        evaluate(sys.argv[1],int(sys.argv[2]))
    else:
        OUT.mkdir(parents=True,exist_ok=True)
        digest=hashlib.sha256(SOURCE.read_bytes()).hexdigest()
        print('HELDOUT_CHECKPOINT',digest,flush=True)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures=[pool.submit(lane,p,i) for i,p in enumerate(PROFILES)]
            for f in futures: f.result()
        assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==digest
        with (OUT/'test_comparison.csv').open('w',newline='') as out:
            writer=csv.writer(out)
            writer.writerow(['dataset','pairs','source_fingerprint','checkpoint_sha256','metric','direction','retrained_c2rf','joint_model'])
            for p in PROFILES:
                dataset=run.NAMES[p]
                a,b=(metrics(OUT/p/v/'final'/dataset/'selected/metrics12.json') for v in ('baseline','joint_encoder_decoder'))
                same_input(a,b)
                for k,v in b['mean'].items():
                    writer.writerow([dataset,b['pairs'],b['source_fingerprint'],digest,k,b['directions'][k],a['mean'][k],v])
        print('HELDOUT_RESULTS_READY',flush=True)
