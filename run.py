"""Portable shared-weight RASC-Fuse training, inference and evaluation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
MODEL = HERE / 'joint_release/model'

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['train', 'infer', 'evaluate'])
    p.add_argument('--data-root', type=Path, required=True, help='Contains train/test/<dataset>/{ir,vi}')
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--output', type=Path, default=HERE / 'outputs')
    p.add_argument('--device', default='cuda', choices=['cuda','cpu','mps','auto'])
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--dry-run', action='store_true')
    args, extra = p.parse_known_args()
    if args.action != 'train' and not args.checkpoint:
        p.error('--checkpoint is required for inference/evaluation')
    if args.checkpoint and not args.checkpoint.is_file():
        p.error('Checkpoint does not exist: ' + str(args.checkpoint))
    root, output = args.data_root.resolve(), args.output.resolve()
    env = dict(os.environ, RASC_STAGE_REFINEMENT='both', RASC_SHARED_RESIDUAL='0',
               RASC_CCR='0', RASC_FREEZE_BACKBONE='0', RASC_JOINT_TRAIN='0')
    common = ['--device',args.device,'--gpu',str(args.gpu),'--fusion_type','baseline',
              '--interaction_type','complementary','--rmsc','off','--experiment','shared']
    def launch(script, options):
        command = [sys.executable, str(MODEL/script), *common, *options, *extra]
        if args.dry_run:
            print(json.dumps(command)); return
        subprocess.run(command, cwd=HERE, env=env, check=True)
    if args.action == 'train':
        env['RASC_JOINT_TRAIN'] = '1'
        launch('train_Fu.py', ['--dataset','OSDataset','--train_dataroot',str(root/'train'),
               '--output_dir',str(output),'--loss_type','reliability','--optimizer','adamw',
               '--n_ep_Fu','4' if args.checkpoint else '150',
               '--warmup_epochs','0' if args.checkpoint else '50',
               *(['--fusion_checkpoint',str(args.checkpoint.resolve())] if args.checkpoint else ['--random_init'])])
        return
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    for dataset in ['RoadScene','OSDataset']:
        launch('fuse.py', ['--dataset',dataset,'--test_dataroot',str(root/'test'),
               '--fusion_checkpoint',str(args.checkpoint.resolve()),'--output_dir',str(output)])
        if args.action == 'evaluate':
            launch('evaluate_fusion.py', ['--dataset',dataset,'--test_dataroot',str(root/'test'),
                   '--fused_dir',str(output/dataset/'shared/fused'),'--output_dir',str(output)])
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() != digest:
        raise RuntimeError('Checkpoint changed during evaluation')
    if not args.dry_run:
        (output/'shared_checkpoint.json').write_text(json.dumps(dict(checkpoint=str(args.checkpoint.resolve()),
            sha256=digest,datasets=['RoadScene','OSDataset']), indent=2))

if __name__ == '__main__':
    main()
