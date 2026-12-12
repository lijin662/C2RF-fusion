"""Train a single RASC-Fuse checkpoint on both domains and verify its provenance."""
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

from continue_optimization import metrics, old_result, same_input
from paired import ROOT, PROFILES, run
from encoder_decoder_experiment import wait_gpu

OUT = ROOT / os.getenv('RASC_JOINT_OUTPUT', 'joint_same_checkpoint')
FRACTION = float(os.getenv('RASC_ROAD_FRACTION', '0.25'))
INITIAL = ROOT.parent / 'seed43/train/OSDataset/os_cig/latest.pt'
VARIANTS = ('joint_control', 'joint_encoder_decoder')


def config(profile):
    cfg = run.config(profile)
    cfg['modules'].update(RDFE=False, CIG=True, RFL=True)
    return cfg


def export_joint_checkpoint(source, variant, epochs):
    import torch
    log = OUT / f'{variant}.log'
    log_text = log.read_text()
    if f'JOINT_MIX OSDataset=8044 RoadScene=176 road_sampling_fraction={FRACTION} ' not in log_text:
        raise RuntimeError(f'Training data provenance missing from {log}')
    saved = torch.load(source, map_location='cpu', weights_only=True)
    if saved.get('epoch') != epochs or saved.get('stage') != 'fusion':
        raise RuntimeError(f'Joint training is incomplete: {source}')
    saved['joint_datasets'] = ['OSDataset', 'RoadScene']
    target = source.with_name('joint.pt')
    if target.is_file():
        existing = torch.load(target, map_location='cpu', weights_only=True)
        if (existing.get('joint_datasets') != saved['joint_datasets']
                or set(existing['model']) != set(saved['model'])
                or any(not torch.equal(tensor, existing['model'][key]) for key, tensor in saved['model'].items())):
            raise RuntimeError(f'Exported joint checkpoint differs from training result: {target}')
    else:
        temp = source.with_name('joint.pt.tmp')
        torch.save(saved, temp)
        temp.replace(target)
    return target


def execute(variant, gpu, smoke):
    if not INITIAL.is_file():
        raise FileNotFoundError(INITIAL)
    native = run.invoke
    stage = os.environ.get('RASC_JOINT_STAGE', 'both') if variant == 'joint_encoder_decoder' else ''

    def invoke(parts, dry_run=False, env=None):
        command = list(map(str, parts))
        env = dict(os.environ if env is None else env)
        env.update(RASC_JOINT_TRAIN='1', RASC_STAGE_REFINEMENT=stage,
                   RASC_SHARED_RESIDUAL='0', RASC_FREEZE_BACKBONE='0')
        if '--random_init' in command:
            command.remove('--random_init')
            command.extend(['--fusion_checkpoint', str(INITIAL)])
        if smoke:
            command[command.index('--device') + 1] = 'cpu'
            env.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
        native(command, dry_run, env)

    run.invoke = invoke
    cfg = config('osdataset')
    cfg['train'].update(epochs=4, warmup_epochs=0, lr=0.00005, seed=45)
    if smoke:
        cfg['train'].update(epochs=1, batch_size=2, workers=0, crop_size=64, precision='fp32')
    args = SimpleNamespace(profile='osdataset', variant=variant, gpu=gpu, dry_run=False, epochs=None,
                           max_steps=1 if smoke else 0, split='val', checkpoint=None,
                           output_root=OUT / ('smoke' if smoke else 'train'))
    checkpoint = args.output_root / 'OSDataset' / variant / 'latest.pt'
    if not checkpoint.exists():
        run.run_train(args, cfg, cfg['modules'])
    if not smoke:
        checkpoint = export_joint_checkpoint(checkpoint, variant, cfg['train']['epochs'])
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    print('JOINT_CHECKPOINT', variant, digest, 'smoke' if smoke else 'train', flush=True)
    if smoke:
        return
    args.checkpoint = checkpoint
    for profile in PROFILES:
        args.profile = profile
        args.output_root = OUT / 'val' / variant / profile
        cfg = config(profile)
        run.run_infer(args, cfg, cfg['modules'])
        args.output_root.joinpath('joint_checkpoint.json').write_text(json.dumps({
            'checkpoint': str(checkpoint), 'sha256': digest, 'profile': profile, 'stage': stage,
            'road_sampling_fraction': FRACTION, 'loss_weights_profile': 'osdataset', 'seed': 45,
        }, indent=2) + '\n')
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != digest:
        raise RuntimeError('Checkpoint changed during evaluation')


def lane(variant, gpu):
    wait_gpu(gpu)
    with (OUT / f'{variant}.log').open('a') as log:
        print('JOINT_START', variant, gpu, flush=True)
        subprocess.run([sys.executable, '-u', __file__, variant, str(gpu)], stdout=log, stderr=subprocess.STDOUT, check=True)


def report():
    records = {}
    for variant in VARIANTS:
        hashes = []
        for profile in PROFILES:
            path = OUT / 'val' / variant / profile
            data = json.loads(path.joinpath('joint_checkpoint.json').read_text())
            hashes.append(data['sha256'])
            records[profile, variant] = metrics(path / 'final' / run.NAMES[profile] / 'selected/metrics12.json')
        if len(set(hashes)) != 1:
            raise RuntimeError(f'{variant} used different weights between datasets')
    with OUT.joinpath('joint_comparison.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['dataset', 'pairs', 'source_fingerprint', 'metric', 'direction', 'retrained_c2rf',
                         'previous_full', 'joint_control', 'joint_encoder_decoder', 'delta_vs_joint_control'])
        for profile in PROFILES:
            control, candidate = (records[profile, name] for name in VARIANTS)
            base, previous = (old_result(profile, name) for name in ('baseline', 'full'))
            for comparison in (base, previous, candidate):
                same_input(control, comparison)
            for key, value in candidate['mean'].items():
                writer.writerow([run.NAMES[profile], candidate['pairs'], candidate['source_fingerprint'], key,
                                 candidate['directions'][key], base['mean'][key], previous['mean'][key],
                                 control['mean'][key], value, value - control['mean'][key]])


if __name__ == '__main__':
    if len(sys.argv) > 1:
        execute(sys.argv[1], int(sys.argv[2]), len(sys.argv) > 3)
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        for variant in VARIANTS:
            subprocess.run([sys.executable, '-u', __file__, variant, '0', 'smoke'], check=True)
        path = ROOT / 'encoder_decoder_experiment.log'
        deadline = time.monotonic() + 4 * 3600
        print('JOINT_WAITING_FOR_STAGE_ABLATIONS', flush=True)
        while 'ENCODER_DECODER_RESULTS_READY' not in path.read_text():
            if time.monotonic() >= deadline or 'Traceback (most recent call last)' in path.read_text():
                raise RuntimeError(f'Prior stage experiments did not complete: {path}')
            time.sleep(20)
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(lane, variant, gpu) for gpu, variant in enumerate(VARIANTS)]
            for job in jobs:
                job.result()
        report()
        print('JOINT_COMPARISON_READY', flush=True)
