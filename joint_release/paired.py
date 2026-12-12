"""Run paired continuation with one optional shared detail block on both datasets."""
import csv
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
ORIGINAL = Path(os.environ.get('RASC_ORIGINAL', ROOT.parent)).resolve()
sys.path.insert(0, str(ORIGINAL))
import run

run.HERE = ROOT
native_invoke = run.invoke
PROFILES = ('roadscene', 'osdataset')


def metric_path(profile, variant):
    return ROOT / profile / 'val' / variant / 'final' / run.NAMES[profile] / 'selected/metrics12.json'


def fit(profile, pair, gpu, smoke=False):
    cfg = run.config(profile)
    dataset = cfg['dataset']
    cfg['modules'].update(RDFE=False, CIG=True, RFL=True)
    if run.architecture(cfg['modules']) != ('baseline', 'complementary', 'reliability'):
        raise RuntimeError('Unexpected shared fusion architecture')
    if profile == 'roadscene':
        initial = ORIGINAL / 'results/ablation/roadscene/train/RoadScene/no_rdfe/latest.pt'
    else:
        initial = ROOT.parent / 'train/OSDataset/os_cig/latest.pt'
    if not initial.is_file():
        raise FileNotFoundError(initial)
    params = dict(cfg['train'], epochs=4, warmup_epochs=0, lr=0.00005, seed=44)
    stage_mode = {'stage_encoder': 'encoder', 'stage_decoder': 'decoder', 'stage_both': 'both'}.get(pair, '')
    frozen = bool(stage_mode) or pair in ('frozen_multiscale', 'frozen_structure', 'frozen_detail_budget', 'frozen_contrast_detail')
    if frozen:
        params.update(epochs=4 if profile == 'roadscene' else 2, lr=0.003)
    if pair == 'frozen_structure':
        params['structure_weight'] *= 1.5
    if smoke:
        params.update(epochs=1, batch_size=2, workers=0, crop_size=64, precision='fp32')
    cfg['train'] = params
    folder = ROOT / 'smoke_unified' / profile if smoke else ROOT / profile
    args = SimpleNamespace(profile=profile, variant=pair, gpu=gpu, dry_run=False,
                           epochs=None, max_steps=1 if smoke else 0, split='val',
                           checkpoint=None, output_root=folder / 'train')
    checkpoint = args.output_root / dataset / pair / 'latest.pt'

    def invoke(parts, dry_run=False, env=None):
        command = [str(p) for p in parts]
        env = dict(os.environ if env is None else env)
        env['RASC_SHARED_RESIDUAL'] = {'shared_detail': '1', 'multiscale_detail': '2', 'frozen_multiscale': '2', 'frozen_structure': '2', 'frozen_detail_budget': '3', 'frozen_contrast_detail': '4'}.get(pair, '0')
        env['RASC_FREEZE_BACKBONE'] = '1' if frozen else '0'
        env['RASC_STAGE_REFINEMENT'] = stage_mode
        if '--random_init' in command:
            command.remove('--random_init')
            command += ['--fusion_checkpoint', str(initial)]
        if smoke:
            command[command.index('--device') + 1] = 'cpu'
            env.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
        native_invoke(command, dry_run, env)

    run.invoke = invoke
    if not checkpoint.exists():
        run.run_train(args, cfg, cfg['modules'])
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if smoke:
        print('SMOKE_PASS', profile, pair, flush=True)
        return
    args.checkpoint = checkpoint
    args.output_root = ROOT / profile / 'val' / pair
    declaration = {
        'backbone': {'detail_fusion': 'baseline', 'interaction': 'complementary',
                     'detail_residual': pair if pair != 'continuation_control' else 'off'},
        'training_loss': 'reliability', 'initial_checkpoint': str(initial),
        'stage_refinement': stage_mode or 'off',
        'frozen_backbone': frozen, 'lr': params['lr'],
        'structure_weight': params['structure_weight'],
        'seed': params['seed'], 'epochs': params['epochs'],
        'sensor_options': {key: cfg['modules'][key] for key in ('RMSC', 'DLC', 'DDC')},
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / 'shared_backbone.json').write_text(json.dumps(declaration, indent=2) + '\n')
    if not metric_path(profile, pair).is_file():
        run.run_infer(args, cfg, cfg['modules'])


def lane(profile, gpu):
    for variant in ('shared_detail', 'continuation_control'):
        path = ROOT / f'{profile}-{variant}.log'
        with path.open('w') as stream:
            subprocess.run([sys.executable, '-u', __file__, profile, variant, str(gpu)],
                           stdout=stream, stderr=subprocess.STDOUT, check=True)
    print('PAIRED_EVALUATION_COMPLETE', profile, flush=True)


def summarize():
    for profile, dataset in run.NAMES.items():
        variants = {
            'retrained_c2rf': ORIGINAL / 'results/ablation' / profile / 'val/baseline/final' / dataset / 'selected/metrics12.json',
            'previous_full': ORIGINAL / 'results/ablation' / profile / 'val/full/final' / dataset / 'selected/metrics12.json',
            'continuation_control': metric_path(profile, 'continuation_control'),
            'shared_detail': metric_path(profile, 'shared_detail'),
        }
        rows = {name: json.loads(path.read_text()) for name, path in variants.items()}
        control = rows['continuation_control']
        metrics = list(control['mean'])
        with (ROOT / f'{profile}-comparison.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['variant', 'pairs', 'source_fingerprint', *metrics,
                             *[f'delta_vs_continuation_{name}' for name in metrics]])
            for name, row in rows.items():
                scores = row['mean']
                if row['source_fingerprint'] != control['source_fingerprint'] or row['pairs'] != control['pairs']:
                    raise ValueError(f'Different evaluation inputs: {profile}, {name}')
                if set(scores) != set(metrics) or not all(math.isfinite(v) for v in scores.values()):
                    raise ValueError(f'Invalid metric set: {profile}, {name}')
                writer.writerow([name, row['pairs'], row['source_fingerprint'], *[scores[k] for k in metrics],
                                 *[scores[k] - control['mean'][k] for k in metrics]])


def queue():
    seed_log = ROOT.parent / 'seed43/queue.log'
    deadline = time.monotonic() + 8 * 3600
    print('WAITING_FOR_MATCHED_CIG_RUN', flush=True)
    while 'MATCHED_SEED43_COMPLETE' not in seed_log.read_text():
        if time.monotonic() >= deadline:
            raise TimeoutError(seed_log)
        time.sleep(30)
    for profile in PROFILES:
        subprocess.run([sys.executable, '-u', __file__, profile, 'shared_detail', '0', 'smoke'], check=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks = [pool.submit(lane, profile, gpu) for gpu, profile in enumerate(PROFILES)]
        for task in tasks:
            task.result()
    summarize()
    print('SHARED_DETAIL_COMPARISON_READY', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'queue':
        queue()
    else:
        fit(sys.argv[1], sys.argv[2], int(sys.argv[3]), len(sys.argv) > 4)
