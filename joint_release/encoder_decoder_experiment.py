"""Run stage ablations on both datasets with identical within-dataset starts."""
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import os
import subprocess
import sys
import time

from continue_optimization import metrics, old_result, same_input
from paired import ORIGINAL, ROOT, PROFILES, metric_path, run

VARIANTS = {
    'stage_encoder': {'fusion.encoder_refinement.gain'},
    'stage_decoder': {'fusion.decoder_refinement.detail', 'fusion.decoder_refinement.contrast'},
    'stage_both': {'fusion.encoder_refinement.gain', 'fusion.decoder_refinement.detail',
                   'fusion.decoder_refinement.contrast'},
}


def initial(profile):
    if profile == 'roadscene':
        return ORIGINAL / 'results/ablation/roadscene/train/RoadScene/no_rdfe/latest.pt'
    return ROOT.parent / 'train/OSDataset/os_cig/latest.pt'


def verify(profile, variant, smoke):
    import torch
    path = ROOT / 'smoke_unified' / profile if smoke else ROOT / profile
    path = path / 'train' / run.NAMES[profile] / variant / 'latest.pt'
    baseline, model = [torch.load(p, map_location='cpu', weights_only=True)['model'] for p in (initial(profile), path)]
    extra = VARIANTS[variant]
    if set(model) != set(baseline) | extra or any(not torch.equal(model[key], value) for key, value in baseline.items()):
        raise RuntimeError(f'Unexpected pretrained state drift: {profile}, {variant}')
    for key in extra:
        value = model[key]
        if not torch.isfinite(value).all() or not value.abs().max() > 0:
            raise RuntimeError(f'Refinement failed to train: {profile}, {variant}, {key}')
    print('STAGE_WEIGHTS_VERIFIED', profile, variant, 'smoke' if smoke else 'train', flush=True)


def wait_gpu(gpu):
    deadline = time.monotonic() + 2 * 3600
    while time.monotonic() < deadline:
        memory = subprocess.check_output(['nvidia-smi', '-i', str(gpu), '--query-gpu=memory.used',
                                          '--format=csv,noheader,nounits'], text=True).strip()
        if int(memory) < 512:
            return
        time.sleep(15)
    raise TimeoutError(f'GPU {gpu} remained occupied')


def lane(profile, gpu):
    # Evaluate the combined configuration first, followed by independent ablations.
    for variant in ('stage_both', 'stage_encoder', 'stage_decoder'):
        wait_gpu(gpu)
        with (ROOT / f'{profile}-{variant}.log').open('w') as log:
            print('STAGE_STARTED', profile, variant, f'cuda:{gpu}', flush=True)
            subprocess.run([sys.executable, '-u', ROOT / 'paired.py', profile, variant, str(gpu)],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        verify(profile, variant, False)


def report():
    temporary = ROOT / 'encoder_decoder_comparison.tmp'
    with temporary.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['dataset', 'variant', 'pairs', 'source_fingerprint', 'metric', 'direction',
                         'value', 'delta_vs_frozen_control', 'delta_vs_previous_full', 'delta_vs_retrained_c2rf'])
        for profile in PROFILES:
            base = old_result(profile, 'baseline')
            prev = old_result(profile, 'full')
            control = (old_result(profile, 'no_rdfe') if profile == 'roadscene' else
                       metrics(ROOT.parent / 'val/os_cig/final/OSDataset/selected/metrics12.json'))
            references = {'frozen_control': control, 'previous_full': prev, 'retrained_c2rf': base}
            variants = {name: metrics(metric_path(profile, name)) for name in VARIANTS}
            for name, candidate in (references | variants).items():
                same_input(control, candidate)
                for key, value in candidate['mean'].items():
                    writer.writerow([run.NAMES[profile], name, candidate['pairs'], candidate['source_fingerprint'],
                                     key, candidate['directions'][key], value, value - control['mean'][key],
                                     value - prev['mean'][key], value - base['mean'][key]])
    temporary.replace(ROOT / 'encoder_decoder_comparison.csv')


if __name__ == '__main__':
    os.environ['OMP_NUM_THREADS'] = '2'
    for profile in PROFILES:
        for variant in VARIANTS:
            subprocess.run([sys.executable, '-u', ROOT / 'paired.py', profile, variant, '0', 'smoke'], check=True)
            verify(profile, variant, True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks = [pool.submit(lane, profile, gpu) for gpu, profile in enumerate(PROFILES)]
        for task in tasks:
            task.result()
    report()
    print('ENCODER_DECODER_RESULTS_READY', flush=True)
