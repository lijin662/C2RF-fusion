"""Select a shared module on validation and run the fallback when needed."""
import csv
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import subprocess
import sys
import time

from paired import ROOT, ORIGINAL, PROFILES, metric_path, run

KEY = ('EN', 'SD', 'SF', 'VIF', 'Qabf')


def metrics(path):
    obj = json.loads(path.read_text())
    if not all(math.isfinite(value) for value in obj['mean'].values()):
        raise ValueError(f'Non-finite metric in {path}')
    return obj


def same_input(a, b):
    if any(a[key] != b[key] for key in ('protocol', 'source_fingerprint', 'pairs', 'directions')):
        raise ValueError('Runs have different evaluation inputs or metric protocols')


def old_result(profile, name):
    dataset = run.NAMES[profile]
    return metrics(ORIGINAL / 'results/ablation' / profile / 'val' / name
                   / 'final' / dataset / 'selected/metrics12.json')


def signed_relative(proposed, reference, key):
    initial = reference['mean'][key]
    direction = 1 if reference['directions'][key] == 'higher' else -1
    return direction * (proposed['mean'][key] - initial) / max(abs(initial), 1e-8)


def qualify(candidate):
    accepted = True
    for profile in PROFILES:
        proposed = metrics(metric_path(profile, candidate))
        controls = [metrics(metric_path(profile, 'continuation_control')), old_result(profile, 'full')]
        for ref in controls:
            same_input(proposed, ref)
        paired_deltas = [signed_relative(proposed, controls[0], k) for k in KEY]
        full_deltas = [signed_relative(proposed, controls[1], k) for k in KEY]
        passed = min(paired_deltas + full_deltas) >= -0.001 and max(paired_deltas) >= 0.001
        print('SCREEN', profile, candidate, 'pass' if passed else 'review',
              'vs matched', dict(zip(KEY, paired_deltas)), 'vs previous full', dict(zip(KEY, full_deltas)), flush=True)
        accepted &= passed
    return accepted


def budget_table():
    dest = ROOT / 'shared_candidate_metrics.csv'
    temp = dest.with_suffix('.tmp')
    with temp.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['dataset', 'variant', 'pairs', 'source_fingerprint', 'metric', 'direction',
                         'value', 'delta_vs_paired_control', 'delta_vs_previous_full', 'delta_vs_retrained_c2rf'])
        for profile in PROFILES:
            previous = old_result(profile, 'full')
            baseline = old_result(profile, 'baseline')
            control = metrics(metric_path(profile, 'continuation_control'))
            records = {'previous_full': previous, 'retrained_c2rf': baseline,
                       'continuation_control': control, 'shared_detail': metrics(metric_path(profile, 'shared_detail'))}
            fallback = metric_path(profile, 'multiscale_detail')
            if fallback.is_file():
                records['multiscale_detail'] = metrics(fallback)
            for variant, values in records.items():
                same_input(values, control)
                for key, value in values['mean'].items():
                    writer.writerow([run.NAMES[profile], variant, values['pairs'], values['source_fingerprint'],
                                     key, values['directions'][key], value, value - control['mean'][key],
                                     value - previous['mean'][key], value - baseline['mean'][key]])
    temp.replace(dest)


def os_seed_check():
    dest = ROOT / 'cig_seed43.csv'
    base = ROOT.parent / 'seed43/val'
    suffix = Path('final/OSDataset/selected/metrics12.json')
    control, cig = [metrics(base / name / suffix) for name in ('os_control', 'os_cig')]
    same_input(control, cig)
    with dest.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['metric', 'direction', 'control', 'cig', 'cig_delta', 'pairs', 'source_fingerprint'])
        for key, value in control['mean'].items():
            writer.writerow([key, control['directions'][key], value, cig['mean'][key], cig['mean'][key] - value,
                             control['pairs'], control['source_fingerprint']])


def wait_for(path, marker, hours):
    deadline = time.monotonic() + hours * 3600
    print('WAITING', path.name, marker, flush=True)
    while time.monotonic() < deadline:
        text = path.read_text()
        if marker in text:
            return
        if 'Traceback (most recent call last)' in text:
            raise RuntimeError(f'Previous stage exited with an error: {path}')
        time.sleep(30)
    raise TimeoutError(path)


def evaluate_alternative(profile, gpu):
    with (ROOT / f'{profile}-multiscale_detail.log').open('w') as log:
        subprocess.run([sys.executable, '-u', ROOT / 'paired.py', profile, 'multiscale_detail', str(gpu)],
                       stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == '__main__':
    wait_for(ROOT.parent / 'seed43/queue.log', 'MATCHED_SEED43_COMPLETE', 8)
    os_seed_check()
    wait_for(ROOT / 'queue.log', 'SHARED_DETAIL_COMPARISON_READY', 8)
    budget_table()
    if qualify('shared_detail'):
        print('SELECTED_ON_VALIDATION shared_detail', flush=True)
    else:
        for profile in PROFILES:
            subprocess.run([sys.executable, '-u', ROOT / 'paired.py', profile, 'multiscale_detail', '0', 'smoke'],
                           check=True)
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(evaluate_alternative, profile, gpu) for gpu, profile in enumerate(PROFILES)]
            for job in jobs:
                job.result()
        budget_table()
        status = 'SELECTED_ON_VALIDATION' if qualify('multiscale_detail') else 'NO_CANDIDATE_MEETS_SCREEN'
        print(status, 'multiscale_detail', flush=True)
