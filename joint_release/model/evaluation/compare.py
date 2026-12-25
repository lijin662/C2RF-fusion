"""Paired per-image comparisons; never rank different datasets/protocols."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from .metrics import METRICS, DIRECTIONS, PROTOCOL


def compare(baseline, candidate, output, samples=2000):
    if samples < 100:
        raise ValueError('Use at least 100 bootstrap samples.')
    baseline, candidate, output = map(Path, (baseline, candidate, output))
    reports = [json.loads((p / 'metrics12.json').read_text()) for p in (baseline, candidate)]
    for key in ['protocol', 'dataset', 'pairs', 'source_fingerprint']:
        if reports[0][key] != reports[1][key]:
            raise ValueError('Paired comparison requires identical %s.' % key)
    if reports[0]['protocol'] != PROTOCOL:
        raise ValueError('Unsupported metric protocol.')
    tables = []
    for folder in (baseline, candidate):
        with (folder / 'metrics12.csv').open(newline='') as handle:
            rows = list(csv.DictReader(handle))
        table = {row['name']: row for row in rows}
        if len(table) != len(rows) or len(rows) != reports[0]['pairs']:
            raise ValueError('Duplicate names or inconsistent report/CSV counts.')
        tables.append(table)
    if tables[0].keys() != tables[1].keys():
        raise ValueError('Image sets differ; refusing an unpaired comparison.')
    names = sorted(tables[0])
    if not names:
        raise ValueError('No cases to compare.')
    summary = []
    for metric in METRICS:
        values = [np.array([float(table[n][metric]) for n in names]) for table in tables]
        if not all(np.isfinite(x).all() for x in values):
            raise ValueError('Non-finite per-image metrics.')
        raw = values[1] - values[0]
        signed = raw * (-1 if DIRECTIONS[metric] == 'lower' else 1)
        rng = np.random.default_rng(42)
        boot = np.empty(samples)
        for start in range(0, samples, 32):
            stop = min(start + 32, samples)
            indices = rng.integers(len(names), size=(stop - start, len(names)))
            boot[start:stop] = signed[indices].mean(axis=1)
        low, high = np.quantile(boot, [0.025, 0.975])
        summary.append({'metric': metric, 'direction': DIRECTIONS[metric],
                        'baseline': float(values[0].mean()), 'candidate': float(values[1].mean()),
                        'raw_delta': float(raw.mean()), 'improvement': float(signed.mean()),
                        'win_fraction': float((signed > 1e-12).mean()),
                        'tie_fraction': float((np.abs(signed) <= 1e-12).mean()),
                        'improvement_ci95_low': float(low), 'improvement_ci95_high': float(high)})
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'comparison.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    report = {'protocol': PROTOCOL, 'dataset': reports[0]['dataset'], 'pairs': len(names),
              'baseline': str(baseline), 'candidate': str(candidate), 'bootstrap_samples': samples,
              'seed': 42, 'metrics': summary,
              'warning': 'Image bootstrap only; not multi-seed uncertainty, not a composite ranking. '
                         'MSE/PSNR compare to sources, not fused ground truth. Higher EN/SF can mean noise.'}
    (output / 'comparison.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--samples', type=int, default=2000)
    args = parser.parse_args()
    print(json.dumps(compare(args.baseline, args.candidate, args.output, args.samples), indent=2))
