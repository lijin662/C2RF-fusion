"""Per-case metrics, source-content fingerprint and aggregate statistics."""
import csv
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image
from dataset import dataset_folders, paired_image_names
from .metrics import compute_metrics, PROTOCOL, METRICS, DIRECTIONS


def read_gray(path):
    with Image.open(path) as image:
        return np.array(image.convert('L'), dtype=np.uint8)


def main(opts):
    vi_folder, ir_folder = dataset_folders(opts, 'test')
    names = paired_image_names(vi_folder, ir_folder)
    experiment = Path(opts.output_dir) / opts.dataset / opts.experiment
    folder = Path(opts.fused_dir) if opts.fused_dir else experiment / 'fused'
    if not names or len({Path(name).stem for name in names}) != len(names):
        raise ValueError('Empty dataset or duplicate stems invalidate paired evaluation.')
    rows, fingerprint = [], hashlib.sha256()
    started = time.perf_counter()
    for index, name in enumerate(names):
        vi, ir = read_gray(Path(vi_folder) / name), read_gray(Path(ir_folder) / name)
        fused = read_gray(folder / (Path(name).stem + '.png'))
        fingerprint.update(name.encode() + b'\0')
        fingerprint.update(np.asarray(vi.shape, dtype='<i8').tobytes())
        fingerprint.update(vi.tobytes())
        fingerprint.update(ir.tobytes())
        rows.append({'name': name, **compute_metrics(fused, vi, ir)})
        if (index + 1) % 50 == 0 or index + 1 == len(names):
            print('Metrics: %d/%d' % (index + 1, len(names)), flush=True)
    report = {'protocol': PROTOCOL, 'dataset': opts.dataset, 'pairs': len(rows),
              'source_fingerprint': fingerprint.hexdigest(), 'fused_dir': str(folder.resolve()),
              'directions': DIRECTIONS, 'seconds': time.perf_counter() - started,
              'definitions': 'PIL L uint8; MI bits summed; SSIM Gaussian11 source mean; '
                             'VIF pixel 4 scales summed; Qabf reflected Sobel/periodic orientation; '
                             'MSE/PSNR source-referenced only; PSNR capped at 120 dB.'}
    for statistic, operation in [('mean', np.mean), ('std', np.std), ('median', np.median)]:
        report[statistic] = {key: float(operation([row[key] for row in rows])) for key in METRICS}
    experiment.mkdir(parents=True, exist_ok=True)
    with (experiment / 'metrics12.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['name', *METRICS])
        writer.writeheader()
        writer.writerows(rows)
    (experiment / 'metrics12.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report, indent=2, allow_nan=False))
