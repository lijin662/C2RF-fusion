"""Make deterministic, publication-ready qualitative and metric figures."""
import csv
import json
from pathlib import Path
import random

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent / 'C2RF-fusion'
OUT = HERE / 'figures'
PROFILES = {
    'roadscene': {
        'dataset': 'RoadScene', 'labels': ('Visible', 'Infrared'),
        'baseline': 'result/road-flooding/val/RoadScene/root-baseline/metrics12.json',
        'proposed': 'result/road-v66-val/RoadScene/road-v66-source02/metrics12.json'},
    'osdataset': {
        'dataset': 'OSDataset', 'labels': ('Optical', 'SAR'),
        'baseline': 'result/round-20261121-baseline-recheck/OSDataset/os-original-baseline-recheck/metrics12.json',
        'proposed': 'result/round-20261125-v65-val/OSDataset/os-v65-adaptive/metrics12.json'},
}


def tile(path, size=256):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert('RGB')
        canvas = Image.new('RGB', (size, size), (245, 245, 245))
        fit = ImageOps.contain(image, (size, size), Image.Resampling.LANCZOS)
        canvas.paste(fit, ((size - fit.width) // 2, (size - fit.height) // 2))
    return np.asarray(canvas)


def qualitative(profile, count=4, seed=42):
    cfg = PROFILES[profile]
    b = json.loads((PROJECT / cfg['baseline']).read_text())
    p = json.loads((PROJECT / cfg['proposed']).read_text())
    assert b['pairs'] == p['pairs'] and b['source_fingerprint'] == p['source_fingerprint']
    source = PROJECT / 'dataset' / 'val' / cfg['dataset']
    bdir, pdir = Path(b['fused_dir']), Path(p['fused_dir'])
    names = sorted(set(x.name for x in (source / 'vi').iterdir() if x.is_file())
                   & set(x.name for x in (source / 'ir').iterdir() if x.is_file())
                   & set(x.name for x in bdir.iterdir() if x.is_file())
                   & set(x.name for x in pdir.iterdir() if x.is_file()))
    assert len(names) == b['pairs'], (len(names), b['pairs'])
    chosen = sorted(random.Random(seed).sample(names, min(count, len(names))))
    fig, axes = plt.subplots(len(chosen), 5, figsize=(15, 3.2 * len(chosen)), squeeze=False)
    headers = (*cfg['labels'], 'C2RF baseline', 'RASC-Fuse', 'Absolute difference')
    for j, header in enumerate(headers): axes[0, j].set_title(header, fontsize=13)
    diff_artist = None
    for i, name in enumerate(chosen):
        source_vi = tile(source / 'vi' / name)
        source_ir = tile(source / 'ir' / name)
        base = tile(bdir / name)
        proposed = tile(pdir / name)
        diff = np.mean(np.abs(proposed.astype(np.float32) - base.astype(np.float32)), axis=2)
        for j, image in enumerate((source_vi, source_ir, base, proposed)):
            axes[i, j].imshow(image)
        diff_artist = axes[i, 4].imshow(diff, cmap='magma', vmin=0, vmax=40)
        axes[i, 0].set_ylabel(Path(name).stem, fontsize=9)
        for ax in axes[i]: ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(diff_artist, ax=axes[:, 4].tolist(), shrink=0.72, label='Mean absolute RGB change (0-255)')
    fig.suptitle(f'{cfg["dataset"]}: fixed-seed validation examples (seed={seed})', fontsize=15, y=0.995)
    fig.subplots_adjust(left=0.03, right=0.93, bottom=0.03, top=0.92, wspace=0.05, hspace=0.16)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'): fig.savefig(OUT / f'{profile}_qualitative.{ext}', dpi=220)
    plt.close(fig)
    return chosen


def metric_plot():
    path = PROJECT / 'result/round-20261125-v65-v66-comparison.csv'
    rows = list(csv.DictReader(path.open(newline='')))
    metrics = ('EN', 'SD', 'SF', 'MI', 'AG', 'CC', 'SCD', 'SSIM', 'VIF', 'Qabf', 'MSE', 'PSNR')
    values = {}
    for prefix, dataset in (('OS', 'OSDataset'), ('Road', 'RoadScene')):
        baseline = next(x for x in rows if x['model'] == f'{prefix} val baseline')
        improved = next(x for x in rows if x['model'].startswith(f'{prefix} val v'))
        assert baseline['source_fingerprint'] == improved['source_fingerprint']
        values[dataset] = [(float(improved[k]) - float(baseline[k])) / float(baseline[k]) * ( -100 if k == 'MSE' else 100) for k in metrics]
    x = np.arange(len(metrics))
    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.bar(x - 0.2, values['RoadScene'], 0.39, label='RoadScene (n=22)', color='#277da1')
    ax.bar(x + 0.2, values['OSDataset'], 0.39, label='OSDataset (n=952)', color='#f8961e')
    ax.axhline(0, color='#333333', lw=0.8)
    ax.set_xticks(x, metrics)
    ax.set_ylabel('Relative improvement over original C2RF (%)')
    ax.set_title('Validation-set fusion metrics; MSE sign inverted so higher means better')
    ax.legend(frameon=False)
    fig.tight_layout()
    for ext in ('png', 'pdf'): fig.savefig(OUT / f'validation_metrics.{ext}', dpi=220)
    plt.close(fig)


def architecture():
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig, ax = plt.subplots(figsize=(12, 5.8))
    ax.set_xlim(0, 12); ax.set_ylim(0, 6); ax.axis('off')
    boxes = [
        (0.3, 2.25, 1.7, 1.5, 'Paired inputs' + chr(10) + 'Visible/Optical + IR/SAR', '#dceaf4'),
        (2.55, 2.25, 1.7, 1.5, 'Shared C2RF' + chr(10) + 'encoder', '#e7e3f3'),
        (4.8, 3.55, 2.0, 1.35, 'RDFE' + chr(10) + 'Frequency experts', '#d7efe3'),
        (4.8, 1.1, 2.0, 1.35, 'CIG' + chr(10) + 'Complementary gate', '#d7efe3'),
        (7.35, 2.25, 1.7, 1.5, 'Fusion +' + chr(10) + 'decoder', '#e7e3f3'),
        (9.6, 2.25, 2.0, 1.5, 'DLC / DDC' + chr(10) + 'Domain calibration', '#f9e7cd'),
    ]
    for x,y,w,h,label,color in boxes:
        patch=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.08',linewidth=1.4,edgecolor='#444',facecolor=color)
        ax.add_patch(patch);ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=10)
    arrows=[((2.0,3),(2.55,3)),((4.25,3),(4.8,4.2)),((4.25,3),(4.8,1.8)),((6.8,4.2),(7.35,3)),((6.8,1.8),(7.35,3)),((9.05,3),(9.6,3))]
    for a,b in arrows: ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=13,lw=1.5,color='#444'))
    ax.text(6,5.53,'RASC-Fuse: dataset-configurable modules',ha='center',fontsize=16,weight='bold')
    ax.text(6,0.35,'RFL guides training; RoadScene uses RDFE+CIG+DDC, OSDataset uses RFL+DLC.',ha='center',fontsize=10)
    fig.tight_layout()
    for ext in ('png','pdf'): fig.savefig(OUT / f'architecture.{ext}',dpi=220)
    plt.close(fig)


if __name__ == '__main__':
    selected={name:qualitative(name) for name in PROFILES}
    metric_plot(); architecture()
    (OUT / 'selected_examples.json').write_text(json.dumps(selected,indent=2)+chr(10))
    print('FIGURES',OUT,selected)
