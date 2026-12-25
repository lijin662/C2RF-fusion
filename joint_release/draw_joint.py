"""Select diverse RoadScene examples and plot transparent paired comparisons."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import uniform_filter, sobel

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent / 'C2RF-fusion'
REPORTS = [
    PROJECT / 'result/road-flooding/val/RoadScene/root-baseline/metrics12.json',
    PROJECT / 'result/road-v66-val/RoadScene/road-v66-source02/metrics12.json',
]
GROUPS = [
    'Quiet visible texture',
    'Axis-aligned edges',
    'Directional texture',
    'Dense visible texture',
]


def load(path, mode):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert(mode)
        return np.asarray(im)


def rank(values):
    return (np.argsort(np.argsort(values)) + 0.5) / len(values)


def inspect(paths, window):
    vis, ir = (load(p, 'L').astype(np.float32) for p in paths[:2])
    base, improved = (load(p, 'RGB').astype(np.float32) for p in paths[2:])
    if not (vis.shape == ir.shape == base.shape[:2] == improved.shape[:2]):
        raise ValueError(f'Image sizes differ for {paths[0].name}')
    k = min(window, *vis.shape)
    gx, gy = sobel(vis, axis=1) / 8, sobel(vis, axis=0) / 8
    grad = np.hypot(gx, gy)
    angle = np.arctan2(gy, gx)
    direction = abs(np.mean(grad * np.exp(2j * angle))) / (grad.mean() + 1e-6)
    axial = np.mean(grad * np.cos(4 * angle)) / (grad.mean() + 1e-6)
    diff = np.mean(np.abs(improved - base), axis=2)
    score = uniform_filter(diff, size=k)
    lo, hi = k // 2, k - k // 2
    valid = score[lo:vis.shape[0] - hi + 1, lo:vis.shape[1] - hi + 1]
    y, x = np.unravel_index(np.argmax(valid), valid.shape)
    return dict(
        texture=float(grad.mean()),
        axial=float(axial),
        directional=float(direction),
        roi=[int(x), int(y), k],
        delta=float(valid[y, x]),
    )


def stretch_rgb(arr, low, high):
    return np.clip((arr.astype(np.float32) - low) / (high - low), 0.0, 1.0)


def draw(rows, roots, output, stem, scale):
    labels = ('Optical', 'SAR') if 'OSDataset' in str(output) else ('Visible', 'Infrared')
    headings = [
        *labels, 'C2RF baseline', 'RASC-Fuse',
        'C2RF crop', 'RASC-Fuse crop', '|Change|',
    ]
    fig, axes = plt.subplots(
        len(rows), len(headings),
        figsize=(13.4, 2.07 * len(rows) + 0.7),
        layout='constrained',
        squeeze=False,
    )
    for ax, title in zip(axes[0], headings):
        ax.set_title(title, fontsize=10)

    artist = None
    for axrow, row in zip(axes, rows):
        vis = load(roots[0] / row['name'], 'RGB')
        ir = load(roots[1] / row['name'], 'L')
        base_full = load(roots[2] / row['name'], 'RGB')
        imp_full = load(roots[3] / row['name'], 'RGB')

        x, y, k = row['roi']
        base_crop = base_full[y:y + k, x:x + k]
        imp_crop = imp_full[y:y + k, x:x + k]
        diff = np.mean(
            np.abs(imp_crop.astype(np.float32) - base_crop.astype(np.float32)),
            axis=2,
        )

        low, high = np.percentile(
            np.concatenate([base_crop.ravel(), imp_crop.ravel()]), [2, 98]
        )
        if low == high:
            low, high = 0.0, 255.0

        panels = [
            (vis, dict()),
            (ir, dict(cmap='gray', vmin=0, vmax=255)),
            (base_full, dict()),
            (imp_full, dict()),
            (stretch_rgb(base_crop, low, high), dict()),
            (stretch_rgb(imp_crop, low, high), dict()),
            (diff, dict(cmap='magma', vmin=0, vmax=scale)),
        ]

        for j, (ax, (img, kwargs)) in enumerate(zip(axrow, panels)):
            im = ax.imshow(img, interpolation='nearest', **kwargs)
            if j == 6:
                artist = im
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if j < 4:
                ax.add_patch(
                    Rectangle(
                        (x - 0.5, y - 0.5), k, k,
                        fill=False, edgecolor='#ff5148', linewidth=1.15,
                    )
                )
        axrow[0].set_ylabel(
            row['group'].replace(' visible ', ' ') + '\n' + row['name'],
            fontsize=8,
        )

    bar = fig.colorbar(artist, ax=axes[:, -1], fraction=0.055, pad=0.03, extend='max')
    bar.set_label('Mean absolute RGB change (0–255)', fontsize=8)
    bar.ax.tick_params(labelsize=8)
    fig.supxlabel(
        'Full views: 0–255. Crops: identical 2nd–98th percentile range per pair. '
        'Examples selected for visual change.',
        fontsize=9,
    )
    for ext in ('png', 'pdf'):
        fig.savefig(output / f'{stem}.{ext}', dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'output_roadscene')
    parser.add_argument('--sources', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--proposed', type=Path, required=True)
    parser.add_argument('--window', type=int, default=64)
    args = parser.parse_args()
    if args.window < 8:
        parser.error('--window must be at least 8')

    baseline, proposed = [json.loads(p.read_text()) for p in (args.baseline, args.proposed)]
    assert baseline['source_fingerprint'] == proposed['source_fingerprint']

    sources = args.sources
    roots = [
        sources / 'vi',
        sources / 'ir',
        Path(baseline['fused_dir']),
        Path(proposed['fused_dir']),
    ]
    names = sorted(
        set.intersection(*[{p.name for p in r.iterdir() if p.is_file()} for r in roots])
    )
    if len(names) != baseline['pairs'] or len(names) < 4:
        raise ValueError(f'Unexpected matched image count: {len(names)}')

    candidates = [dict(name=n, **inspect([r / n for r in roots], args.window)) for n in names]
    texture, axial, direction, delta = (
        rank([r[k] for r in candidates])
        for k in ('texture', 'axial', 'directional', 'delta')
    )
    affinities = [
        1 - texture,
        axial * (0.55 + 0.45 * texture),
        direction * (1 - 0.65 * axial),
        texture * (1 - 0.55 * direction),
    ]

    per_group = min(4, len(names) // len(GROUPS))
    selected = []
    used = set()
    for label, affinity in zip(GROUPS, affinities):
        eligible = np.flatnonzero(affinity >= np.quantile(affinity, 0.80))
        order = eligible[np.argsort(delta[eligible], kind='stable')[::-1]]
        picks = [int(i) for i in order if int(i) not in used][:per_group]
        if len(picks) < per_group:
            fallback = np.argsort(affinity, kind='stable')[::-1]
            for i in fallback:
                idx = int(i)
                if idx not in used and idx not in picks:
                    picks.append(idx)
                    if len(picks) == per_group:
                        break
        assert len(picks) == per_group
        used.update(picks)
        selected.append([dict(candidates[i], group=label) for i in picks])

    abs_values = []
    for row in sum(selected, []):
        x, y, k = row['roi']
        a, b = [
            load(r / row['name'], 'RGB')[y:y + k, x:x + k].astype(np.float32)
            for r in roots[2:]
        ]
        abs_values.extend(np.mean(np.abs(a - b), axis=2).ravel())
    scale = max(5, int(np.ceil(np.percentile(abs_values, 99) / 5) * 5))

    args.output.mkdir(parents=True, exist_ok=True)
    for i, rows in enumerate(selected, 1):
        draw(rows, roots, args.output, f'comparison_group_{i}', scale)
    draw([g[0] for g in selected], roots, args.output, 'comparison_showcase', scale)

    manifest = dict(
        selection='Visible texture descriptors are heuristic, not semantic annotations. '
                  'Within each group we favor large real ROI changes.',
        source_fingerprint=baseline['source_fingerprint'],
        total_pairs=len(names),
        map_limit=scale,
        groups=selected,
    )
    (args.output / 'selection.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(
        'PLOTS_READY',
        len(names),
        len(used),
        scale,
        [[r['name'] for r in g] for g in selected],
        flush=True,
    )


if __name__ == '__main__':
    main()