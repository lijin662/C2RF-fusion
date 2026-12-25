"""Prepare C2RF optical/SAR pairs from an OSdataset ZIP or extracted directory."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import re
from zipfile import ZipFile

from PIL import Image, ImageDraw


PATTERN = re.compile(r'(opt|sar)(\d+)\.(png|jpg|jpeg|bmp|tif|tiff)', re.I)


def find_split_folder(source, resolution, split):
    """Accept public_data/, OSdataset/, 256/, or the selected split folder."""
    candidates = set()
    for folder in [source, *source.rglob(split)]:
        if not folder.is_dir():
            continue
        if folder.name == split and folder.parent.name in {'256', '512'}:
            if folder.parent.name == str(resolution):
                candidates.add(folder)
        elif folder.name == split and any(PATTERN.fullmatch(p.name) for p in folder.iterdir() if p.is_file()):
            candidates.add(folder)
    if not candidates:
        # A flat directory is accepted only when it contains the image pairs itself.
        # Do not silently relabel a different named split/resolution.
        if source.name in {'train', 'val', 'test'} and source.name != split:
            raise ValueError('Source is the %s split, not %s.' % (source.name, split))
        if source.parent.name in {'256', '512'} and source.parent.name != str(resolution):
            raise ValueError('Source resolution differs from --resolution.')
        if any(PATTERN.fullmatch(p.name) for p in source.iterdir() if p.is_file()):
            candidates.add(source)
    if len(candidates) != 1:
        raise ValueError('Expected one %s/%s image folder under %s; found: %s. '
                         'Point --source at the OSdataset directory or the desired split folder.' %
                         (resolution, split, source, sorted(map(str, candidates))))
    return candidates.pop()


def prepare(archive, output_root, dataset_name, resolution, split, limit=0, dry_run=False):
    if limit < 0:
        raise ValueError('--limit must be non-negative')
    source_path = Path(archive).expanduser().resolve()
    groups = defaultdict(dict)
    with ExitStack() as stack:
        if source_path.is_dir():
            folder = find_split_folder(source_path, resolution, split)
            entries = [(path.name, path, str(path)) for path in sorted(folder.iterdir()) if path.is_file()]
            def read(entry):
                return Image.open(entry)
        else:
            source = stack.enter_context(ZipFile(source_path))
            entries = []
            for info in source.infolist():
                parts = PurePosixPath(info.filename).parts
                if len(parts) >= 3 and parts[-3:-1] == (str(resolution), split):
                    entries.append((parts[-1], info, info.filename))
            def read(entry):
                return Image.open(BytesIO(source.read(entry)))
        for name, entry, original in entries:
            match = PATTERN.fullmatch(name)
            if not match:
                continue
            modality, pair_id = match.group(1).lower(), int(match.group(2))
            if modality in groups[pair_id]:
                raise ValueError('Duplicate %s image for pair %d' % (modality, pair_id))
            groups[pair_id][modality] = (entry, original)
        incomplete = [key for key, pair in groups.items() if set(pair) != {'opt', 'sar'}]
        if incomplete:
            raise ValueError('Unpaired optical/SAR IDs: %s' % incomplete[:20])
        ids = sorted(groups)
        if not ids:
            raise ValueError('No opt<ID>/sar<ID> pairs found for %s/%s' % (resolution, split))
        selected = ids[:limit] if limit else ids
        root = Path(output_root) / split / dataset_name
        print('%s: available=%d selected=%d -> %s' % (split, len(ids), len(selected), root))
        if dry_run:
            return {'available_pairs': len(ids), 'prepared_pairs': len(selected)}
        # Refuse pre-existing output before writing any images.
        if root.exists():
            raise FileExistsError('Output already exists: %s. Choose another output_root.' % root)
        records = []
        for pair_id in selected:
            record = {'id': pair_id, 'images': {}}
            for modality, output_folder in [('opt', 'vi'), ('sar', 'ir')]:
                entry, original = groups[pair_id][modality]
                target = root / output_folder / ('%d.png' % pair_id)
                with read(entry) as image:
                    image.load()
                    if image.size != (resolution, resolution):
                        raise ValueError('Unexpected image size for %s: %s' % (original, image.size))
                    record['images'][modality] = {'source': original, 'mode': image.mode,
                                                  'size': list(image.size), 'output': str(target)}
                    target.parent.mkdir(parents=True, exist_ok=True)
                    image.save(target, format='PNG')
            records.append(record)
        manifest = {'source': 'https://github.com/xym2009/OSdataset', 'input': str(source_path),
                    'input_type': 'directory' if source_path.is_dir() else 'zip',
                    'resolution': resolution, 'split': split, 'available_pairs': len(ids),
                    'prepared_pairs': len(selected), 'images': records}
        (root / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        tile = min(resolution, 256)
        preview = Image.new('RGB', (2 * tile, len(selected[:4]) * (tile + 24)), 'white')
        draw = ImageDraw.Draw(preview)
        for row, pair_id in enumerate(selected[:4]):
            for column, (output_folder, label) in enumerate([('vi', 'Optical'), ('ir', 'SAR')]):
                left, top = column * tile, row * (tile + 24)
                draw.text((left + 4, top + 4), '%s / %d' % (label, pair_id), fill='black')
                with Image.open(root / output_folder / ('%d.png' % pair_id)) as image:
                    preview.paste(image.convert('RGB').resize((tile, tile)), (left, top + 24))
        preview.save(root / 'preview.png')
        return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', '--archive', dest='source', type=Path,
                        default=Path('downloads/OSdataset.zip'), help='ZIP or extracted OSdataset/public_data directory')
    parser.add_argument('--output_root', type=Path, default=Path('dataset'))
    parser.add_argument('--dataset_name', default='OSDataset')
    parser.add_argument('--resolution', type=int, choices=[256, 512], default=256)
    parser.add_argument('--split', choices=['train', 'test', 'val', 'all'], default='test')
    parser.add_argument('--limit', type=int, default=0, help='0 prepares the full split')
    parser.add_argument('--dry_run', action='store_true', help='only inspect names/counts; write nothing')
    args = parser.parse_args()
    if args.limit < 0:
        parser.error('--limit must be non-negative')
    splits = ['train', 'val', 'test'] if args.split == 'all' else [args.split]
    for selected_split in splits:
        prepare(args.source, args.output_root, args.dataset_name, args.resolution,
                selected_split, args.limit, args.dry_run)
