"""Reproducible baseline, RASC-Fuse, and module ablation runner."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent / 'C2RF-fusion'
NAMES = {'roadscene': 'RoadScene', 'osdataset': 'OSDataset'}
MODULES = ('RDFE', 'CIG', 'RFL', 'DLC', 'DDC', 'RMSC')


def config(profile):
    value = json.loads((HERE / 'configs' / f'{profile}.json').read_text())
    assert value['dataset'] == NAMES[profile]
    assert set(value['modules']) == set(MODULES)
    return value


def variant_modules(cfg, variant):
    full = dict(cfg['modules'])
    if variant == 'full':
        return full
    if variant == 'baseline':
        return {key: False for key in MODULES}
    if variant.startswith('no_'):
        key = variant[3:].upper()
        if key not in MODULES or not full[key]:
            raise ValueError(f'Cannot remove {key} from this profile')
        full[key] = False
        return full
    if variant == 'rfl':
        return {key: key == 'RFL' for key in MODULES}
    if variant == 'rdfe_rfl' and cfg['dataset'] == 'RoadScene':
        return {key: key in ('RDFE', 'RFL') for key in MODULES}
    if variant == 'rdfe_cig_rfl' and cfg['dataset'] == 'RoadScene':
        return {key: key in ('RDFE', 'CIG', 'RFL') for key in MODULES}
    raise ValueError(f'Unknown variant: {variant}')


def architecture(modules):
    return ('moe_freq' if modules['RDFE'] else 'baseline',
            'complementary' if modules['CIG'] else 'baseline',
            'reliability' if modules['RFL'] else 'baseline')


def invoke(parts, dry_run=False, env=None):
    command = [str(part) for part in parts]
    print('RUN', ' '.join(command), flush=True)
    if not dry_run:
        subprocess.run(command, check=True, cwd=PROJECT, env=env)


def run_infer(args, cfg, modules):
    dataset = cfg['dataset']
    source_root = PROJECT / cfg['data_root'] / args.split
    source_pair = source_root / dataset
    if not args.dry_run and not source_pair.is_dir():
        raise FileNotFoundError(source_pair)
    output = Path(args.output_root).resolve() if args.output_root else HERE / 'results' / args.profile / args.variant / args.split
    raw_root, final_root = output / 'raw', output / 'final'
    is_baseline = args.variant == 'baseline'
    engine = HERE / ('baseline' if is_baseline else 'model')
    checkpoint = Path(args.checkpoint).resolve() if args.checkpoint else PROJECT / cfg['baseline_checkpoint' if is_baseline else 'selected_checkpoint']
    post_only = args.variant in ('no_dlc', 'no_ddc')
    if not args.checkpoint and not (is_baseline or args.variant == 'full' or post_only):
        raise ValueError('This ablation needs its own trained --checkpoint')
    if not args.dry_run and not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    fusion_type, interaction_type, _ = architecture(modules)
    env = dict(os.environ, PYTHONPATH=str(engine) + os.pathsep + str(PROJECT))
    command = [sys.executable, engine / 'fuse.py', '--dataset', dataset,
               '--experiment', 'raw', '--fusion_checkpoint', checkpoint,
               '--output_dir', raw_root, '--test_dataroot', source_root,
               '--device', 'cuda', '--gpu', args.gpu, '--phase', 'test']
    if not is_baseline:
        command += ['--fusion_type', fusion_type, '--interaction_type', interaction_type, '--rmsc', 'on' if modules['RMSC'] else 'off']
    invoke(command, args.dry_run, env)
    raw = raw_root / dataset / 'raw' / 'fused'
    final = final_root / dataset / 'selected' / 'fused'
    if modules['DLC']:
        cal = cfg['calibration']
        invoke([sys.executable, HERE / 'model/modules/rasc/domain_calibration.py',
                '--fused', raw, '--source_root', source_pair, '--destination', final,
                '--threshold', cal['threshold'], '--dark_clahe', cal['dark_clahe'],
                '--bright_clahe', cal['bright_clahe'], '--dark_source', cal['dark_source'],
                '--bright_source', cal['bright_source']], args.dry_run)
    elif modules['DDC']:
        intermediate = output / 'detail' / dataset / 'detail' / 'fused'
        invoke([sys.executable, HERE / 'model/modules/rasc/detail_calibration.py',
                '--source', raw, '--destination', intermediate,
                '--amount', cfg['calibration']['detail_amount']], args.dry_run)
        invoke([sys.executable, HERE / 'model/modules/rasc/source_consistency.py',
                '--fused', intermediate, '--source_root', source_pair,
                '--destination', final, '--alpha', cfg['calibration']['source_alpha']], args.dry_run)
    elif args.dry_run:
        print('COPY', raw, final)
    else:
        final.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(raw, final, dirs_exist_ok=True)
    invoke([sys.executable, HERE / 'model/evaluate_fusion.py', '--dataset', dataset,
            '--experiment', 'selected', '--output_dir', final_root,
            '--test_dataroot', source_root, '--phase', 'test'], args.dry_run, env)
    if not args.dry_run:
        output.mkdir(parents=True, exist_ok=True)
        (output / 'run_config.json').write_text(json.dumps({
            'profile': args.profile, 'variant': args.variant, 'modules': modules,
            'checkpoint': str(checkpoint), 'split': args.split}, indent=2) + chr(10))
    print('METRICS', final_root / dataset / 'selected' / 'metrics12.json')


def run_train(args, cfg, modules):
    dataset = cfg['dataset']
    engine = HERE / 'model'
    fusion_type, interaction_type, loss_type = architecture(modules)
    values = cfg['train']
    output = Path(args.output_root).resolve() if args.output_root else HERE / 'results' / 'train' / args.profile
    env = dict(os.environ, PYTHONPATH=str(engine) + os.pathsep + str(PROJECT))
    command = [sys.executable, engine / 'train_Fu.py', '--dataset', dataset,
               '--train_dataroot', PROJECT / cfg['data_root'] / 'train',
               '--device', 'cuda', '--gpu', args.gpu, '--output_dir', output,
               '--experiment', args.variant, '--fusion_type', fusion_type,
               '--interaction_type', interaction_type, '--loss_type', loss_type,
               '--random_init', '--batch_size', values['batch_size'],
               '--nThreads', values['workers'], '--crop_size', values['crop_size'],
               '--n_ep_Fu', args.epochs or values['epochs'],
               '--warmup_epochs', values['warmup_epochs'], '--lr', values['lr'],
               '--optimizer', values['optimizer'], '--weight_decay', values['weight_decay'],
               '--seed', values['seed'], '--precision', values['precision'],
               '--structure_weight', values['structure_weight'],
               '--gradient_weight', values['gradient_weight'],
               '--contrast_weight', values['contrast_weight'],
               '--detail_weight', values['detail_weight'],
               '--reliability_floor', values['reliability_floor'],
               '--model_save_freq', 1]
    if args.variant != 'baseline':
        command += ['--rmsc', 'on' if modules['RMSC'] else 'off']
    if args.max_steps:
        command += ['--max_steps', args.max_steps]
    invoke(command, args.dry_run, env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for action in ('infer', 'train', 'ablate-plan'):
        p = sub.add_parser(action)
        p.add_argument('--profile', choices=NAMES, required=True)
        p.add_argument('--variant', default='full')
        p.add_argument('--gpu', type=int, default=0)
        p.add_argument('--dry-run', action='store_true')
        p.add_argument('--output-root')
        if action == 'infer':
            p.add_argument('--split', choices=('val', 'test'), default='val')
            p.add_argument('--checkpoint')
        if action == 'train':
            p.add_argument('--epochs', type=int)
            p.add_argument('--max-steps', type=int, default=0)
    args = parser.parse_args()
    cfg = config(args.profile)
    if args.action == 'ablate-plan':
        variants = (('baseline', 'rfl', 'rdfe_rfl', 'rdfe_cig_rfl', 'no_rdfe', 'no_cig', 'no_rfl', 'no_ddc', 'full')
                    if args.profile == 'roadscene' else ('baseline', 'rfl', 'no_rfl', 'no_dlc', 'no_rmsc', 'full'))
        for variant in variants:
            modules = variant_modules(cfg, variant)
            print(variant, ' '.join(name for name in MODULES if modules[name]) or 'none')
        return
    modules = variant_modules(cfg, args.variant)
    if args.action == 'train':
        run_train(args, cfg, modules)
    else:
        run_infer(args, cfg, modules)


if __name__ == '__main__':
    main()
