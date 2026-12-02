"""Train and evaluate RASC-Fuse module ablations on one or more GPUs."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parents[1]
PROJECT = HERE
RUNNER = HERE / 'run.py'
TRAIN = {
    'roadscene': ('baseline', 'rfl', 'rdfe_rfl', 'rdfe_cig_rfl', 'no_rfl', 'no_rdfe', 'no_cig'),
    'osdataset': ('baseline', 'rfl'),
}
EVAL = {
    'roadscene': ('baseline', 'rfl', 'rdfe_rfl', 'rdfe_cig_rfl', 'no_rfl', 'no_rdfe', 'no_cig', 'no_ddc', 'full'),
    'osdataset': ('baseline', 'rfl', 'no_rfl', 'no_dlc', 'no_rmsc', 'full'),
}
REUSE = {
    'roadscene': {'full': 'rdfe_cig_rfl', 'no_ddc': 'rdfe_cig_rfl'},
    'osdataset': {'full': 'rfl', 'no_dlc': 'rfl', 'no_rmsc': 'rfl', 'no_rfl': 'baseline'},
}


def command(parts, log, dry_run):
    print('RUN', ' '.join(map(str, parts)), flush=True)
    if dry_run:
        return
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('w') as stream:
        subprocess.run(list(map(str, parts)), check=True, cwd=PROJECT,
                       stdout=stream, stderr=subprocess.STDOUT)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile', choices=TRAIN, required=True)
    p.add_argument('--gpus', default='0,1', help='Comma-separated GPU indices')
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--max-steps', type=int, default=0)
    p.add_argument('--split', choices=('val', 'test'), default='val')
    p.add_argument('--train-only', action='store_true')
    p.add_argument('--eval-only', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--force', action='store_true')
    args = p.parse_args()
    if args.train_only and args.eval_only:
        p.error('Choose at most one of --train-only and --eval-only')
    gpus = [int(value) for value in args.gpus.split(',')]
    if not gpus:
        p.error('Provide at least one GPU')
    root = HERE / 'results' / 'ablation' / args.profile
    train_root = root / 'train'
    dataset = 'RoadScene' if args.profile == 'roadscene' else 'OSDataset'
    if not args.eval_only:
        jobs = []
        for i, variant in enumerate(TRAIN[args.profile]):
            ckpt = train_root / dataset / variant / 'latest.pt'
            if ckpt.exists() and not args.force:
                print('REUSE', ckpt)
                continue
            parts = [sys.executable, RUNNER, 'train', '--profile', args.profile,
                     '--variant', variant, '--gpu', gpus[i % len(gpus)],
                     '--epochs', args.epochs, '--output-root', train_root]
            if args.max_steps:
                parts += ['--max-steps', args.max_steps]
            jobs.append((parts, root / 'logs' / f'train-{variant}.log'))
        if args.dry_run:
            for parts, log in jobs: command(parts, log, True)
        else:
            with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
                futures = {pool.submit(command, parts, log, False): log for parts, log in jobs}
                for future in as_completed(futures):
                    future.result()
                    print('TRAINED', futures[future])
    if args.train_only:
        return
    jobs = []
    for i, variant in enumerate(EVAL[args.profile]):
        trained = REUSE[args.profile].get(variant, variant)
        ckpt = train_root / dataset / trained / 'latest.pt'
        if not args.dry_run and not ckpt.exists():
            raise FileNotFoundError(ckpt)
        parts = [sys.executable, RUNNER, 'infer', '--profile', args.profile,
                 '--variant', variant, '--split', args.split,
                 '--gpu', gpus[i % len(gpus)], '--checkpoint', ckpt,
                 '--output-root', root / args.split / variant]
        jobs.append((parts, root / 'logs' / f'infer-{args.split}-{variant}.log'))
    if args.dry_run:
        for parts, log in jobs: command(parts, log, True)
        return
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures = {pool.submit(command, parts, log, False): log for parts, log in jobs}
        for future in as_completed(futures):
            future.result()
            print('EVALUATED', futures[future])
    records=[]
    for variant in EVAL[args.profile]:
        path=root/args.split/variant/'final'/dataset/'selected'/'metrics12.json'
        value=json.loads(path.read_text())
        records.append((variant,value))
    source = records[0][1]['source_fingerprint']
    assert all(x['source_fingerprint']==source for _,x in records)
    output=root/f'{args.split}_summary.csv'
    metrics=list(records[0][1]['mean'])
    with output.open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['dataset','split','variant','pairs','source_fingerprint',*metrics])
        for variant,value in records:
            writer.writerow([dataset,args.split,variant,value['pairs'],source,
                             *[value['mean'][metric] for metric in metrics]])
    (root/'ablation_config.json').write_text(json.dumps(vars(args),indent=2)+chr(10))
    print('SUMMARY',output)


if __name__ == '__main__':
    main()
