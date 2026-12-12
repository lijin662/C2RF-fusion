import csv
import hashlib
import json
from pathlib import Path

variant = 'joint_encoder_decoder'
variants = {'Full': ('joint_ccr', 'both'), 'w/o CCR': ('joint_same_checkpoint', 'both'), 'w/o EDR': ('joint_ccr_no_edr', 'decoder'), 'w/o DSR': ('joint_ccr_no_dsr', 'encoder')}
root = Path.cwd()
rows = []
reference = {}
for label, (folder, stage) in variants.items():
    run = root / folder
    checkpoint = run / 'train' / 'OSDataset' / variant / 'joint.pt'
    with checkpoint.open('rb') as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    for dataset in ('RoadScene', 'OSDataset'):
        val = run / 'val' / variant / dataset.lower()
        meta = json.loads((val / 'joint_checkpoint.json').read_text())
        result = json.loads((val / 'final' / dataset / 'selected' / 'metrics12.json').read_text())
        assert meta['stage'] == stage and meta['sha256'] == digest
        assert Path(meta['checkpoint']).resolve() == checkpoint.resolve()
        signature = [result[key] for key in ('protocol', 'source_fingerprint', 'pairs', 'directions')]
        signature += [meta[key] for key in ('seed', 'loss_weights_profile', 'road_sampling_fraction')]
        assert reference.setdefault(dataset, signature) == signature
        scores = result['mean']
        assert len(scores) == 12
        rows.append(dict(dataset=dataset, variant=label, pairs=result['pairs'], checkpoint_sha256=digest, **scores))
path = root / 'joint_ccr' / 'ablation_val.csv'
with path.open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print('REPORT', path)
