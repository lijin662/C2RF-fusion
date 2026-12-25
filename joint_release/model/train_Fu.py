"""Reconstruction pretraining followed by fusion training on aligned pairs."""
import csv
import json
import os
import random
import platform
import time
from contextlib import nullcontext
from pathlib import Path

import kornia
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from dataset import Fusion_Data
from modules.losses import Fusionloss, cc
from modules.improvements.reliability_loss import ReliabilityFusionLoss
from modules.improvements.multiscale_loss import MultiscaleFusionLoss
from modules.improvements.ema import ModelEMA
from options import TrainOptions
from utils.device import resolve_device
from utils.fusion import FusionModel, load_checkpoint, seed_everything


def main(opts):
    if not 0 <= opts.warmup_epochs < opts.n_ep_Fu:
        raise ValueError('Require 0 < --warmup_epochs < --n_ep_Fu so both stages run.')
    if opts.batch_size < 2 or opts.crop_size < 32 or opts.max_steps < 0:
        raise ValueError('Require batch_size >= 2 (AFF global BatchNorm), crop_size >= 32 and max_steps >= 0.')
    if opts.display_freq < 1 or opts.model_save_freq < 1:
        raise ValueError('display_freq and model_save_freq must be positive.')
    if opts.balance_weight < 0:
        raise ValueError('--balance_weight must be non-negative.')
    if opts.multiscale_weight < 0 or not 0 <= opts.ema_decay < 1:
        raise ValueError('Require multiscale_weight >= 0 and 0 <= ema_decay < 1.')
    if opts.use_ema:
        raise ValueError('--use_ema is for inference, not training.')
    seed_everything(opts.seed)
    device = resolve_device(opts.device, opts.gpu)
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    use_bf16 = opts.precision == 'bf16'
    if use_bf16 and (device.type != 'cuda' or torch.cuda.get_device_capability(device)[0] < 8
                     or not torch.cuda.is_bf16_supported()):
        raise ValueError('--precision bf16 requires a CUDA GPU with native BF16 support.')
    destination = Path(opts.output_dir) / opts.dataset / opts.experiment
    if (destination / 'latest.pt').exists() and not opts.resume:
        raise FileExistsError('Use --resume or a new --experiment: %s' % destination)
    destination.mkdir(parents=True, exist_ok=True)
    data = Fusion_Data(opts)
    sampler = None
    if os.getenv('RASC_JOINT_TRAIN') == '1':
        from copy import copy
        from torch.utils.data import ConcatDataset, WeightedRandomSampler
        road_opts = copy(opts)
        road_opts.dataset = 'RoadScene'
        road_opts.rmsc = 'off'
        road = Fusion_Data(road_opts)
        optical_sar_count, road_count = len(data), len(road)
        if min(optical_sar_count, road_count) == 0:
            raise ValueError('Both domains must provide training pairs')
        road_fraction = float(os.getenv('RASC_ROAD_FRACTION', '0.25'))
        if not 0 < road_fraction < 1:
            raise ValueError('RoadScene fraction must be between 0 and 1')
        weights = [((1 - road_fraction) / optical_sar_count)] * optical_sar_count
        weights += [(road_fraction / road_count)] * road_count
        sampler = WeightedRandomSampler(weights, optical_sar_count, replacement=True,
                                        generator=torch.Generator().manual_seed(opts.seed))
        data = ConcatDataset([data, road])
        print(f'JOINT_MIX OSDataset={optical_sar_count} RoadScene={road_count} '
              f'road_sampling_fraction={road_fraction} samples_per_epoch={optical_sar_count}', flush=True)
    if len(data) < opts.batch_size:
        raise ValueError('Need at least batch_size paired training images.')
    loader = DataLoader(data, batch_size=opts.batch_size, shuffle=sampler is None, sampler=sampler,
                        num_workers=opts.nThreads, pin_memory=device.type == 'cuda', drop_last=True)
    model = FusionModel(opts.fusion_type, opts.interaction_type).to(device)
    if not opts.resume and not opts.random_init:
        if not opts.fusion_checkpoint:
            raise ValueError('Set --fusion_checkpoint for initialization or --random_init for training from scratch')
        model.load_state_dict(load_checkpoint(opts.fusion_checkpoint, device)['model'])
    optimizer_cls = torch.optim.AdamW if opts.optimizer == 'adamw' else torch.optim.Adam
    weight_decay = opts.weight_decay if opts.optimizer == 'adamw' else 0.0
    optimizers = {key: optimizer_cls(module.parameters(), lr=opts.lr, weight_decay=weight_decay)
                  for key, module in [('encoder', model.encoder), ('decoder', model.decoder), ('fusion', model.fusion)]}
    schedulers = {}
    for key, optimizer in optimizers.items():
        length = opts.warmup_epochs if key != 'fusion' else opts.n_ep_Fu - opts.warmup_epochs
        milestones = sorted(set([max(1, length // 3), max(1, 2 * length // 3)]))
        schedulers[key] = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones, gamma=0.2 if key != 'fusion' else 0.9)
    start_epoch = 0
    ema = None
    if opts.resume:
        saved = load_checkpoint(opts.resume, device)
        if saved['options'].get('precision', 'fp32') != opts.precision:
            raise ValueError('Resume requires the same --precision as the checkpoint.')
        for key, default in [('fusion_type', 'baseline'), ('loss_type', 'baseline'), ('balance_weight', 0.01),
                             ('multiscale_weight', 1.), ('ema_decay', 0.), ('interaction_type', 'baseline')]:
            if saved['options'].get(key, default) != getattr(opts, key):
                raise ValueError('Resume requires the same --%s as the checkpoint.' % key)
        for key in ['dataset', 'warmup_epochs', 'n_ep_Fu', 'crop_size', 'lr', 'batch_size', 'seed']:
            if saved['options'][key] != getattr(opts, key):
                raise ValueError('Resume requires original --%s=%s' % (key, saved['options'][key]))
        model.load_state_dict(saved['model'])
        for key in optimizers:
            optimizers[key].load_state_dict(saved['optimizers'][key])
            schedulers[key].load_state_dict(saved['schedulers'][key])
        start_epoch = saved['epoch']
        rng = saved['rng']
        torch.set_rng_state(rng['torch'].cpu())
        random.setstate(rng['python'])
        np.random.set_state(('MT19937', np.array(rng['numpy_keys'], dtype=np.uint32),
                             rng['numpy_pos'], rng['numpy_gauss'], rng['numpy_cached']))
        if device.type == 'cuda' and 'cuda' in rng:
            torch.cuda.set_rng_state_all([state.cpu() for state in rng['cuda']])
        if opts.ema_decay and saved['stage'] == 'fusion':
            ema = ModelEMA(model, opts.ema_decay)
            ema.restore(saved['ema_model'], saved['ema_updates'])
    (destination / 'config.json').write_text(json.dumps(vars(opts), indent=2) + '\n')
    environment = {'python': platform.python_version(), 'torch': str(torch.__version__),
                   'kornia': kornia.__version__, 'cuda_runtime': torch.version.cuda,
                   'device': str(device), 'precision': opts.precision}
    if device.type == 'cuda':
        environment.update({'gpu': torch.cuda.get_device_name(device),
                            'capability': list(torch.cuda.get_device_capability(device)),
                            'cudnn': torch.backends.cudnn.version()})
    (destination / 'environment.json').write_text(json.dumps(environment, indent=2) + '\n')
    reconstruction_ssim = kornia.losses.SSIMLoss(11, reduction='mean').to(device)
    criteria = {'baseline': lambda: Fusionloss(),
                'reliability': lambda: ReliabilityFusionLoss(opts.dataset),
                'multiscale': lambda: MultiscaleFusionLoss(opts.dataset, opts.multiscale_weight)}
    fusion_loss = criteria[opts.loss_type]().to(device)
    fusion_loss.flood_mode = opts.flood_mode
    fusion_loss.structure_weight = opts.structure_weight
    fusion_loss.mi_weight = opts.mi_weight
    fusion_loss.contrast_weight = opts.contrast_weight
    fusion_loss.detail_weight = opts.detail_weight
    if not 0 <= opts.reliability_floor <= 1 or opts.gradient_weight < 0:
        raise ValueError('Invalid edge loss parameters')
    if hasattr(fusion_loss, 'floor'):
        fusion_loss.floor = opts.reliability_floor
        fusion_loss.gradient_weight = opts.gradient_weight
    mse, l1 = nn.MSELoss(), nn.L1Loss()
    print('Device: %s | dataset: %s | pairs: %d | output: %s' %
          (device, opts.dataset, len(data), destination), flush=True)
    print('Fusion: %s | loss: %s | parameters: %d' %
          (opts.fusion_type, opts.loss_type, sum(p.numel() for p in model.parameters())), flush=True)
    print('Interaction: %s | EMA decay: %s' % (opts.interaction_type, opts.ema_decay), flush=True)

    for epoch in range(start_epoch, opts.n_ep_Fu):
        started = time.perf_counter()
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        stage = 'reconstruction' if epoch < opts.warmup_epochs else 'fusion'
        model.train()
        if stage == 'fusion':
            model.freeze_autoencoder()
            if opts.ema_decay and ema is None:
                ema = ModelEMA(model, opts.ema_decay)
        active = ['encoder', 'decoder'] if stage == 'reconstruction' else ['fusion']
        total, count = 0., 0
        route_totals = {}
        for step, (ir, vi, _, _, _) in enumerate(loader):
            if opts.benchmark_batches and step == 3:
                torch.cuda.synchronize(device)
                bench_started = time.perf_counter()
            if opts.benchmark_batches and step == opts.benchmark_batches:
                torch.cuda.synchronize(device)
                seconds = time.perf_counter() - bench_started
                print('BENCHMARK_JSON ' + json.dumps({'images_per_second': (step-3)*opts.batch_size/seconds, 'peak_gib': torch.cuda.max_memory_allocated(device)/2**30, 'batch': opts.batch_size, 'precision': opts.precision}), flush=True)
                return
            ir = ir.squeeze(1).to(device, non_blocking=device.type == 'cuda')
            vi = vi.squeeze(1).to(device, non_blocking=device.type == 'cuda')
            for optimizer in optimizers.values():
                optimizer.zero_grad(set_to_none=True)
            if stage == 'reconstruction':
                with torch.autocast('cuda', dtype=torch.bfloat16) if use_bf16 else nullcontext():
                    _, i2, ib, id_, _, v2, vb, vd = model.encoder(ir, vi)
                    recon_ir, recon_vi = model.decoder(ib, id_, i2), model.decoder(vb, vd, v2)
                recon_ir, recon_vi = recon_ir.float(), recon_vi.float()
                ib, id_, vb, vd = ib.float(), id_.float(), vb.float(), vd.float()
                decomposition = cc(vd, id_) - cc(vb, ib) + torch.tanh(l1(ib, vb))
                loss = 5 * (5 * reconstruction_ssim(vi, recon_vi) + mse(vi, recon_vi))
                loss = loss + 5 * (5 * reconstruction_ssim(ir, recon_ir) + mse(ir, recon_ir))
                for source, reconstructed in [(vi, recon_vi), (ir, recon_ir)]:
                    loss = loss + 10 * l1(kornia.filters.spatial_gradient(source),
                                         kornia.filters.spatial_gradient(reconstructed))
                loss = loss + 0.01 * decomposition
            else:
                with torch.autocast('cuda', dtype=torch.bfloat16) if use_bf16 else nullcontext():
                    fused = model(ir, vi)
                loss, _, _, _ = fusion_loss(vi, ir, fused.float())
                routing = model.routing_module()
                if routing is not None:
                    balance = routing.balance_loss
                    if opts.fusion_type in {'moe', 'moe_freq'}:
                        loss = loss + opts.balance_weight * balance
                    statistics = routing.statistics()
                    statistics['balance_loss'] = balance.detach().item()
                    for key, value in statistics.items():
                        route_totals[key] = route_totals.get(key, 0.) + value
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite loss at epoch %d, batch %d' % (epoch + 1, step + 1))
            loss.backward()
            if stage == 'reconstruction':
                nn.utils.clip_grad_norm_(model.encoder.parameters(), 0.01)
                nn.utils.clip_grad_norm_(model.decoder.parameters(), 0.01)
            for key in active:
                optimizers[key].step()
            if stage == 'fusion' and ema is not None:
                ema.update(model)
            total += loss.item()
            count += 1
            if step == 0 or (step + 1) % opts.display_freq == 0:
                print('Epoch %d/%d | %s | batch %d/%d | loss %.6f' %
                      (epoch + 1, opts.n_ep_Fu, stage, step + 1, len(loader), loss.item()), flush=True)
            if opts.max_steps and count >= opts.max_steps:
                break
        for key in active:
            schedulers[key].step()
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        peak_gib = torch.cuda.max_memory_allocated(device) / 1024 ** 3 if device.type == 'cuda' else 0.
        print('Epoch %d completed | %.1fs | peak allocated GPU memory %.2f GiB' %
              (epoch + 1, elapsed, peak_gib), flush=True)
        np_state = np.random.get_state()
        rng = {'torch': torch.get_rng_state(), 'python': random.getstate(),
               'numpy_keys': np_state[1].tolist(), 'numpy_pos': np_state[2],
               'numpy_gauss': np_state[3], 'numpy_cached': np_state[4]}
        if device.type == 'cuda':
            rng['cuda'] = torch.cuda.get_rng_state_all()
        checkpoint = {'epoch': epoch + 1, 'stage': stage, 'options': vars(opts),
                      'model': model.state_dict(), 'rng': rng,
                      'optimizers': {k: v.state_dict() for k, v in optimizers.items()},
                      'schedulers': {k: v.state_dict() for k, v in schedulers.items()}}
        if ema is not None:
            checkpoint.update({'ema_model': ema.state, 'ema_updates': ema.updates})
        temporary = destination / 'latest.tmp'
        if os.getenv('RASC_JOINT_TRAIN') == '1':
            checkpoint['joint_datasets'] = ['OSDataset', 'RoadScene']
        torch.save(checkpoint, temporary)
        temporary.replace(destination / 'latest.pt')
        if (epoch + 1) % opts.model_save_freq == 0 or epoch + 1 == opts.n_ep_Fu:
            torch.save(checkpoint, destination / ('epoch_%04d.pt' % (epoch + 1)))
        if stage == 'fusion':
            for name, module in [('Encoder', model.encoder), ('Decoder', model.decoder), ('Fusion_layer', model.fusion)]:
                torch.save(module.state_dict(), destination / (name + '.pth'))
        logfile = destination / 'loss.csv'
        empty = not logfile.exists()
        with logfile.open('a', newline='') as handle:
            writer = csv.writer(handle)
            if empty:
                writer.writerow(['epoch', 'stage', 'loss', 'batches'])
            writer.writerow([epoch + 1, stage, total / count, count])
        performance = destination / 'performance.csv'
        empty = not performance.exists()
        with performance.open('a', newline='') as handle:
            writer = csv.writer(handle)
            if empty:
                writer.writerow(['epoch', 'seconds', 'peak_allocated_gpu_gib'])
            writer.writerow([epoch + 1, elapsed, peak_gib])
        if route_totals:
            route_means = {key: value / count for key, value in route_totals.items()}
            routefile = destination / 'routing.csv'
            empty = not routefile.exists()
            with routefile.open('a', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=['epoch', *route_means])
                if empty:
                    writer.writeheader()
                writer.writerow({'epoch': epoch + 1, **route_means})
            print('Expert routing: %s' % json.dumps(route_means), flush=True)
        if opts.stop_after_epoch and epoch + 1 >= opts.stop_after_epoch:
            break
    print('Training finished: %s' % (destination / 'latest.pt'), flush=True)


if __name__ == '__main__':
    main(TrainOptions().parse())
