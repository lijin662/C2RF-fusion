"""Options shared by the two-dataset fusion workflow."""
import argparse


class TrainOptions:
    def __init__(self):
        self.parser = argparse.ArgumentParser()
        add = self.parser.add_argument
        add('--dataset', default='RoadScene', choices=['RoadScene', 'OSDataset', 'OSDataset512'])
        add('--train_dataroot', default='./dataset/train')
        add('--test_dataroot', default='./dataset/test')
        add('--vis_dir', default=None, help='visible/optical image subdirectory')
        add('--ir_dir', default=None, help='infrared/SAR image subdirectory')
        add('--rmsc', choices=['on', 'off'], default='on', help='OS optical/SAR tensor calibration')
        add('--phase', default='train', choices=['train', 'test'])
        add('--batch_size', type=int, default=2)
        add('--nThreads', type=int, default=4)
        add('--crop_size', type=int, default=256)
        add('--n_ep_Fu', type=int, default=150)
        add('--warmup_epochs', type=int, default=50)
        add('--lr', type=float, default=1e-4)
        add('--optimizer', choices=['adam', 'adamw'], default='adam')
        add('--weight_decay', type=float, default=1e-4)
        add('--seed', type=int, default=42)
        add('--max_steps', type=int, default=0, help='batches per epoch; 0 means all')
        add('--display_freq', type=int, default=50)
        add('--model_save_freq', type=int, default=50)
        add('--resume', default=None)
        add('--random_init', action='store_true', help='skip RoadScene checkpoint initialization')
        add('--gpu', type=int, default=0)
        add('--device', default='auto', choices=['auto', 'cpu', 'cuda', 'mps'])
        add('--stop_after_epoch', type=int, default=0)
        add('--benchmark_batches', type=int, default=0)
        add('--flood_mode', choices=['none','fixed','adaptive'], default='none')
        add('--structure_weight', type=float, default=5.0)
        add('--mi_weight', type=float, default=0.0)
        add('--contrast_weight', type=float, default=2.0)
        add('--detail_weight', type=float, default=1.0)
        add('--precision', default='fp32', choices=['fp32', 'bf16'],
            help='bf16 uses CUDA autocast for model forwards; losses remain float32')
        add('--checkpoint_dir', default='./checkpoint', help='directory of per-dataset fusion component weights')
        add('--fusion_checkpoint', default=None)
        add('--output_dir', default='./result')
        add('--experiment', default='baseline')
        add('--fusion_type', choices=['baseline', 'mean', 'moe', 'moe_freq'], default='baseline',
            help='original AFF, fixed-average experts, or learned spatial experts')
        add('--loss_type', choices=['baseline', 'reliability', 'multiscale'], default='baseline')
        add('--multiscale_weight', type=float, default=1.)
        add('--interaction_type', choices=['baseline', 'complementary'], default='baseline')
        add('--ema_decay', type=float, default=0., help='0 disables fusion-stage EMA; e.g. 0.999 enables it')
        add('--use_ema', action='store_true', help='inference only: explicitly choose saved EMA weights')
        add('--reliability_floor', type=float, default=0.5)
        add('--gradient_weight', type=float, default=10.0)
        add('--balance_weight', type=float, default=0.01, help='soft expert usage penalty for moe only')
        add('--save_routes', action='store_true', help='save expert weight maps during fusion inference')
        add('--fused_dir', default=None)

    def parse(self):
        return self.parser.parse_args()
