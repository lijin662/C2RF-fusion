"""Shared fusion model and reproducibility utilities."""
import os
import random
import numpy as np
import torch
from torch import nn
from modules.FusionNet import AE_Encoder, AE_Decoder, Fusion_layer
from modules.improvements.shared_detail_residual import SharedDetailResidual
from modules.improvements.multiscale_detail_residual import MultiscaleDetailResidual
from modules.improvements.detail_budget_residual import DetailBudgetResidual
from modules.improvements.contrast_detail_residual import ContrastDetailResidual
from modules.improvements.stage_refinement import EncoderDetailRefinement, DecoderScaleRefinement
from modules.improvements.context_calibrated_residual import ContextCalibratedResidual


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class FusionModel(nn.Module):
    def __init__(self, fusion_type='baseline', interaction_type='baseline'):
        super().__init__()
        self.encoder = AE_Encoder()
        self.decoder = AE_Decoder()
        self.fusion = Fusion_layer(fusion_type=fusion_type, interaction_type=interaction_type)
        detail_mode = os.environ.get("RASC_SHARED_RESIDUAL")
        if detail_mode == "1":
            self.fusion.shared_detail = SharedDetailResidual()
        elif detail_mode == "2":
            self.fusion.shared_detail = MultiscaleDetailResidual()
        elif detail_mode == "3":
            self.fusion.shared_detail = DetailBudgetResidual()
        elif detail_mode == "4":
            self.fusion.shared_detail = ContrastDetailResidual()
        # The native fusion-stage optimizer owns both refinements. Their call sites
        # are the encoder output and the decoder output, respectively.
        if os.getenv('RASC_CCR') == '1':
            self.fusion.ccr = ContextCalibratedResidual()
        stage_mode = os.getenv('RASC_STAGE_REFINEMENT', '')
        if stage_mode in ('encoder', 'both'):
            self.fusion.encoder_refinement = EncoderDetailRefinement()
        if stage_mode in ('decoder', 'both'):
            self.fusion.decoder_refinement = DecoderScaleRefinement()


    def routing_module(self):
        layer = self.fusion.conv1_ir_vi_D
        return layer if hasattr(layer, 'last_routes') else None

    def forward(self, ir, vi):
        _, i2, ib, id_, _, v2, vb, vd = self.encoder(ir, vi)
        encoder_refinement = getattr(self.fusion, 'encoder_refinement', None)
        if encoder_refinement is not None:
            id_, vd = encoder_refinement(id_), encoder_refinement(vd)
        base, detail, cross = self.fusion(ib, vb, id_, vd, i2, v2)
        adapter = getattr(self.fusion, 'shared_detail', None)
        if adapter is not None:
            detail = adapter(detail, id_, vd)
        ccr = getattr(self.fusion, 'ccr', None)
        if ccr is not None:
            detail = ccr(detail)
        decoded = self.decoder(base, detail, cross)
        decoder_refinement = getattr(self.fusion, 'decoder_refinement', None)
        return decoded if decoder_refinement is None else decoder_refinement(decoded)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        adapter = getattr(self.fusion, 'shared_detail', None)
        if adapter is not None and 'fusion.shared_detail.gain' not in state_dict:
            state_dict = state_dict.copy()
            for name, value in adapter.state_dict().items():
                state_dict[f'fusion.shared_detail.{name}'] = torch.zeros_like(value)
        for name in ('encoder_refinement', 'decoder_refinement', 'ccr'):
            module = getattr(self.fusion, name, None)
            prefix = f'fusion.{name}.'
            if module is not None and not any(key.startswith(prefix) for key in state_dict):
                state_dict = state_dict.copy()
                for key, value in module.state_dict().items():
                    state_dict[prefix + key] = torch.zeros_like(value)
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def freeze_autoencoder(self):
        self.encoder.eval().requires_grad_(False)
        self.decoder.eval().requires_grad_(False)
        if os.getenv('RASC_FREEZE_BACKBONE') == '1':
            self.fusion.eval().requires_grad_(False)
            for name in ('shared_detail', 'encoder_refinement', 'decoder_refinement', 'ccr'):
                module = getattr(self.fusion, name, None)
                if module is not None:
                    module.train().requires_grad_(True)


def load_checkpoint(path, device='cpu'):
    return torch.load(path, map_location=device, weights_only=True)
