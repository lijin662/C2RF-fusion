"""Optional fusion-stage EMA; buffers copied, floating parameters averaged."""
import torch


class ModelEMA:
    def __init__(self, model, decay):
        if not 0 < decay < 1:
            raise ValueError('EMA decay must be between 0 and 1.')
        self.decay = decay
        self.updates = 0
        self.state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        self.parameter_names = set(dict(model.named_parameters()))

    @torch.no_grad()
    def update(self, model):
        for key, value in model.state_dict().items():
            if key in self.parameter_names and value.is_floating_point():
                self.state[key].lerp_(value.detach(), 1 - self.decay)
            else:
                self.state[key].copy_(value)
        self.updates += 1

    def restore(self, state, updates):
        if state.keys() != self.state.keys() or updates < 1:
            raise ValueError('Invalid EMA checkpoint.')
        for key, value in state.items():
            self.state[key].copy_(value)
        self.updates = updates
