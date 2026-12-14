"""Optional rank-zero EMA of trainable student parameters."""
from contextlib import contextmanager

import torch


class TrainableEMA:
    def __init__(self, model, decay, state=None):
        if not 0 < decay < 1:
            raise ValueError("EMA decay must be between zero and one")
        self.decay = decay
        self.params = {n: p for n, p in model.named_parameters() if p.requires_grad}
        if state is None:
            self.shadow = {n: p.detach().clone() for n, p in self.params.items()}
        else:
            if state.keys() != self.params.keys() or any(
                state[n].shape != p.shape for n, p in self.params.items()
            ):
                raise ValueError("EMA parameters differ from checkpoint")
            self.shadow = {n: state[n].to(p) for n, p in self.params.items()}

    @torch.no_grad()
    def update(self):
        for name, param in self.params.items():
            self.shadow[name].lerp_(param, 1 - self.decay)

    @contextmanager
    def apply(self):
        # Swap storage only during synchronous rank-zero export, never during DDP forward.
        original = {n: p.data for n, p in self.params.items()}
        try:
            for name, param in self.params.items():
                param.data = self.shadow[name]
            yield
        finally:
            for name, param in self.params.items():
                param.data = original[name]
