"""Native SVOR head adaptation and mergeable train-only low-rank adapters."""
import math
import torch
from torch import nn
from .curvature import Anyflow2CurvatureHead


class NativeCurvatureHead(nn.Module):
    def __init__(self, old_head, num_basis, shift, num_train_timesteps=1000):
        super().__init__()
        self.norm = old_head.norm
        self.modulation = old_head.modulation
        self.curvature = Anyflow2CurvatureHead(old_head.head, num_basis, shift, num_train_timesteps)

    def forward(self, x, e, t, r, query_t=None, query_r=None):
        bias, scale = (self.modulation + e.unsqueeze(1)).chunk(2, dim=1)
        x = self.norm(x) * (1 + scale) + bias
        if (query_t is None) != (query_r is None):
            raise ValueError("Both query endpoints are required")
        return self.curvature(x, t[:, None], r[:, None],
                              None if query_t is None else query_t[:, None, :],
                              None if query_r is None else query_r[:, None, :])


class TrainLoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.a = nn.Linear(base.in_features, rank, bias=False, dtype=torch.float32)
        self.b = nn.Linear(rank, base.out_features, bias=False, dtype=torch.float32)
        nn.init.kaiming_uniform_(self.a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.b.weight)
        self.scale = alpha / rank

    def forward(self, x):
        # CUDA autocast keeps the low-rank GEMMs in BF16; weights/Adam states stay FP32.
        # BF16 -> FP32 -> BF16 on every adapter copies whole video activations.
        direct = (getattr(self, "fast_path", False) and x.is_cuda and
                  torch.is_autocast_enabled() and x.dtype == torch.get_autocast_dtype("cuda"))
        return self.base(x) + self.b(self.a(x if direct else x.float())).to(x.dtype) * self.scale

    @torch.no_grad()
    def merged_weight(self):
        return (self.base.weight.float() + self.scale * (self.b.weight @ self.a.weight)).to(self.base.weight.dtype)


def install_head(model, num_basis, shift):
    model.head = NativeCurvatureHead(model.head, num_basis, shift)
    return model


def enable_training(model, rank=64, alpha=64, full=False):
    model.requires_grad_(False)
    if full:
        model.requires_grad_(True)
        model.float()
    else:
        # Match actual VideoX-Fun names, including VACE control attention/FFN.
        names = [(n, m) for n, m in model.named_modules()
                 if isinstance(m, nn.Linear) and n.startswith(("blocks.", "vace_blocks."))
                 and any(k in n for k in ("self_attn", "cross_attn", "ffn"))]
        if not names:
            raise RuntimeError("No adapter targets found")
        for name, module in names:
            parent, key = name.rsplit(".", 1)
            setattr(model.get_submodule(parent), key, TrainLoRALinear(module, rank, alpha))
        model.head.curvature.basis_proj.float().requires_grad_(True)
    model.gradient_checkpointing = True
    return model


@torch.no_grad()
def merged_state_dict(model):
    def cpu(v):
        return v.detach().to(device="cpu",dtype=torch.bfloat16 if v.is_floating_point() else v.dtype).contiguous()
    adapters={n:m for n,m in model.named_modules() if isinstance(m,TrainLoRALinear)}
    state={}
    for name,v in model.state_dict().items():
        if not any(name.startswith(prefix+".") for prefix in adapters):
            state[name]=cpu(v)
    # Transfer each merged tensor immediately, rather than holding another GPU model.
    for name,mod in adapters.items():
        state[name+".weight"]=cpu(mod.merged_weight())
        if mod.base.bias is not None:
            state[name+".bias"]=cpu(mod.base.bias)
    return state


def share_frozen_parameters(model, teacher):
    """Tie only frozen parameters of models built from the same checkpoint.

    Module instances, training flags, checkpoint closures, LoRAs and curvature
    projections remain local to each role. Call before moving adapters to CUDA.
    """
    source = dict(teacher.named_parameters())
    for name, param in list(model.named_parameters()):
        if param.requires_grad:
            continue
        original = name.replace(".base.", ".")
        ref = source.get(original)
        if ref is None or ref.requires_grad or ref.shape != param.shape or ref.dtype != param.dtype:
            raise ValueError(f"Incompatible frozen parameter: {name}")
        parent, key = name.rsplit(".", 1) if "." in name else ("", name)
        setattr(model.get_submodule(parent), key, ref)
    return model
