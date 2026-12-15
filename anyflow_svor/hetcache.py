"""Opt-in, single-request SVOR FFN cache inspired by HetCache (2603.24260)."""
from contextlib import contextmanager
import math

import torch
import torch.nn.functional as F


def protected_tokens(mask, margin):
    """Match Wan's first frame + groups of four, then flatten in T,H,W order."""
    if mask.ndim != 5 or mask.shape[:2] != (1, 1):
        raise ValueError("Expected one [1,1,F,H,W] removal mask")
    frames, height, width = mask.shape[2:]
    if frames % 4 != 1 or height % 16 or width % 16 or margin < 0:
        raise ValueError("Expected F=4n+1, H/W divisible by 16 and nonnegative margin")
    spatial = F.max_pool3d(mask.float(), (1, 16, 16))
    roi = spatial[:, :, :1]
    if frames > 1:
        rest = F.max_pool3d(spatial[:, :, 1:], (4, 1, 1))
        roi = torch.cat((roi, rest), 2)
    return F.max_pool3d(roi, (3, 2*margin+1, 2*margin+1), stride=1,
                        padding=(1, margin, margin)).flatten() > 0


class _CachedFFN(torch.nn.Module):
    def __init__(self, dense, state, first):
        super().__init__()
        self.dense = dense
        self.state = state
        self.first = first
        self.cached = None

    def forward(self, x):
        if torch.is_grad_enabled() or self.training:
            raise RuntimeError("HetCache requires eval and no_grad")
        if self.first:
            self.state.select(x)
        idx = self.state.active
        if idx is None:
            y = self.dense(x)
            self.cached = y if self.state.save else None
            return y
        # No mutation of the full-step anchor. CFG rows retain their own values.
        fresh = self.dense(x.index_select(1, idx))
        return self.cached.index_copy(1, idx, fresh)


class _Plan:
    def __init__(self, protected, steps, threshold, stats):
        self.protected = protected
        self.steps = steps
        self.threshold = threshold
        self.stats = stats
        self.anchor = None
        self.shape = None

    def select(self, x):
        if x.ndim != 3 or x.shape[1] != self.protected.numel():
            raise ValueError("HetCache requires an unpadded Wan token grid")
        if self.shape is None:
            self.shape = x.shape
            self.protected = self.protected.to(x.device)
        if x.shape != self.shape:
            raise ValueError("Batch or grid changed during inference")
        i = len(self.stats["events"])
        self.active = None
        self.save = i < self.steps - 2
        # Probe 1/32 channels of the first selected modulated FFN input.
        # Compare to the last full pass, never chain approximate passes.
        probe = x[:, :, ::32].float().contiguous()
        event = {"step": i+1, "mode": "full", "tokens": x.size(1)}
        if self.anchor is not None and i < self.steps - 1:
            diff = (probe - self.anchor).abs().mean(-1)
            drift = (diff / self.anchor.abs().mean(-1).clamp_min(1e-6)).amax(0)
            refresh = self.protected | ~(drift <= self.threshold)
            idx = refresh.nonzero(as_tuple=True)[0]
            if idx.numel() < 0.9 * x.size(1):
                self.active = idx
                event.update(mode="partial", tokens=idx.numel())
        self.anchor = probe if self.active is None and self.save else None
        self.stats["events"].append(event)


@contextmanager
def inference_cache(model, mask, steps, threshold=None, layers=4, margin=1):
    """Temporarily wrap middle FFNs. Use exclusively on an idle inference model."""
    if threshold is None:
        yield {}
        return
    if not math.isfinite(threshold) or threshold < 0 or not 1 <= layers <= len(model.blocks):
        raise ValueError("Invalid HetCache threshold or layer count")
    if model.training or getattr(model, "sp_world_size", 1) != 1:
        raise ValueError("HetCache requires single-device eval")
    stats = dict(threshold=threshold, layers=layers, margin=margin, events=[])
    report = {"hetcache": stats}
    protected = protected_tokens(mask, margin)
    if steps <= 2 or not protected.any() or protected.all():
        stats["bypass"] = "short budget or empty/full protected region"
        yield report
        return
    start = (len(model.blocks) - layers) // 2
    originals = []
    try:
        for j in range(start, start+layers):
            block = model.blocks[j]
            originals.append((block, block.ffn))
            if j == start:
                plan = _Plan(protected, steps, threshold, stats)
            block.ffn = _CachedFFN(block.ffn, plan, j == start).eval()
        yield report
        if len(stats["events"]) != steps:
            raise RuntimeError("Expected one model call per denoising step")
    finally:
        for block, dense in originals:
            block.ffn = dense
