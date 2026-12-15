"""Token routing helpers. All index lists refer to the original T,H,W grid."""
import math

import torch
import torch.nn.functional as F


def video_maps(mask, video, margin, motion):
    from .hetcache import protected_tokens

    protected = protected_tokens(mask, margin)
    spatial = F.max_pool3d(mask.float(), (1, 16, 16))[0, 0]
    frames, h, w = spatial.shape
    roi = torch.cat((spatial[:1], spatial[1:].reshape(-1, 4, h, w).amax(1))) > 0
    risk = torch.zeros_like(roi, dtype=torch.float32)
    # Pair eligibility for H6, independent of the H5 routing score.
    static = torch.zeros_like(risk)
    if video is not None:
        if video.shape != (1, 3, frames, h*16, w*16):
            raise ValueError("Expected aligned [1,3,F,H,W] video")
        # Downsample before differencing to keep CPU memory bounded.
        rgb = F.avg_pool3d(video.float(), (1, 4, 4))[0].transpose(0, 1)
        valid = F.max_pool3d(mask.float(), (1, 4, 4))[0, 0] == 0
        if frames > 1:
            visible = valid[1:] & valid[:-1]
            diff = (rgb[1:] - rgb[:-1]).abs().mean(1) * .5
            count = F.avg_pool2d(visible.float(), 4)
            delta = F.avg_pool2d(diff * visible, 4) / count.clamp_min(1/16)
            delta = delta.masked_fill(count == 0, 1)
            static[1:] = delta.reshape(-1, 4, h, w).amax(1)
            if motion:
                # Pixel-level variation captures motion within a single 16px patch.
                m = mask[0, 0].float()
                variation = F.avg_pool2d((m[1:] - m[:-1]).abs(), 16)
                change = variation.reshape(-1, 4, h, w).mean(1)
                occupancy = F.avg_pool2d(m[1:], 16).reshape(-1, 4, h, w).mean(1)
                risk[1:] = change + occupancy * (1 - occupancy)
                radius = margin + 2
                risk = F.max_pool3d(risk[None, None], (3, 2*radius+1, 2*radius+1),
                                    1, (1, radius, radius))[0, 0] + static
    return roi.flatten(), protected, risk.flatten(), static.flatten(), h*w


def semantic_scores(q, k, roi, probes):
    """Sample ROI queries and heads, using post-RoPE keys. Never build an N x N map."""
    ids = roi.nonzero().flatten()
    if not ids.numel():
        return q.new_zeros(q.size(1), dtype=torch.float32)
    ids = ids[::math.ceil(ids.numel() / probes)]
    stride = max(1, q.size(2) // 2)
    q = q[:, :, ::stride].index_select(1, ids).transpose(1, 2).float()
    k = k[:, :, ::stride].transpose(1, 2).float()
    logits = q @ k.transpose(-1, -2) / math.sqrt(q.size(-1))
    return logits.softmax(-1).mean((1, 2)).amax(0)


def cluster(features, groups):
    """Three deterministic spherical k-means iterations on sampled channels."""
    z = F.normalize(features.float(), dim=-1)
    groups = min(groups, len(z))
    centers = z[torch.arange(groups, device=z.device) * len(z) // groups]
    for _ in range(3):
        labels = (z @ centers.T).argmax(1)
        sums = torch.zeros_like(centers).index_add_(0, labels, z)
        centers = F.normalize(sums, dim=-1)
    return labels


def choose(bg, score, labels, keep):
    """Fixed total budget, with proportional within-cluster rank if clustered."""
    budget = math.ceil(len(bg) * keep)
    if labels is None:
        return bg[score.topk(budget).indices]
    order = score.argsort(descending=True, stable=True)
    order = order[labels[order].argsort(stable=True)]
    sizes = torch.bincount(labels, minlength=1)
    starts = sizes.cumsum(0) - sizes
    rank = torch.arange(len(bg), device=bg.device) - starts[labels[order]]
    quantile = (rank + .5) / sizes[labels[order]]
    return bg[order[quantile.argsort(stable=True)[:budget]]]


def merge_pairs(q, k, v, candidates, plane, similarity, compensate):
    """Pair (T1,T2), (T3,T4), ... at fixed spatial positions after dense RoPE."""
    if not candidates.numel():
        return q, k, v
    # Conservative CFG consensus. Sample channels across all heads for the probe.
    probe = k[..., ::8].flatten(2).float()
    sim = F.cosine_similarity(probe[:, candidates], probe[:, candidates+plane], dim=-1)
    left = candidates[sim.amin(0) >= similarity]
    if not left.numel():
        return q, k, v
    right = left + plane
    retain = torch.ones(k.size(1), device=k.device, dtype=torch.bool)
    retain[right] = False
    idx = retain.nonzero().flatten()
    dst = torch.searchsorted(idx, left)

    def reduce(tensor):
        out = tensor.index_select(1, idx)
        mean = torch.lerp(tensor.index_select(1, left), tensor.index_select(1, right), .5)
        return out.index_copy_(1, dst, mean)

    k, v = reduce(k), reduce(v)
    if compensate:
        # Append a dot-product channel for log(2), without an attention bias matrix.
        d = q.size(-1)
        width = (d // 8 + 1) * 8
        if width > 256:
            raise ValueError("Disable mass compensation for head dimensions >=256")
        q, k, v = [F.pad(t, (0, width-d)) for t in (q, k, v)]
        q[..., :d].mul_(math.sqrt(width / d))
        q[..., d] = math.sqrt(width)
        k[:, dst, :, d] = math.log(2)
    return q, k, v
