"""Single-video, eager-mode H1–H6 ablations for the SVOR inference entry point."""
from contextlib import contextmanager, ExitStack
from dataclasses import asdict, dataclass
import hashlib
import json
import math

import torch

from .hc_tokens import choose, cluster, merge_pairs, semantic_scores, video_maps
from .hetcache import inference_cache


@dataclass(frozen=True)
class Options:
    h1: bool = False
    h2: bool = False
    h3: bool = False
    h4: bool = False
    h5: bool = False
    h6: bool = False
    layers: int = 4
    margin: int = 1
    keep: float = .4
    threshold: float = None
    selector: str = "cluster"
    clusters: int = 8
    probes: int = 16
    reuse: float = .05
    max_reuse: int = 1
    partial_limit: float = None
    motion: float = .04
    similarity: float = .95
    compensate: bool = True

    def enabled(self):
        return [f"h{i}" for i in range(1, 7) if getattr(self, f"h{i}")]

    def suffix(self):
        if not self.enabled():
            return "" if self.threshold is None else f"_hc{self.threshold}_l{self.layers}_m{self.margin}"
        key = json.dumps(asdict(self), sort_keys=True).encode()
        return "_" + "-".join(self.enabled()) + "_" + hashlib.sha256(key).hexdigest()[:10]

    def validate(self, model):
        if not 1 <= self.layers <= len(model.blocks) or self.margin < 0:
            raise ValueError("Invalid layer count or margin")
        if not 0 <= self.keep <= 1 or not -1 <= self.similarity <= 1:
            raise ValueError("Invalid background fraction or cosine threshold")
        if not 1 <= self.clusters <= 128 or not 1 <= self.probes <= 128:
            raise ValueError("Expected 1..128 clusters and probes")
        if self.selector not in ("uniform", "attention", "cluster"):
            raise ValueError("Unknown H3 selector")
        if self.max_reuse < 1 or (self.partial_limit is not None and
                                 (not self.h4 or self.partial_limit < self.reuse)):
            raise ValueError("Require max_reuse >= 1 and H4 partial limit >= reuse")
        for value in (self.reuse, self.motion, self.threshold, self.partial_limit):
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError("Thresholds must be finite and nonnegative")
        if self.threshold is not None and not (self.h1 or self.h2):
            raise ValueError("With explicit H flags the drift guard requires --h1 or --h2")
        if model.training or getattr(model, "sp_world_size", 1) != 1:
            raise ValueError("Use single-device eval mode")


def add_flags(parser):
    for i, name in enumerate(("FFN cache", "sparse self-attention queries",
                              "semantic ranking", "whole-step prediction reuse",
                              "motion-aware routing", "temporal KV pair merging"), 1):
        parser.add_argument(f"--h{i}", action="store_true", help=name)
    parser.add_argument("--hc-keep", type=float, default=.4, help="Background refresh fraction")
    parser.add_argument("--hc-selector", choices=("uniform", "attention", "cluster"), default="cluster")
    parser.add_argument("--hc-clusters", type=int, default=8)
    parser.add_argument("--hc-probes", type=int, default=16)
    parser.add_argument("--hc-reuse", type=float, default=.05, help="H4 relative latent drift limit")
    parser.add_argument("--hc-max-reuse", type=int, default=1)
    parser.add_argument("--hc-partial-limit", type=float, help="H4 force dense refresh above this drift")
    parser.add_argument("--hc-motion", type=float, default=.04, help="H6 RGB motion ceiling")
    parser.add_argument("--hc-similarity", type=float, default=.95, help="H6 minimum cosine")
    parser.add_argument("--hc-no-mass", action="store_true", help="Disable H6 log multiplicity bias")


def from_args(a):
    return Options(**{f"h{i}": getattr(a, f"h{i}") for i in range(1, 7)},
                   threshold=a.hetcache_threshold, layers=a.hetcache_layers,
                   margin=a.hetcache_margin, keep=a.hc_keep, selector=a.hc_selector,
                   clusters=a.hc_clusters, probes=a.hc_probes, reuse=a.hc_reuse,
                   max_reuse=a.hc_max_reuse, partial_limit=a.hc_partial_limit,
                   motion=a.hc_motion, similarity=a.hc_similarity, compensate=not a.hc_no_mass)


class Run:
    def __init__(self, cfg, mask, video, steps):
        self.cfg, self.steps = cfg, steps
        self.stats = dict(config=asdict(cfg), events=[], backbone_calls=0)
        self.output = self.previous = self.anchor = None
        self.active = None
        self.saved = {}
        self.distance = 0.
        self.skipped = 0
        self.semantic = None
        self.ready = False
        self.routed = False
        if cfg.h5 or cfg.h6:
            if video is None:
                raise ValueError("H5/H6 require aligned source video")
        self.roi, self.protected, self.risk, self.motion, self.plane = video_maps(
            mask, video if cfg.h5 or cfg.h6 else None, cfg.margin, cfg.h5)

    def prepare(self, device):
        for name in ("roi", "protected", "risk", "motion"):
            setattr(self, name, getattr(self, name).to(device))
        self.bg = (~self.protected).nonzero().flatten()
        self.fixed = self.protected.nonzero().flatten()
        self.stats.update(grid_tokens=self.roi.numel(), protected=self.fixed.numel(),
                          h3_diagnostic=self.cfg.h3 and not (self.cfg.h1 or self.cfg.h2),
                          h5_diagnostic=self.cfg.h5 and not (self.cfg.h1 or self.cfg.h2 or self.cfg.h6))
        if self.cfg.h5:
            self.stats["motion_score_mean"] = self.risk.mean().item()
        if self.cfg.h6:
            ids = torch.arange(self.roi.numel(), device=device)
            valid = ~self.protected & (self.motion <= self.cfg.motion)
            if self.cfg.h5:
                valid &= self.risk <= self.cfg.motion
            valid = valid.view(-1, self.plane)
            pairs = valid[1::2][:len(valid[2::2])] & valid[2::2]
            self.pairs = ids.view_as(valid)[1::2][:len(pairs)][pairs]
            self.stats["candidate_pairs"] = self.pairs.numel()
        self.ready = True

    def forward(self, dense, x, *args, **kwargs):
        if torch.is_grad_enabled():
            raise RuntimeError("H1-H6 require no_grad")
        if not self.ready:
            self.prepare(x.device)
            self.shape = x.shape
        if x.shape != self.shape or x.size(0) not in (1, 2):
            raise ValueError("Expected fixed shapes, batch 1 or batched CFG")
        i = len(self.stats["events"])
        self.event = dict(step=i+1, mode="full", kv=[])
        self.stats["events"].append(self.event)
        self.active = None
        self.routed = False
        self.force_full = False
        if self.cfg.h4 and self.steps > 2:
            probe = x[..., ::2, ::2].float().clone()
            if self.output is not None and i < self.steps-1:
                drift = (probe-self.previous).abs().flatten(1).mean(1)
                drift /= self.previous.abs().flatten(1).mean(1).clamp_min(1e-6)
                self.event["latent_drift"] = drift.amax().item()
                self.distance += self.event["latent_drift"]
                self.event["accumulated"] = self.distance
                if self.distance <= self.cfg.reuse and self.skipped < self.cfg.max_reuse:
                    self.event["mode"] = "reuse"
                    self.skipped += 1
                    self.previous = probe
                    self.anchor = self.semantic = None
                    self.saved.clear()
                    return self.output.clone()
                limit = self.cfg.partial_limit
                self.force_full = limit is not None and self.distance > limit
            self.distance = 0.
            self.skipped = 0
            self.previous = probe
            self.output = None
        self.save = i < self.steps-2
        result = dense(x, *args, **kwargs)
        self.stats["backbone_calls"] += 1
        if self.cfg.h4 and self.save and self.event["mode"] == "full":
            self.output = result.clone()
        if self.active is not None or not self.save:
            self.saved.clear()
        return result

    def route(self, x, q, k):
        cfg = self.cfg
        if x.size(1) != self.roi.numel():
            raise ValueError("Expected unpadded SVOR tokens")
        self.routed = True
        if not (cfg.h1 or cfg.h2 or cfg.h3 or cfg.h5) or not len(self.bg) or not len(self.fixed):
            return
        probe = x[:, :, ::32].float().contiguous()
        if self.anchor is not None and not self.force_full and self.event["step"] < self.steps:
            diff = (probe-self.anchor).abs().mean(-1)
            drift = (diff/self.anchor.abs().mean(-1).clamp_min(1e-6)).amax(0)
            bg = self.bg
            score = drift[bg]
            labels = None
            if cfg.h3:
                if cfg.selector == "uniform":
                    score = torch.zeros_like(score)
                else:
                    score = self.semantic
                    if cfg.selector == "cluster":
                        labels = cluster(probe[-1, bg], cfg.clusters)
            if cfg.h5:
                score = score / score.mean().clamp_min(1e-8)
                risk = self.risk[bg]
                score = score + risk / risk.mean().clamp_min(1e-8)
            if cfg.h3 and cfg.selector == "uniform" and not cfg.h5:
                n = math.ceil(len(bg)*cfg.keep)
                selected = bg[torch.arange(n, device=x.device)*len(bg)//max(1,n)]
            else:
                selected = choose(bg, score, labels, cfg.keep)
            refresh = self.protected.clone()
            refresh[selected] = True
            if cfg.threshold is not None:
                refresh |= ~(drift <= cfg.threshold)
            idx = refresh.nonzero().flatten()
            self.event["selected"] = idx.numel()
            if cfg.h5:
                self.event["selected_risk_sum"] = self.risk[refresh & ~self.protected].sum().item()
            if (cfg.h1 or cfg.h2) and idx.numel() < x.size(1):
                self.active = idx
                self.event["mode"] = "partial"
        self.anchor = probe if self.save and self.active is None else None
        self.semantic = None
        if self.anchor is not None and cfg.h3 and cfg.selector != "uniform":
            self.semantic = semantic_scores(q, k, self.roi, cfg.probes)[self.bg]

    def combine(self, key, fresh):
        if self.active is not None:
            return self.saved.pop(key).index_copy(1, self.active, fresh)
        if self.save:
            self.saved[key] = fresh
        return fresh

    def ffn(self, dense, layer, x):
        use = x if self.active is None else x.index_select(1, self.active)
        self.event["ffn_tokens"] = use.size(1)
        return self.combine(("ffn", layer), dense(use))

    def attention(self, attn, layer, x, seq_lens, grid_sizes, freqs, dtype):
        from videox_fun.models.wan_transformer3d import attention, rope_apply
        return self.compute(attn, layer, x, grid_sizes, freqs, dtype, attention, rope_apply)

    def compute(self, attn, layer, x, grid, freqs, dtype, kernel, rope):
        b, n, _ = x.shape
        shape = (b, n, attn.num_heads, attn.head_dim)
        x = x.to(dtype)
        q = attn.norm_q(attn.q(x)).view(shape)
        k = attn.norm_k(attn.k(x)).view(shape)
        v = attn.v(x).view(shape).to(dtype)
        q = rope(q, grid, freqs).to(dtype)
        k = rope(k, grid, freqs).to(dtype)
        if not self.routed:
            self.route(x, q, k)
        if self.cfg.h2 and self.active is not None:
            q = q.index_select(1, self.active)
        if self.cfg.h6:
            q, k, v = merge_pairs(q, k, v, self.pairs, self.plane,
                                  self.cfg.similarity, self.cfg.compensate)
        self.event["q_tokens"] = q.size(1)
        self.event["kv"].append(k.size(1))
        y = kernel(q=q, k=k, v=v, k_lens=None, window_size=attn.window_size)
        y = attn.o(y[..., :attn.head_dim].to(dtype).flatten(2))
        return self.combine(("attn", layer), y) if self.cfg.h2 else y


@contextmanager
def replace_forward(module, fn):
    """Preserve existing instance-level forward overrides, including on failure."""
    existed = "forward" in vars(module)
    old = module.forward
    module.forward = fn
    try:
        yield
    finally:
        if existed:
            module.forward = old
        else:
            del module.forward


@contextmanager
def ablation(model, mask, video, steps, cfg):
    if not cfg.enabled():
        with inference_cache(model, mask, steps, cfg.threshold, cfg.layers, cfg.margin) as report:
            yield report
        return
    from functools import partial

    cfg.validate(model)
    run = Run(cfg, mask, video, steps)
    first = (len(model.blocks)-cfg.layers)//2
    with ExitStack() as stack:
        stack.enter_context(replace_forward(model, partial(run.forward, model.forward)))
        for j in range(first, first+cfg.layers):
            block = model.blocks[j]
            if cfg.h1:
                stack.enter_context(replace_forward(block.ffn, partial(run.ffn, block.ffn.forward, j)))
            if cfg.h2 or cfg.h6 or (cfg.h3 and j == first):
                attn = block.self_attn
                if tuple(attn.window_size) != (-1, -1):
                    raise ValueError("H2/H3/H6 require global self-attention")
                stack.enter_context(replace_forward(attn, partial(run.attention, attn, j)))
            elif j == first and (cfg.h1 or cfg.h5):
                def before_attention(module, args):
                    run.route(args[0], None, None)
                stack.callback(block.self_attn.register_forward_pre_hook(before_attention).remove)
        yield {"hetcache": run.stats}
        if len(run.stats["events"]) != steps:
            raise RuntimeError("Expected one model call per scheduler step")
