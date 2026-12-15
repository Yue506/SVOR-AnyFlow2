import argparse
import itertools
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from anyflow_svor.hc_inference import Options, Run, ablation, add_flags, from_args
from anyflow_svor.hc_tokens import choose, merge_pairs, video_maps


def kernel(q, k, v, **kwargs):
    return F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)


def rope(x, grid, freqs):
    return x


def cpu_attention(run, attn, layer, x, seq_lens, grid, freqs, dtype):
    return run.compute(attn, layer, x, grid, freqs, dtype, kernel, rope)


class TinyAttention(nn.Module):
    window_size = (-1, -1)
    num_heads = 2
    head_dim = 8

    def __init__(self):
        super().__init__()
        self.q = self.k = self.v = self.o = self.norm_q = self.norm_k = nn.Identity()

    def forward(self, x, *unused):
        t = x.reshape(*x.shape[:2], 2, 8)
        return kernel(t, t, t).flatten(2)


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Module(), nn.Module()])
        for block in self.blocks:
            block.self_attn = TinyAttention()
            block.ffn = nn.Sequential(nn.Linear(16, 16), nn.GELU())
        self.calls = 0

    def forward(self, x, **kw):
        self.calls += 1
        for block in self.blocks:
            x = x + block.self_attn(x, None, None, None, x.dtype)
            x = x + block.ffn(x)
        return x


class Ablations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, old)
        torch.set_num_threads(1)

    def setUp(self):
        self.mask = torch.zeros(1, 1, 9, 16, 128)
        self.mask[..., 0, 0] = 1
        self.video = torch.zeros(1, 3, 9, 16, 128)
        self.model = Tiny().eval()
        self.x = torch.randn(2, 8, 16).repeat(1, 3, 1)

    @torch.no_grad()
    def execute(self, steps, **flags):
        cfg = Options(layers=2, margin=0, **flags)
        self.model.calls = 0
        with patch.object(Run, "attention", cpu_attention):
            with ablation(self.model, self.mask, self.video, steps, cfg) as report:
                outputs = [self.model(x=self.x+i*.01) for i in range(steps)]
        self.assertEqual(self.model.calls, report.get("hetcache", {}).get("backbone_calls", steps))
        for mod in self.model.modules():
            self.assertNotIn("forward", vars(mod))
            self.assertFalse(mod._forward_pre_hooks)
        return outputs, report.get("hetcache", {}).get("events", [])

    def test_all_64_combinations(self):
        for bits in itertools.product([False, True], repeat=6):
            with self.subTest(bits=bits):
                flags = dict(zip(("h1","h2","h3","h4","h5","h6"), bits))
                out, events = self.execute(4, reuse=0., **flags)
                self.assertTrue(all(torch.isfinite(x).all() for x in out))
                if not events:
                    self.assertFalse(any(bits))
                    continue
                self.assertEqual(events[0]["mode"], "full")
                self.assertEqual(events[-1]["mode"], "full")
                e = events[1]
                self.assertEqual(e["mode"], "partial" if bits[0] or bits[1] else "full")
                if bits[0]:
                    self.assertEqual(e["ffn_tokens"], 12)
                if bits[1]:
                    self.assertEqual(e["q_tokens"], 12)
                if bits[5]:
                    self.assertEqual(events[0]["kv"], [17, 17])

    def test_no_op_and_selectors(self):
        baseline, _ = self.execute(4)
        for flags in (dict(h3=True), dict(h5=True), dict(h1=True, h2=True, keep=1.),
                      dict(h1=True,h2=True,threshold=0.), dict(h4=True,reuse=0.)):
            out, _ = self.execute(4, **flags)
            for x, y in zip(out, baseline):
                torch.testing.assert_close(x, y)

    def test_reuse_and_reset(self):
        out, events = self.execute(6, h4=True, h1=True, h2=True, reuse=10.)
        self.assertEqual([e["mode"] for e in events],
                         ["full","reuse","full","reuse","full","full"])
        torch.testing.assert_close(out[0], out[1])
        self.assertEqual(self.model.calls, 4)
        for steps in (1, 2):
            _, events = self.execute(steps, h1=True, h2=True, h4=True, h6=True)
            self.assertTrue(all(e["mode"] == "full" and e["kv"] == [17, 17] for e in events))

    def test_accumulation_and_full_gate(self):
        _, events = self.execute(5, h4=True, h2=True, reuse=1., max_reuse=2)
        self.assertEqual([e["mode"] for e in events], ["full","reuse","reuse","full","full"])
        self.assertGreater(events[2]["accumulated"], events[1]["accumulated"])
        _, events = self.execute(4, h4=True, h2=True, reuse=0., partial_limit=0.)
        self.assertTrue(all(e["mode"] == "full" for e in events))

    def test_motion_and_protection(self):
        self.video[:, :, 3, :, 64:80] = 1.
        self.mask[:, :, 4, 0, 20] = 1
        _, protected, risk, motion, plane = video_maps(self.mask, self.video, 0, True)
        self.assertTrue(protected[1::plane].all())
        self.assertGreater(motion[plane+4], .04)
        self.assertGreater(risk[plane+2], 0.)
        _, events = self.execute(1, h6=True)
        self.assertEqual(events[0]["kv"], [19, 19])

    def test_mass_bias_and_cfg(self):
        q, k, v = (torch.randn(2, 5, 2, 8) for _ in range(3))
        k[:, 3] = k[:, 1]
        k[:, 4] = k[:, 2]
        k[1, 4] *= -1
        args = merge_pairs(q,k,v,torch.tensor([1,2]),2,.99,True)
        self.assertEqual(args[1].size(1), 4)
        torch.testing.assert_close(kernel(*args)[..., :8], kernel(q,k,v))

    def test_cluster_budget(self):
        bg = torch.arange(8)
        score = torch.arange(8).float()
        selected = choose(bg, score, torch.tensor([0]*4+[1]*4), .5)
        self.assertEqual(set(selected.tolist()), {2,3,6,7})

    def test_cli_and_exception_cleanup(self):
        p = argparse.ArgumentParser()
        add_flags(p)
        a = p.parse_args(["--h2","--h6","--hc-no-mass"])
        a.hetcache_threshold, a.hetcache_layers, a.hetcache_margin = None, 2, 0
        cfg = from_args(a)
        self.assertFalse(cfg.compensate)
        self.assertEqual(cfg.enabled(), ["h2","h6"])
        with self.assertRaisesRegex(RuntimeError,"trigger"):
            with ablation(self.model, self.mask, self.video, 4, cfg):
                raise RuntimeError("trigger")
        self.assertNotIn("forward", vars(self.model))
        self.assertNotIn("forward", vars(self.model.blocks[0].self_attn))
        with self.assertRaises(ValueError):
            Options(keep=1.5,layers=2).validate(self.model)
