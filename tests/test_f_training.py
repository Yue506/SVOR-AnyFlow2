"""Analytical loss checks and real small-model optimizer updates."""
import copy
import io
import itertools
import random
import unittest
from contextlib import redirect_stderr
from unittest.mock import Mock

import torch

from anyflow_svor.dtr import DTR, region_weights, temporal_velocity_loss
from anyflow_svor.model import enable_training, install_head, share_frozen_parameters
from anyflow_svor.scheduler import FlowMapDiscreteScheduler
from train_anyflow2_svor import parse, train_iteration
from videox_fun.models import VaceWanModel


def options(*extra):
    return parse(["--teacher", "t", "--cache", "c", "--out", "o", *extra])


class FTraining(unittest.TestCase):
    def test_options(self):
        args = options()
        self.assertEqual((args.temporal_weight, args.region_weight, args.fake_steps_per_student), (0, 1, 1))
        for flag, value in [("--temporal-weight", "-1"), ("--temporal-weight", "nan"),
                            ("--region-weight", "0"), ("--region-weight", "inf"),
                            ("--fake-steps-per-student", "0"), ("--fake-steps-per-student", "1.5")]:
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                options(flag, value)

    def test_temporal_axis_and_gradients(self):
        t = torch.tensor([0., 2., 4.]).reshape(1, 1, 3, 1, 1).requires_grad_()
        x = torch.tensor([1., 4., 5.]).reshape_as(t).requires_grad_()
        loss = temporal_velocity_loss(x, t)
        self.assertEqual(loss.item(), 1.)
        loss.backward()
        self.assertIsNone(t.grad)
        self.assertEqual(x.grad.flatten().tolist(), [-1., 2., -1.])
        self.assertEqual(temporal_velocity_loss(t + 3, t).item(), 0.)
        one = x[:, :, :1]
        zero = temporal_velocity_loss(one, t[:, :, :1])
        self.assertEqual(zero.item(), 0.)
        self.assertTrue(zero.requires_grad)

    def test_mask_coverage_and_normalization(self):
        x = torch.zeros(1, 16, 1, 1, 3)
        vace = torch.ones(96, 1, 1, 3)
        vace[32:, ..., 0] = 0
        vace[32:64, ..., 1] = 0
        w = region_weights(vace, x, 1.5)
        torch.testing.assert_close(w.flatten(), torch.tensor([.8, 1., 1.2]))
        for fill in [0., 1.]:
            torch.testing.assert_close(region_weights(vace.fill_(fill), x, 1.5), torch.ones_like(w))
        with self.assertRaises(ValueError):
            region_weights(vace[:32], x, 1.5)

    def test_mirror_terms_and_default_mse(self):
        engine = DTR(None, None, None, None, region_weight=1.5, temporal_weight=.1)
        x = torch.tensor([1., 0., 1., 2.]).reshape(1, 1, 2, 1, 2)
        vace = torch.zeros(66, 2, 1, 2)
        vace[2:, ..., 1] = 1
        state = {"x": x, "c": {"vace": vace}}
        engine.teacher_velocity = Mock(return_value=torch.zeros_like(x))
        curve = {"velocity": x, "mirror": {"velocity": 2*x}}
        reg, temporal = engine.regression_terms(state, curve)
        self.assertAlmostEqual(reg.item(), 4., places=5)
        self.assertAlmostEqual(temporal.item(), 5.)
        self.assertEqual(engine.teacher_velocity.call_count, 2)
        engine.region_weight, engine.temporal_weight = 1., 0.
        reg, temporal = engine.regression_terms(state, curve)
        self.assertEqual(reg.item(), 2.5*x.square().mean().item())
        self.assertIsNone(temporal)

    def test_optimizer_counts_warmup_and_rollouts(self):
        torch.manual_seed(7)
        teacher = VaceWanModel(vace_layers=[0], vace_in_dim=68, in_dim=2, out_dim=2,
                               dim=32, ffn_dim=64, freq_dim=16, text_dim=16, text_len=8,
                               num_heads=4, num_layers=2).eval().requires_grad_(False)
        def role():
            m = enable_training(install_head(copy.deepcopy(teacher), 4, 5.), 2, 2)
            return share_frozen_parameters(m, teacher).train()
        student, fake = role(), role()
        engine = DTR(student, teacher, fake, FlowMapDiscreteScheduler(shift=5.),
                     warmup=1, region_weight=1.5, temporal_weight=.1)
        sample = dict(vace=torch.rand(68, 2, 4, 4), prompt=torch.randn(4, 16),
                      negative=torch.randn(3, 16), latent_shape=torch.tensor([2, 2, 4, 4]))
        batches = itertools.repeat(sample)
        opts = [torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-4)
                for m in (student, fake)]
        args = options("--steps", "2", "--fake-steps-per-student", "2")
        ema = Mock()
        count = 0
        for i in range(2):
            logs = train_iteration(engine, batches, *opts, i, count, args, torch.device("cpu"), 1, ema)
            count = logs["fake_updates"]
            self.assertEqual("distribution" in logs, i == 1)
            self.assertEqual(logs["fake_budgets"], [2, 2])
            self.assertAlmostEqual(logs["temporal_weighted"], .1 * logs["temporal"], places=5)
        self.assertEqual(count, 4)
        self.assertEqual(ema.update.call_count, 2)
        self.assertFalse(engine.carry)
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        for opt, expected in zip(opts, [2, 4]):
            self.assertEqual({int(s["step"]) for s in opt.state.values()}, {expected})
        args = options()
        logs = train_iteration(engine, batches, *opts, 2, count, args, torch.device("cpu"), 1)
        self.assertEqual(logs["generator_steps"], random.Random(args.seed + 4).choice(args.steps))
        self.assertEqual(logs["fake_steps"], random.Random(args.seed + 9).choice(args.steps))
        self.assertEqual(logs["fake_updates"], 5)
