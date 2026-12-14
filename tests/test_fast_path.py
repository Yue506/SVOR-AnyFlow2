"""Paired CPU checks for the optional dense VACE training path."""
import copy
import unittest
from unittest.mock import patch

import torch

from anyflow_svor.dtr import DTR
from anyflow_svor.model import enable_training, install_head
from anyflow_svor.scheduler import FlowMapDiscreteScheduler
from videox_fun.models import VaceWanModel
from videox_fun.models.wan_transformer3d import prepare_dense_rope, rope_apply, rope_params


class FastPathTest(unittest.TestCase):
    def test_rotary_forward_and_gradient(self):
        grid = [3, 4, 5]
        sizes = torch.tensor([grid, grid])
        freqs = rope_params(16, 16)
        dense = prepare_dense_rope(freqs, grid)
        for dtype in (torch.float32, torch.bfloat16):
            x = torch.randn(2, 60, 3, 16, dtype=dtype, requires_grad=True)
            y = rope_apply(x, sizes, freqs)
            other = rope_apply(x, sizes, dense)
            self.assertTrue(torch.equal(y, other))
            upstream = torch.randn_like(y)
            self.assertTrue(torch.equal(torch.autograd.grad(y, x, upstream)[0],
                                        torch.autograd.grad(other, x, upstream)[0]))

    def test_dtr_replay_and_cfg(self):
        torch.manual_seed(13)
        teacher = VaceWanModel(vace_layers=[0], vace_in_dim=6, in_dim=2, out_dim=2,
                               dim=32, ffn_dim=64, freq_dim=16, text_dim=16, text_len=8,
                               num_heads=4, num_layers=2).eval().requires_grad_(False)
        # Ensure a nontrivial teacher even when the native head is zero-initialized.
        teacher.head.head.weight.normal_(std=.03)
        student = enable_training(install_head(copy.deepcopy(teacher), 4, 5.), 2, 2)
        fake = copy.deepcopy(student)
        sample = dict(vace=torch.randn(6, 2, 4, 4), prompt=torch.randn(4, 16),
                      negative=torch.randn(3, 16), latent_shape=torch.tensor([2, 2, 4, 4]))
        def run(fast, paired):
            for model in (student, teacher, fake):
                model.fast_path = fast
                model.zero_grad(set_to_none=True)
            engine = DTR(student, teacher, fake, FlowMapDiscreteScheduler(shift=5.),
                         warmup=0, temporal_weight=.1, batch_teacher_cfg=paired)
            torch.manual_seed(75)
            with patch.object(teacher, "forward", wraps=teacher.forward) as forward:
                for role in ("generator", "fake"):
                    loss, _ = engine.step(sample, 4, 0, role, torch.device("cpu"))
                    loss.backward()
                self.assertEqual(forward.call_count, 3 if paired else 6)
            return [p.grad.clone() for m in (student, fake) for p in m.parameters() if p.requires_grad]
        ref = run(False, False)
        for actual in (run(True, False), run(True, True)):
            torch.testing.assert_close(actual, ref, rtol=1e-4, atol=1e-5)
