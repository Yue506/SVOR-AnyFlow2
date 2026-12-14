"""CPU regression coverage for the conditional SVOR optimizations."""
import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from anyflow_svor.curvature import Anyflow2CurvatureHead
from anyflow_svor.dtr import DTR
from anyflow_svor.ema import TrainableEMA
from anyflow_svor.io import load_text_embeds
from anyflow_svor.model import enable_training, install_head, share_frozen_parameters
from anyflow_svor.scheduler import FlowMapDiscreteScheduler
from videox_fun.models import VaceWanModel


class Optimizations(unittest.TestCase):
    def test_projection_gradients(self):
        torch.manual_seed(17)
        for bias in (False, True):
            head = Anyflow2CurvatureHead(nn.Linear(8, 4, bias=bias), 16, 5.)
            with torch.no_grad():
                for p in head.parameters():
                    p.normal_()
            for queries in (1, 3, 5):
                x = torch.randn(2, 17, 8, requires_grad=True)
                t = torch.tensor([[1000.], [800.]])
                r = torch.tensor([[0.], [300.]])
                q = t[..., None].expand(-1, -1, queries)
                qr = q * torch.linspace(0, 1, queries)
                def run(fuse):
                    head.fuse_projection = fuse
                    y = head(x, t, r, q, qr)
                    return (y, *torch.autograd.grad(y, (x, *head.parameters()), grad))
                grad = torch.randn(2, queries, 17, 4)
                for actual, expected in zip(run(True), run(False)):
                    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
            head.fuse_projection = True
            with torch.autocast("cpu", dtype=torch.bfloat16):
                result = head(x, t, r)
                head.fuse_projection = False
                ref = head(x, t, r)
            self.assertEqual(result.dtype, torch.bfloat16)
            self.assertLess(float((result-ref).float().norm()/ref.float().norm()), .025)

    def test_frame_specific_fallback(self):
        head = Anyflow2CurvatureHead(nn.Linear(3, 2), 4, 5.)
        x = torch.randn(2, 6, 3)
        t = torch.tensor([[900., 500.], [800., 400.]])
        torch.testing.assert_close(head(x, t, t/2), head.basis_proj(x)[..., :2])

    def test_shared_rollouts_and_export(self):
        from train_anyflow2_svor import save_state
        from anyflow_svor.io import load_model
        teacher = VaceWanModel(vace_layers=[0], vace_in_dim=6, in_dim=2, out_dim=2, dim=32,
                               ffn_dim=64, freq_dim=16, text_dim=16, text_len=8,
                               num_heads=4, num_layers=2).eval().requires_grad_(False)
        snapshot = copy.deepcopy(teacher.state_dict())
        def role():
            model = enable_training(install_head(copy.deepcopy(teacher), 4, 5.), 2, 2)
            return share_frozen_parameters(model, teacher).train()
        student, fake = role(), role()
        self.assertFalse(teacher.training)
        self.assertIs(student.blocks[0].self_attn.q.base.weight, teacher.blocks[0].self_attn.q.weight)
        self.assertIsNot(student.blocks[0].self_attn.q.a.weight, fake.blocks[0].self_attn.q.a.weight)
        ema = TrainableEMA(student, .9)
        engine = DTR(student, teacher, fake, FlowMapDiscreteScheduler(shift=5.), warmup=0)
        opts = [torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=.01)
                for m in (student, fake)]
        reads = 0
        for i in range(4):
            for name, opt in zip(("generator", "fake"), opts):
                batch = None
                if engine.needs_condition(2, name):
                    reads += 1
                    batch = dict(vace=torch.randn(6, 2, 4, 4), prompt=torch.randn(4, 16),
                                 negative=torch.randn(3, 16), latent_shape=torch.tensor([2, 2, 4, 4]))
                loss, _ = engine.step(batch, 2, i, name, torch.device("cpu"))
                loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
                if name == "generator":
                    ema.update()
        self.assertEqual(reads, 4)
        self.assertFalse(engine.carry)
        for name, value in teacher.state_dict().items():
            self.assertTrue(torch.equal(snapshot[name], value))
        raw = copy.deepcopy(student.state_dict())
        args = SimpleNamespace(basis=4, shift=5., final_step_size_scale=.3,
                               guidance=6., context_scale=1., steps=[2], ema_decay=.9)
        with tempfile.TemporaryDirectory() as tmp:
            save_state(tmp, 4, student, fake, *opts, args, ema)
            folder = Path(tmp)/"step_0000004"
            restored = torch.load(folder/"training-state.pt", weights_only=True)
            resumed = TrainableEMA(student, .9, restored["ema"])
            a, _ = load_model(folder/"student")
            b, _ = load_model(folder/"student_ema")
            key = "head.curvature.basis_proj.weight"
            self.assertTrue(torch.equal(b.state_dict()[key], resumed.shadow[key].bfloat16()))
            self.assertFalse(torch.equal(a.state_dict()[key], b.state_dict()[key]))
        for name, value in student.state_dict().items():
            self.assertTrue(torch.equal(raw[name], value))

    def test_fixed_embeddings(self):
        cfg = SimpleNamespace(text_encoder_kwargs=SimpleNamespace(text_length=8, dim=16))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"pair.pt"
            torch.save({"pos": torch.randn(1, 3, 16), "neg": torch.randn(5, 16)}, path)
            pos, neg = load_text_embeds(path, cfg, "cpu")
            self.assertEqual(pos.shape, (3, 16))
            self.assertEqual(neg.shape, (5, 16))
            self.assertEqual(pos.dtype, torch.bfloat16)
            torch.save({"pos": pos, "neg": torch.randn(3, 32)}, path)
            with self.assertRaises(ValueError):
                load_text_embeds(path, cfg, "cpu")

    def test_paired_pipeline_without_t5(self):
        from diffusers import FlowMatchEulerDiscreteScheduler, ModelMixin
        from videox_fun.pipeline import SVORPipeline

        class TinyVAE(ModelMixin):
            temporal_compression_ratio = 4
            spacial_compression_ratio = 8

            def __init__(self):
                super().__init__()
                self.anchor = nn.Parameter(torch.zeros(1))

            def encode(self, video):
                return [SimpleNamespace(mode=lambda: video[:, :2, ::4, ::8, ::8])]

        teacher = VaceWanModel(vace_layers=[0], vace_in_dim=68, in_dim=2, out_dim=2, dim=32,
                               ffn_dim=64, freq_dim=16, text_dim=16, text_len=8,
                               num_heads=4, num_layers=2).eval()
        student = install_head(copy.deepcopy(teacher), 4, 5.)
        pos, neg = torch.randn(3, 16), torch.randn(5, 16)
        initial = []
        for model, scale, scheduler in [
            (teacher, 6., FlowMatchEulerDiscreteScheduler(shift=5.)),
            (student, 1., FlowMapDiscreteScheduler(shift=5.)),
        ]:
            def capture(module, args, kwargs):
                initial.append(kwargs["x"][0].clone())
                self.assertEqual(len(kwargs["context"]), 2 if scale > 1 else 1)
                self.assertTrue(torch.equal(kwargs["context"][-1], pos))

            model.register_forward_pre_hook(capture, with_kwargs=True)
            pipe = SVORPipeline(None, None, TinyVAE(), model, scheduler)
            timings = {}
            result = pipe(fixed_text=(pos, neg), height=32, width=32,
                          video=torch.zeros(1, 3, 5, 32, 32), mask_video=torch.ones(1, 1, 5, 32, 32),
                          generator=torch.Generator().manual_seed(123), guidance_scale=scale,
                          num_inference_steps=1, output_type="latent", fp32_noise=True, timings=timings)
            self.assertTrue(torch.isfinite(result.videos).all())
            self.assertEqual(set(timings), {"text_s", "condition_s", "setup_s", "denoise_s", "decode_s"})
        self.assertTrue(torch.equal(initial[0], initial[1]))
