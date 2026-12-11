"""CPU unit tests: exact official basis, synthetic native VACE, DTR and export."""
import tempfile
import unittest
from pathlib import Path
import torch
from torch import nn
from anyflow_svor.curvature import Anyflow2CurvatureHead
from anyflow_svor.model import TrainLoRALinear, install_head, enable_training, merged_state_dict
from anyflow_svor.scheduler import FlowMapDiscreteScheduler
from anyflow_svor.dtr import DTR

class CoreTest(unittest.TestCase):
    def test_head_initialization_and_queries(self):
        base=nn.Linear(4,3)
        m=Anyflow2CurvatureHead(base,8,5.)
        x=torch.randn(2,6,4)
        t=torch.tensor([[1000.],[900.]])
        r=torch.tensor([[0.],[200.]])
        assert torch.allclose(base(x),m(x,t,r),atol=1e-6)
        q=torch.tensor([[[1000.,500.]],[[900.,400.]]])
        qr=torch.tensor([[[0.,500.]],[[200.,400.]]])
        y=m(x,t,r,q,qr)
        assert y.shape==(2,2,6,3)
        assert torch.allclose(y[:,0],base(x),atol=1e-6)
        assert torch.allclose(y[:,1],base(x),atol=1e-6)
        y.square().mean().backward()
        assert m.basis_proj.weight.grad is not None

    def test_schedule(self):
        scheduler=FlowMapDiscreteScheduler(shift=5.,final_step_size_scale=.3)
        for n in (1,2,4,8):
            raw=scheduler.get_raw_timesteps(n)
            self.assertEqual(len(raw),n+1)
            self.assertEqual(float(raw[0]),1.)
            self.assertEqual(float(raw[-1]),0.)
            assert torch.all(raw[:-1]>raw[1:])
            scheduler.set_timesteps(n)
            x=torch.ones(1,2,2,2,2)
            for t in scheduler.timesteps:
                x=scheduler.step(torch.ones_like(x),t,x,return_dict=False)[0]
            assert torch.allclose(x,torch.zeros_like(x),atol=1e-6)

    def test_adapter_merge(self):
        l=nn.Linear(4,3)
        a=TrainLoRALinear(l,2,2.)
        with torch.no_grad(): a.b.weight.normal_()
        x=torch.randn(5,4)
        expected=a(x)
        actual=nn.functional.linear(x,a.merged_weight(),l.bias)
        assert torch.allclose(expected,actual,atol=1e-6)

    def tiny_model(self):
        from videox_fun.models import VaceWanModel
        return VaceWanModel(vace_layers=[0],vace_in_dim=6,in_dim=2,out_dim=2,
            dim=32,ffn_dim=64,freq_dim=16,text_dim=16,text_len=8,num_heads=4,num_layers=2).float()

    def test_native_model_and_dtr(self):
        import copy
        teacher=self.tiny_model().eval().requires_grad_(False)
        student=enable_training(install_head(copy.deepcopy(teacher),4,5.),rank=2,alpha=2)
        fake=enable_training(install_head(copy.deepcopy(teacher),4,5.),rank=2,alpha=2)
        sample={"vace":torch.randn(6,2,4,4),"prompt":torch.randn(4,16),
                "negative":torch.randn(3,16),"latent_shape":torch.tensor([2,2,4,4])}
        kwargs=dict(x=torch.randn(1,2,2,4,4),t=torch.tensor([800.]),vace_context=sample["vace"][None],
                    context=[sample["prompt"]],seq_len=8)
        y0=teacher(**kwargs)
        y1=student(**kwargs,r_timestep=torch.tensor([200.]))
        assert torch.allclose(y0,y1,atol=1e-5)
        engine=DTR(student,teacher,fake,FlowMapDiscreteScheduler(shift=5.),warmup=0,mirror=True)
        for role,model in (("generator",student),("fake",fake)):
            loss,logs=engine.step(sample,2,1,role,torch.device("cpu"))
            assert torch.isfinite(loss)
            loss.backward()
            assert any(p.grad is not None for p in model.parameters() if p.requires_grad)
        assert all(p.grad is None for p in teacher.parameters())
        # Export is strict-loadable and has no training-only adapter parameters.
        model=install_head(self.tiny_model(),4,5.)
        sd=merged_state_dict(student)
        assert not any(".base." in n or ".a.weight" in n or ".b.weight" in n for n in sd)
        model.load_state_dict(sd,strict=True)

    def test_native_inference_budgets(self):
        from anyflow_svor.dtr import native_forward
        student=install_head(self.tiny_model(),4,5.).eval().requires_grad_(False)
        c={"vace":torch.randn(6,2,4,4),"prompt":torch.randn(4,16),
           "negative":torch.randn(3,16),"context_scale":1.}
        schedule=FlowMapDiscreteScheduler(shift=5.,final_step_size_scale=.3)
        initial=torch.randn(1,2,2,4,4)
        for budget in (1,2,4,8):
            x=initial.clone()
            times=schedule.apply_shift(schedule.get_raw_timesteps(budget))*1000
            with torch.no_grad():
                for t,r in zip(times[:-1],times[1:]):
                    v=native_forward(student,x,t.reshape(1),c,r=r.reshape(1))
                    x=x-(t-r)/1000*v
            assert x.shape==initial.shape
            assert torch.isfinite(x).all()

    def test_dual_lora_native_merge(self):
        import json
        from safetensors.torch import save_file
        from omegaconf import OmegaConf
        from anyflow_svor.io import make_teacher
        m=self.tiny_model()
        name="blocks.0.self_attn.q.weight"
        prefix="lora_unet_blocks_0_self_attn_q"
        original=m.state_dict()[name].bfloat16()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"config.json").write_text(json.dumps({k:v for k,v in dict(m.config).items() if not k.startswith("_")}))
            save_file(m.state_dict(),str(root/"diffusion_pytorch_model.safetensors"))
            paths=[]
            expected=original
            for i,weight in enumerate((.5,.75)):
                up=torch.randn(32,2)*.05;down=torch.randn(2,32)*.05
                path=root/f"lora{i}.safetensors"
                save_file({prefix+".lora_up.weight":up,prefix+".lora_down.weight":down,
                           prefix+".alpha":torch.tensor(2.)},str(path))
                paths.append(path)
                expected=(expected.float()+weight*(up@down)).bfloat16()
            cfg=OmegaConf.create({"transformer_additional_kwargs":{"transformer_subpath":"."}})
            merged=make_teacher(root,cfg,paths,[.5,.75])
            self.assertTrue(torch.equal(merged.state_dict()[name],expected))

    def test_rollout_keeps_condition(self):
        scheduler=FlowMapDiscreteScheduler(shift=5.)
        engine=DTR(None,None,None,scheduler)
        device=torch.device("cpu")
        batch={"vace":torch.zeros(6,2,4,4),"prompt":torch.zeros(4,16),
               "negative":torch.zeros(3,16),"latent_shape":torch.tensor([2,2,4,4])}
        st=engine.state(batch,4,"generator",device)
        engine.carry[st["key"]]=(st["x"],st["c"])
        engine.indices[st["key"]]=1
        batch["vace"]=torch.ones_like(batch["vace"])
        nxt=engine.state(batch,4,"generator",device)
        self.assertTrue(torch.equal(nxt["c"]["vace"],st["c"]["vace"]))
        self.assertEqual(nxt["index"],1)

    def test_export_roundtrip(self):
        from anyflow_svor.io import write_model,load_model
        model=enable_training(install_head(self.tiny_model(),4,5.),rank=2,alpha=2)
        with tempfile.TemporaryDirectory() as tmp:
            write_model(model,tmp,basis=4,shift=5.,extra={"role":"student"})
            reloaded,meta=load_model(tmp,"cpu")
            assert meta["basis"]==4
            assert not any(p.is_meta for p in reloaded.parameters())
            assert all(torch.equal(a,reloaded.state_dict()[k]) for k,a in merged_state_dict(model).items())

if __name__=="__main__":unittest.main()
