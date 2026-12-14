"""Run with: torchrun --standalone --nproc-per-node=2 tests/ddp_smoke.py"""
import os
import copy
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from videox_fun.models import VaceWanModel
from anyflow_svor.model import enable_training, install_head, share_frozen_parameters
from anyflow_svor.dtr import DTR
from anyflow_svor.scheduler import FlowMapDiscreteScheduler

def main():
    torch.set_num_threads(1)
    dist.init_process_group("gloo")
    rank=dist.get_rank()
    torch.manual_seed(0)
    teacher=VaceWanModel(vace_layers=[0],vace_in_dim=6,in_dim=2,out_dim=2,
        dim=32,ffn_dim=64,freq_dim=16,text_dim=16,text_len=8,num_heads=4,num_layers=2).eval().requires_grad_(False)
    def build_role():
        model = enable_training(install_head(copy.deepcopy(teacher), 4, 5.), 2, 2)
        if os.getenv("SHARE_FROZEN") == "1":
            share_frozen_parameters(model, teacher)
        return DDP(model)
    student=build_role()
    fake=build_role()
    torch.manual_seed(rank+1)
    sample={"vace":torch.randn(6,2,4,4),"prompt":torch.randn(4,16),
            "negative":torch.randn(3,16),"latent_shape":torch.tensor([2,2,4,4])}
    engine=DTR(student,teacher,fake,FlowMapDiscreteScheduler(shift=5.),warmup=0)
    for i in range(2):
        for role,model in [("generator",student),("fake",fake)]:
            model.zero_grad()
            loss,_=engine.step(sample,2,i,role,torch.device("cpu"))
            loss.backward()
            params=[p for p in model.parameters() if p.requires_grad]
            assert all(p.grad is not None for p in params)
            torch.optim.SGD(params,lr=.001).step()
            vec=torch.cat([p.detach().flatten() for p in params])
            other=[torch.empty_like(vec) for _ in range(dist.get_world_size())]
            dist.all_gather(other,vec)
            assert all(torch.equal(vec,v) for v in other)
    if rank==0: print("DDP two-rank Gloo synthetic test PASS",flush=True)
    dist.destroy_process_group()
if __name__=="__main__":main()
