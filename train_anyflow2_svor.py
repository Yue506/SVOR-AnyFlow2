"""Multi-node DDP training with native SVOR 1.3B on 28 x L40S."""
import argparse
import json
import os
import random
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from anyflow_svor.data import ConditionDataset, one_sample
from anyflow_svor.io import load_model, write_model
from anyflow_svor.model import enable_training
from anyflow_svor.scheduler import FlowMapDiscreteScheduler
from anyflow_svor.dtr import DTR, unwrap

def parse():
    p=argparse.ArgumentParser()
    p.add_argument("--teacher",required=True)
    p.add_argument("--cache",required=True)
    p.add_argument("--out",required=True)
    p.add_argument("--steps",nargs="+",type=int,default=[1,2,4,8])
    p.add_argument("--iterations",type=int,default=5000)
    p.add_argument("--save-every",type=int,default=250)
    p.add_argument("--lr",type=float,default=5e-5)
    p.add_argument("--rank",type=int,default=64)
    p.add_argument("--alpha",type=float,default=64.)
    p.add_argument("--basis",type=int,default=128)
    p.add_argument("--guidance",type=float,default=6.)
    p.add_argument("--context-scale",type=float,default=1.)
    p.add_argument("--shift",type=float,default=5.)
    p.add_argument("--final-step-size-scale",type=float,default=.3)
    p.add_argument("--trajectory-weight",type=float,default=1.)
    p.add_argument("--distribution-weight",type=float,default=1.)
    p.add_argument("--dm-warmup",type=int,default=200)
    p.add_argument("--no-mirror",action="store_true")
    p.add_argument("--full-student",action="store_true",help="Experimental: full FP32 trainable student; likely needs sharding")
    p.add_argument("--seed",type=int,default=43)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--resume",default=None,help="Resume from a training-state.pt; rollouts reset")
    return p.parse_args()

def batches(loader,sampler):
    epoch=0
    while True:
        sampler.set_epoch(epoch)
        for batch in loader:
            yield batch
        epoch+=1

def trainables(model):
    return [p for p in model.parameters() if p.requires_grad]

def save_state(out,iteration,student,fake,gopt,dopt,a):
    folder=Path(out)/f"step_{iteration:07d}"
    folder.mkdir(parents=True,exist_ok=True)
    write_model(unwrap(student),folder/"student",basis=a.basis,shift=a.shift,final_step_scale=a.final_step_size_scale,
                extra={"role":"student","guidance":1.,"teacher_guidance":a.guidance,"context_scale":a.context_scale,"step_choices":a.steps})
    # Save only trained params (+ optimizer) for compact resume; frozen weights derive from teacher.
    def learned(m):
        return {n:p.detach().cpu() for n,p in unwrap(m).named_parameters() if p.requires_grad}
    state={"iteration":iteration,"student":learned(student),"fake":learned(fake),
           "gopt":gopt.state_dict(),"dopt":dopt.state_dict(),"args":vars(a)}
    tmp=folder/"training-state.tmp"
    torch.save(state,tmp)
    tmp.replace(folder/"training-state.pt")
    print("saved",folder,flush=True)

def restore(model,state):
    actual={n:p for n,p in unwrap(model).named_parameters() if p.requires_grad}
    if actual.keys()!=state.keys():
        raise ValueError("Resume architecture differs from checkpoint")
    with torch.no_grad():
        for n,p in actual.items(): p.copy_(state[n])

def main():
    a=parse()
    if any(s not in [1,2,4,8] for s in a.steps) or not a.steps or a.rank<1 or a.basis<1 or a.iterations<1 or a.save_every<1 or a.shift<=0 or a.final_step_size_scale<=0:
        raise ValueError("Invalid configuration")
    local=int(os.environ.get("LOCAL_RANK",0))
    world=int(os.environ.get("WORLD_SIZE",1))
    rank=int(os.environ.get("RANK",0))
    torch.cuda.set_device(local)
    device=torch.device("cuda",local)
    if world>1: dist.init_process_group("nccl")
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32=True
    dataset=ConditionDataset(a.cache)
    if len(dataset)<world:
        raise ValueError(f"Need at least {world} cache samples for DDP, got {len(dataset)}")
    sampler=DistributedSampler(dataset,num_replicas=world,rank=rank,shuffle=True,seed=a.seed,drop_last=True)
    loader=DataLoader(dataset,batch_size=1,sampler=sampler,num_workers=a.workers,collate_fn=one_sample,
                      pin_memory=True,drop_last=True)
    stream=batches(loader,sampler)
    teacher,meta=load_model(a.teacher,device)
    if meta["basis"] is not None or meta.get("role")!="teacher":
        raise ValueError("Expected fused SVOR teacher checkpoint")
    if meta["shift"]!=a.shift:
        raise ValueError("Training shift differs from teacher config; explicitly align")
    teacher.requires_grad_(False).eval()
    student,_=load_model(a.teacher,"cpu",basis=a.basis,shift=a.shift)
    fake,_=load_model(a.teacher,"cpu",basis=a.basis,shift=a.shift)
    student=enable_training(student,a.rank,a.alpha,a.full_student).to(device).train()
    fake=enable_training(fake,a.rank,a.alpha).to(device).train()
    if world>1:
        student=DDP(student,device_ids=[local],broadcast_buffers=False,find_unused_parameters=a.full_student)
        fake=DDP(fake,device_ids=[local],broadcast_buffers=False)
    gopt=torch.optim.AdamW(trainables(student),lr=a.lr,betas=(.9,.95),weight_decay=0.)
    dopt=torch.optim.AdamW(trainables(fake),lr=a.lr,betas=(.9,.95),weight_decay=0.)
    start=0
    if a.resume:
        data=torch.load(a.resume,map_location="cpu",weights_only=True)
        restore(student,data["student"]);restore(fake,data["fake"])
        gopt.load_state_dict(data["gopt"]);dopt.load_state_dict(data["dopt"])
        start=data["iteration"]
        del data
    torch.manual_seed(a.seed+rank)
    scheduler=FlowMapDiscreteScheduler(shift=a.shift,final_step_size_scale=a.final_step_size_scale)
    engine=DTR(student,teacher,fake,scheduler,a.guidance,a.context_scale,a.trajectory_weight,
               a.distribution_weight,a.dm_warmup,not a.no_mirror)
    if rank==0:
        Path(a.out).mkdir(parents=True,exist_ok=True)
        (Path(a.out)/"train_args.json").write_text(json.dumps(vars(a),indent=2))
        print("world",world,"samples",len(dataset),"student trainable",sum(p.numel() for p in trainables(student)),flush=True)
    for i in range(start,a.iterations):
        logs={}
        for role,model,opt in [("generator",student,gopt),("fake",fake,dopt)]:
            # Same budget on all ranks, independent local conditions.
            budget=random.Random(a.seed+2*i+(role=="fake")).choice(a.steps)
            opt.zero_grad(set_to_none=True)
            loss,details=engine.step(next(stream),budget,i,role,device)
            finite=torch.isfinite(loss).to(torch.int32)
            if world>1: dist.all_reduce(finite,op=dist.ReduceOp.MIN)
            if not finite.item(): raise FloatingPointError(f"Nonfinite {role} loss at iteration {i}")
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(trainables(model),10.,error_if_nonfinite=True)
            opt.step()
            for k,v in details.items():
                v=v.float().detach()
                if world>1: dist.all_reduce(v); v/=world
                logs[k]=float(v)
            logs[role+"_grad"]=float(norm)
            logs[role+"_steps"]=budget
            del loss,details
        if rank==0:
            print(json.dumps({"iteration":i+1,**logs,"peak_gib":torch.cuda.max_memory_allocated()/2**30}),flush=True)
        if (i+1)%a.save_every==0 or i+1==a.iterations:
            if rank==0: save_state(a.out,i+1,student,fake,gopt,dopt,a)
            if world>1: dist.barrier()
    if world>1: dist.destroy_process_group()

if __name__=="__main__":
    main()
