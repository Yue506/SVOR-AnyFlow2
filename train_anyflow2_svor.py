"""Multi-node DDP training with native SVOR 1.3B on 28 x L40S."""
import argparse
import json
import math
import os
import random
import time
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from anyflow_svor.data import ConditionDataset, one_sample
from anyflow_svor.io import load_model, write_model
from anyflow_svor.model import enable_training, share_frozen_parameters, TrainLoRALinear
from anyflow_svor.ema import TrainableEMA
from anyflow_svor.scheduler import FlowMapDiscreteScheduler
from anyflow_svor.dtr import DTR, unwrap

def parse(argv=None):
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
    p.add_argument("--region-weight", type=float, default=1.,
                   help="Relative masked/unmasked velocity MSE weight, normalized per sample")
    p.add_argument("--temporal-weight", "--temporal-velocity-weight", type=float, default=0.,
                   help="Weight of latent-time velocity difference MSE (student vs teacher)")
    p.add_argument("--fake-steps-per-student", type=int, default=1,
                   help="Independent fake optimizer updates after each student update")
    p.add_argument("--dm-warmup",type=int,default=200)
    p.add_argument("--benchmark-only", action="store_true", help="Run optimizer updates without writing any checkpoints")
    p.add_argument("--fast-path", action="store_true", help="Reuse dense rotary grids and skip redundant activation copies")
    p.add_argument("--batch-teacher-cfg", action="store_true", help="Batch teacher CFG branches (needs GPU headroom)")
    p.add_argument("--share-frozen", action="store_true", help="Tie frozen weights to the teacher")
    p.add_argument("--reference-head", action="store_true", help="Use original basis-first projection")
    p.add_argument("--ema-decay", type=float, default=0., help="Optional trainable-only EMA, e.g. 0.999")
    p.add_argument("--no-mirror",action="store_true")
    p.add_argument("--full-student",action="store_true",help="Experimental: full FP32 trainable student; likely needs sharding")
    p.add_argument("--seed",type=int,default=43)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--resume",default=None,help="Resume from a training-state.pt; rollouts reset")
    args = p.parse_args(argv)
    if args.fake_steps_per_student < 1:
        p.error("--fake-steps-per-student must be >= 1")
    if not math.isfinite(args.region_weight) or args.region_weight <= 0:
        p.error("--region-weight must be finite and positive")
    if not math.isfinite(args.temporal_weight) or args.temporal_weight < 0:
        p.error("--temporal-weight must be finite and nonnegative")
    return args

def batches(loader,sampler):
    epoch=0
    while True:
        sampler.set_epoch(epoch)
        for batch in loader:
            yield batch
        epoch+=1

def trainables(model):
    return [p for p in model.parameters() if p.requires_grad]

def save_state(out,iteration,student,fake,gopt,dopt,a,ema=None,*,fake_updates=None):
    folder=Path(out)/f"step_{iteration:07d}"
    folder.mkdir(parents=True,exist_ok=True)
    def export(name, decay):
        write_model(unwrap(student),folder/name,basis=a.basis,shift=a.shift,final_step_scale=a.final_step_size_scale,
                    extra={"role":"student","guidance":1.,"teacher_guidance":a.guidance,
                           "context_scale":a.context_scale,"step_choices":a.steps,"ema_decay":decay})
    export("student", 0.)
    if ema is not None:
        with ema.apply():
            export("student_ema", ema.decay)
    # Save only trained params (+ optimizer) for compact resume; frozen weights derive from teacher.
    def learned(m):
        return {n:p.detach().cpu() for n,p in unwrap(m).named_parameters() if p.requires_grad}
    state={"iteration":iteration,"student":learned(student),"fake":learned(fake),
           "gopt":gopt.state_dict(),"dopt":dopt.state_dict(),"args":vars(a)}
    if fake_updates is not None:
        state["fake_updates"] = fake_updates
    if ema is not None:
        state["ema"] = ema.shadow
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

def train_iteration(engine, stream, gopt, dopt, i, fake_updates, args, device, world, ema=None):
    """One student optimizer step followed by N complete fake optimizer steps."""
    logs = {}
    started = time.perf_counter()
    read_time = 0.
    metrics = {}
    fake_budgets = []
    for substep in range(args.fake_steps_per_student + 1):
        if substep == 0:
            role, model, opt = "generator", engine.student, gopt
            budget_seed = args.seed + 2 * i
        else:
            role, model, opt = "fake", engine.fake, dopt
            budget_seed = args.seed + 2 * fake_updates + 1
        # Identical budget on all ranks. At 1:1 this preserves the original sequence.
        budget = random.Random(budget_seed).choice(args.steps)
        opt.zero_grad(set_to_none=True)
        before_read = time.perf_counter()
        batch = next(stream) if engine.needs_condition(budget, role) else None
        read_time += time.perf_counter() - before_read
        loss,details=engine.step(batch,budget,i,role,device)
        del batch
        finite=torch.isfinite(loss).to(torch.int32)
        if world>1: dist.all_reduce(finite,op=dist.ReduceOp.MIN)
        if not finite.item(): raise FloatingPointError(f"Nonfinite {role} loss at iteration {i}")
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(trainables(model),10.,error_if_nonfinite=True)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if role == "generator" and ema is not None:
            ema.update()
        for k, v in details.items():
            metrics.setdefault(k, []).append(v.detach().float())
        metrics.setdefault(role + "_grad", []).append(norm.detach().float())
        logs[role + "_steps"] = budget
        if role == "fake":
            fake_budgets.append(budget)
            fake_updates += 1
        del loss, details
    # Keep per-update nonfinite checks. Delay only logging reductions.
    packed = torch.stack([torch.stack(values).mean() for values in metrics.values()])
    if world > 1:
        dist.all_reduce(packed)
        packed /= world
    logs.update(zip(metrics, packed.tolist()))
    logs["iteration_s"] = time.perf_counter() - started
    logs["data_wait_s"] = read_time
    logs["fake_budgets"] = fake_budgets
    logs["fake_updates"] = fake_updates
    logs["student_updates"] = i + 1
    return logs


def main():
    a=parse()
    if any(s not in [1,2,4,8] for s in a.steps) or not a.steps or a.rank<1 or a.basis<1 or a.iterations<1 or a.save_every<1 or a.shift<=0 or a.final_step_size_scale<=0:
        raise ValueError("Invalid configuration")
    if not 0 <= a.ema_decay < 1 or (a.share_frozen and a.full_student):
        raise ValueError("Require 0 <= ema-decay < 1 and disable sharing for full student training")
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
    student=enable_training(student,a.rank,a.alpha,a.full_student)
    fake=enable_training(fake,a.rank,a.alpha)
    for model in (student, fake):
        model.head.curvature.fuse_projection = not a.reference_head
        if a.share_frozen:
            share_frozen_parameters(model, teacher)
        model.to(device).train()
    if a.fast_path:
        for model in (teacher, student, fake):
            model.fast_path = True
            for module in model.modules():
                if isinstance(module, TrainLoRALinear):
                    module.fast_path = True
    if world>1:
        student=DDP(student,device_ids=[local],broadcast_buffers=False,find_unused_parameters=a.full_student)
        fake=DDP(fake,device_ids=[local],broadcast_buffers=False)
    gopt=torch.optim.AdamW(trainables(student),lr=a.lr,betas=(.9,.95),weight_decay=0.)
    dopt=torch.optim.AdamW(trainables(fake),lr=a.lr,betas=(.9,.95),weight_decay=0.)
    start=0
    fake_updates=0
    ema_state=None
    if a.resume:
        data=torch.load(a.resume,map_location="cpu",weights_only=True)
        restore(student,data["student"]);restore(fake,data["fake"])
        gopt.load_state_dict(data["gopt"]);dopt.load_state_dict(data["dopt"])
        start=data["iteration"]
        fake_updates = data.get("fake_updates", start * data["args"].get("fake_steps_per_student", 1))
        if a.ema_decay and data["args"].get("ema_decay", 0.) != a.ema_decay:
            raise ValueError("Resume requires matching EMA decay")
        if a.ema_decay and rank == 0:
            ema_state=data["ema"]
        del data
    ema = TrainableEMA(unwrap(student), a.ema_decay, ema_state) if rank == 0 and a.ema_decay else None
    del ema_state
    torch.manual_seed(a.seed+rank)
    scheduler=FlowMapDiscreteScheduler(shift=a.shift,final_step_size_scale=a.final_step_size_scale)
    engine=DTR(student,teacher,fake,scheduler,a.guidance,a.context_scale,a.trajectory_weight,
               a.distribution_weight,a.dm_warmup,not a.no_mirror,
               region_weight=a.region_weight,temporal_weight=a.temporal_weight,
               batch_teacher_cfg=a.batch_teacher_cfg)
    if rank==0:
        Path(a.out).mkdir(parents=True,exist_ok=True)
        (Path(a.out)/"train_args.json").write_text(json.dumps(vars(a),indent=2))
        print("world",world,"samples",len(dataset),"student trainable",sum(p.numel() for p in trainables(student)),flush=True)
    for i in range(start,a.iterations):
        logs = train_iteration(engine, stream, gopt, dopt, i, fake_updates, a, device, world, ema)
        fake_updates = logs["fake_updates"]
        if rank==0:
            print(json.dumps({"iteration":i+1,**logs,"peak_gib":torch.cuda.max_memory_allocated()/2**30}),flush=True)
        if not a.benchmark_only and ((i+1)%a.save_every==0 or i+1==a.iterations):
            save_start = time.perf_counter()
            if rank==0: save_state(a.out,i+1,student,fake,gopt,dopt,a,ema,fake_updates=fake_updates)
            if world>1: dist.barrier()
            if rank==0:
                print(json.dumps({"checkpoint":i+1, "save_s":time.perf_counter()-save_start}),flush=True)
    if world>1: dist.destroy_process_group()

if __name__=="__main__":
    main()
