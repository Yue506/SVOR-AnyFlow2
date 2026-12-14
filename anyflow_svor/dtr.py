# Adapted from NVIDIA AnyFlow2.0 anyflow/trainers/trainer_wan_anyflow2.py
# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0
"""DTR on the native SVOR conditional latent space. No clean video necessary."""
import math
import torch
import torch.nn.functional as F

def native_forward(model, x, t, condition, *, negative=False, paired=False, r=None, qt=None, qr=None):
    # Public SVOR expects BCHFW latent tensor and a list of unpadded prompt sequences.
    core = model.module if hasattr(model, "module") else model
    patch = core.patch_size
    if any(d % p for d,p in zip(x.shape[2:],patch)):
        raise ValueError(f"Latent dimensions {x.shape[2:]} incompatible with patch {patch}")
    seq_len = math.prod(d//p for d,p in zip(x.shape[2:],patch))
    kwargs = dict(x=x.to(torch.bfloat16 if x.is_cuda else torch.float32), t=t, context=[condition["negative" if negative else "prompt"]],
                  seq_len=seq_len, vace_context=condition["vace"][None],
                  vace_context_scale=condition["context_scale"])
    if paired:
        if x.shape[0] != 1 or r is not None:
            raise ValueError("Paired CFG requires a single teacher sample")
        kwargs.update(x=kwargs["x"].expand(2, -1, -1, -1, -1), t=t.expand(2),
                      context=[condition["prompt"], condition["negative"]],
                      vace_context=kwargs["vace_context"].expand(2, -1, -1, -1, -1))
    if r is not None:
        kwargs.update(r_timestep=r,query_timesteps=qt,query_r_timesteps=qr)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
        return model(**kwargs).float()

def timevec(raw, scheduler, device):
    return scheduler.apply_shift(raw.to(device)).reshape(1) * scheduler.config.num_train_timesteps

def temporal_velocity_loss(student, teacher):
    """MSE of adjacent latent-time velocity differences, [B,C,T,H,W]."""
    residual = student.float() - teacher.detach().float()
    if residual.size(2) < 2:
        return residual.sum() * 0.
    return residual.diff(dim=2).square().mean()


def region_weights(vace, latent, region_weight):
    """One SVOR condition: inactive + reactive latents followed by MUSE mask."""
    channels = 2 * latent.size(1)
    if vace.size(0) != channels + 64 or vace.shape[1:] != latent.shape[2:]:
        raise ValueError("Region weighting needs 64 aligned MUSE channels after the two VAE latents")
    coverage = vace[channels:].mean(dim=0, dtype=torch.float32).clamp_(0, 1)
    weights = (1 - coverage) + region_weight * coverage
    return weights / weights.mean()


class DTR:
    def __init__(self, student, teacher, fake, scheduler, guidance=6., context_scale=1.,
                 trajectory_weight=1., distribution_weight=1., warmup=200, mirror=True,
                 *, region_weight=1., temporal_weight=0., batch_teacher_cfg=False):
        if not math.isfinite(region_weight) or region_weight <= 0:
            raise ValueError("region_weight must be finite and positive")
        if not math.isfinite(temporal_weight) or temporal_weight < 0:
            raise ValueError("temporal_weight must be finite and >= 0")
        self.batch_teacher_cfg = batch_teacher_cfg
        self.region_weight = region_weight
        self.temporal_weight = temporal_weight
        self.student,self.teacher,self.fake,self.scheduler = student,teacher,fake,scheduler
        self.guidance,self.context_scale = guidance,context_scale
        self.trajectory_weight,self.distribution_weight,self.warmup = trajectory_weight,distribution_weight,warmup
        self.mirror = mirror
        self.carry = {}
        self.indices = {}

    def needs_condition(self, steps, role):
        return (role, steps) not in self.carry

    @torch.no_grad()
    def state(self, batch, steps, role, device):
        key = (role,steps)
        index = self.indices.get(key,0) % steps
        raw = self.scheduler.get_raw_timesteps(steps,device=device)
        if self.needs_condition(steps, role):
            if batch is None:
                raise ValueError("A new rollout needs a condition")
            index = 0
            shape = tuple(batch["latent_shape"].tolist())
            c = {k:batch[k].to(device, dtype=torch.bfloat16 if device.type=="cuda" else torch.float32) for k in ("vace","prompt","negative")}
            c["context_scale"] = self.context_scale
            if c["vace"].shape[1:] != shape[1:]:
                raise ValueError("Cached video/mask context incompatible with target latent shape")
            x = torch.randn((1,*shape),device=device,dtype=torch.float32)
        else:
            # Critical: carry the video mask/text with the rollout state, never swap condition mid-trajectory.
            x,c = self.carry[key]
        return dict(x=x,c=c,t=raw[index].reshape(1),r=raw[index+1].reshape(1),index=index,key=key)

    def student_curve(self, s, train_generator):
        t,r = s["t"],s["r"]
        q = r + torch.rand_like(t)*(t-r)
        q = q.clamp(min=torch.nextafter(r,t),max=torch.nextafter(t,r))
        scale = self.scheduler.config.num_train_timesteps
        tm,rm,qm = [self.scheduler.apply_shift(v)*scale for v in (t,r,q)]
        qm = qm.clamp(min=rm,max=tm)
        qt = torch.stack([tm,tm,qm],dim=-1)
        qr = torch.stack([rm,qm,qm],dim=-1)
        mirror = train_generator and self.mirror
        if mirror:
            mr = (t+r-q).clamp(min=torch.nextafter(r,t),max=torch.nextafter(t,r))
            mm = (self.scheduler.apply_shift(mr)*scale).clamp(min=rm,max=tm)
            qt = torch.cat([qt,torch.stack([tm,mm],-1)],-1)
            qr = torch.cat([qr,torch.stack([mm,mm],-1)],-1)
        model = self.student if train_generator else unwrap(self.student)
        with torch.set_grad_enabled(train_generator):
            pred = native_forward(model,s["x"],tm,s["c"],r=rm,qt=qt,qr=qr)
            to_r,to_q,at_q = pred[:,0],pred[:,1],pred[:,2]
            qx = s["x"] - ((tm-qm)/scale).view(1,1,1,1,1)*to_q
            # Same clean extrapolation as official DTR, using mean velocity.
            clean = qx - self.scheduler._expand_timestep(qm,qx)*to_q
            curve = dict(latents=qx,velocity=at_q,clean=clean,timestep=qm)
            if mirror:
                mx = s["x"] - ((tm-mm)/scale).view(1,1,1,1,1)*pred[:,3]
                curve["mirror"] = dict(latents=mx.detach(),velocity=pred[:,4],timestep=mm)
        return curve,to_r.detach(),((tm-rm)/scale).detach()

    @torch.no_grad()
    def distribution_inputs(self,s,curve):
        t,r=s["t"],s["r"]
        tau=(r+torch.rand_like(t)*(t-r)).clamp(min=torch.nextafter(r,t),max=torch.nextafter(t,r))
        scale=self.scheduler.config.num_train_timesteps
        start,end=self.scheduler.apply_shift(t)*scale,self.scheduler.apply_shift(r)*scale
        ts=(self.scheduler.apply_shift(tau)*scale).clamp(min=torch.nextafter(end,start),max=torch.nextafter(start,end))
        clean=curve["clean"].detach()
        noise=torch.randn_like(clean,dtype=torch.float32)
        return dict(latents=self.scheduler.scale_local_noise(clean,torch.zeros_like(ts),ts,noise),
                    timestep=ts,noise=noise,query_timestep=start,query_r_timestep=curve["timestep"].detach())

    @torch.no_grad()
    def teacher_velocity(self,s,inp):
        if self.batch_teacher_cfg and self.guidance != 1:
            both = native_forward(self.teacher, inp["latents"], inp["timestep"], s["c"], paired=True)
            cond, uncond = both.chunk(2)
            return uncond + self.guidance * (cond - uncond)
        cond=native_forward(self.teacher,inp["latents"],inp["timestep"],s["c"])
        if self.guidance==1:
            return cond
        # Sequential CFG avoids doubling activations on 48GB devices.
        uncond=native_forward(self.teacher,inp["latents"],inp["timestep"],s["c"],negative=True)
        return uncond+self.guidance*(cond-uncond)

    def fake_velocity(self,s,inp,training):
        ts=inp["timestep"]
        model=self.fake if training else unwrap(self.fake)
        return native_forward(model,inp["latents"],ts,s["c"],r=torch.zeros_like(ts),
                              qt=inp["query_timestep"][:,None],qr=inp["query_r_timestep"][:,None])[:,0]

    def distribution_loss(self,s,curve,inp):
        with torch.no_grad():
            fake=self.fake_velocity(s,inp,False)
            real=self.teacher_velocity(s,inp)
            real_score=self.scheduler.velocity_to_score(inp["latents"],inp["timestep"],real)
            fake_score=self.scheduler.velocity_to_score(inp["latents"],inp["timestep"],fake)
            conditional_score=self.scheduler.noise_to_score(inp["noise"],torch.zeros_like(inp["timestep"]),inp["timestep"])
            normalizer=(conditional_score-real_score).abs().mean(dim=(1,2,3,4),keepdim=True).clamp_min(1e-6)
            grad=torch.nan_to_num((fake_score-real_score)/normalizer)
        pos=curve["clean"].double()
        return .5*self.distribution_weight*F.mse_loss(pos,(pos-grad.double()).detach())

    def regression_terms(self, s, curve):
        weights = None
        if self.region_weight != 1.:
            weights = region_weights(s["c"]["vace"], s["x"], self.region_weight)

        def terms(query):
            pred = query["velocity"]
            target = self.teacher_velocity(s, query)
            if weights is None:
                mse = F.mse_loss(pred, target)
            else:
                mse = ((pred - target).square().mean(dim=1) * weights).mean()
            temporal = temporal_velocity_loss(pred, target) if self.temporal_weight else None
            return self.trajectory_weight * mse, temporal

        regression, temporal = terms(curve)
        if "mirror" in curve:
            other, other_temporal = terms(curve["mirror"])
            regression = .5 * (regression + other)
            if temporal is not None:
                temporal = .5 * (temporal + other_temporal)
        return regression, temporal

    def step(self,batch,steps,iteration,role,device):
        generator=role=="generator"
        s=self.state(batch,steps,role,device)
        curve,to_r,delta=self.student_curve(s,generator)
        if generator:
            regression, temporal = self.regression_terms(s, curve)
            loss=regression
            logs={"regression":regression.detach()}
            if temporal is not None:
                loss = loss + self.temporal_weight * temporal
                logs["temporal"] = temporal.detach()
                logs["temporal_weighted"] = self.temporal_weight * temporal.detach()
            if self.distribution_weight and iteration>=self.warmup:
                inp=self.distribution_inputs(s,curve)
                dm=self.distribution_loss(s,curve,inp)
                loss=loss+dm
                logs["distribution"]=dm.detach()
        else:
            inp=self.distribution_inputs(s,curve)
            target=inp["noise"]-curve["clean"].detach()
            loss=F.mse_loss(self.fake_velocity(s,inp,True),target)
            logs={"fake":loss.detach()}
        with torch.no_grad():
            next_x=(s["x"]-delta.view(1,1,1,1,1)*to_r).detach()
            self.indices[s["key"]]=s["index"]+1
            if self.indices[s["key"]] % steps:
                self.carry[s["key"]]=(next_x,s["c"])
            else:
                self.carry.pop(s["key"],None)
        return loss,logs

def unwrap(model):
    return model.module if hasattr(model,"module") else model
