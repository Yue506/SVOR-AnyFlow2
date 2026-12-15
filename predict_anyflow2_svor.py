"""Native SVOR inference with exported standalone AnyFlow2 student."""
import argparse
import json
import time
from pathlib import Path
import torch
from anyflow_svor.hetcache import inference_cache
from predict_SVOR import process_video
from anyflow_svor.io import load_model, encoder_pipeline, cfg_load, PROMPT, NEGATIVE
from anyflow_svor.data import aspect_size
from anyflow_svor.scheduler import FlowMapDiscreteScheduler
from videox_fun.utils.utils import save_videos_grid

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--base",required=True,help="Base folder for VAE/T5/tokenizer only")
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--student")
    group.add_argument("--teacher",help="Fused teacher baseline checkpoint")
    p.add_argument("--config",default="config/wan2.1/wan_civitai.yaml")
    p.add_argument("--video",required=True)
    p.add_argument("--mask",required=True)
    p.add_argument("--out",required=True)
    p.add_argument("--size",nargs=2,type=int,default=[384,672])
    p.add_argument("--fixed-size",action="store_true",help="Disable upstream aspect-ratio-preserving resize")
    p.add_argument("--frames",type=int,default=49)
    p.add_argument("--steps",nargs="+",type=int,default=None)
    p.add_argument("--teacher-guidance",type=float,default=6.)
    p.add_argument("--context-scale",type=float,default=1.)
    p.add_argument("--fps",type=int,default=30)
    p.add_argument("--dilation",type=int,default=0)
    p.add_argument("--seed",type=int,default=43)
    text = p.add_mutually_exclusive_group()
    text.add_argument("--prompt",default=PROMPT)
    text.add_argument("--text-embeds", help="Fixed pos/neg .pt file, bypass UMT5")
    p.add_argument("--reference-head", action="store_true")
    p.add_argument("--legacy-teacher-noise", action="store_true", help="Reproduce original SVOR BF16 noise")
    p.add_argument("--profile", action="store_true", help="Synchronize at stage boundaries")
    p.add_argument("--hetcache-threshold", type=float, help="Enable experimental background FFN reuse")
    p.add_argument("--hetcache-layers", type=int, default=4)
    p.add_argument("--hetcache-margin", type=int, default=1, help="Spatial margin in 16px tokens")
    a=p.parse_args()
    if a.frames<1 or (a.frames-1)%4 or min(a.size)<=0 or any(x%16 for x in a.size):
        raise ValueError("H,W multiples of 16; F=4n+1")
    device=torch.device("cuda",0)
    is_student=a.student is not None
    model,meta=load_model(a.student or a.teacher,device)
    a.steps=a.steps or ([1,2,4,8] if is_student else [20])
    cfg = cfg_load(a.config)
    if a.text_embeds:
        from anyflow_svor.io import load_text_embeds
        prompts = {"fixed_text": load_text_embeds(a.text_embeds, cfg, device)}
    else:
        prompts = {"prompt": a.prompt, "negative_prompt": NEGATIVE}
    pipe=encoder_pipeline(a.base,cfg,device,model.eval().requires_grad_(False),skip_text=bool(a.text_embeds))
    if is_student:
        if meta.get("role")!="student" or meta["basis"] is None:
            raise ValueError("Use an exported AnyFlow2 student")
        if any(s not in meta["step_choices"] for s in a.steps):
            raise ValueError("Requested step budget not trained")
        model.head.curvature.fuse_projection = not a.reference_head
        pipe.scheduler=FlowMapDiscreteScheduler(shift=meta["shift"],final_step_size_scale=meta["final_step_size_scale"])
        guide,context=1.,meta["context_scale"]
    else:
        if meta.get("role")!="teacher" or meta["basis"] is not None:
            raise ValueError("Expected fused teacher")
        guide,context=a.teacher_guidance,a.context_scale
    if not a.fixed_size: a.size = aspect_size(a.video,a.size)
    video,mask=process_video(a.video,a.mask,a.frames,a.size,a.dilation)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    for steps in a.steps:
        generator=torch.Generator(device=device).manual_seed(a.seed)
        timings = {} if a.profile else None
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        start=time.perf_counter()
        with torch.no_grad(), inference_cache(
            model, mask, steps, a.hetcache_threshold, a.hetcache_layers, a.hetcache_margin
        ) as cache_report:
            sample=pipe(**prompts, fp32_noise=not a.legacy_teacher_noise, timings=timings,
                        height=a.size[0],width=a.size[1],
                        video=video,mask_video=mask,num_inference_steps=steps,generator=generator,
                        guidance_scale=guide,context_scale=context).videos
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
        peak = torch.cuda.max_memory_allocated(device) / 2**30
        suffix = "" if not cache_report else f"_hc{a.hetcache_threshold}_l{a.hetcache_layers}_m{a.hetcache_margin}"
        save_videos_grid(sample,str(out/f"{Path(a.video).stem}_{'student' if is_student else 'teacher'}_{steps}steps{suffix}.mp4"),fps=a.fps)
        print(json.dumps({"role": "student" if is_student else "teacher", "steps": steps,
                          "seed": a.seed, "pipeline_seconds": elapsed, "peak_GiB": peak,
                          "noise": "fp32" if is_student or not a.legacy_teacher_noise else "bf16",
                          **cache_report, **(timings or {})}), flush=True)
        del sample

if __name__=="__main__":
    main()

