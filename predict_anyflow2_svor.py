"""Native SVOR inference with exported standalone AnyFlow2 student."""
import argparse
import time
from pathlib import Path
import torch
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
    p.add_argument("--prompt",default=PROMPT)
    a=p.parse_args()
    if a.frames<1 or (a.frames-1)%4 or min(a.size)<=0 or any(x%16 for x in a.size):
        raise ValueError("H,W multiples of 16; F=4n+1")
    device=torch.device("cuda",0)
    is_student=a.student is not None
    model,meta=load_model(a.student or a.teacher,device)
    a.steps=a.steps or ([1,2,4,8] if is_student else [20])
    pipe=encoder_pipeline(a.base,cfg_load(a.config),device,model.eval().requires_grad_(False))
    if is_student:
        if meta.get("role")!="student" or meta["basis"] is None:
            raise ValueError("Use an exported AnyFlow2 student")
        if any(s not in meta["step_choices"] for s in a.steps):
            raise ValueError("Requested step budget not trained")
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
        torch.cuda.synchronize();start=time.perf_counter()
        with torch.no_grad():
            sample=pipe(prompt=a.prompt,negative_prompt=NEGATIVE,height=a.size[0],width=a.size[1],
                        video=video,mask_video=mask,num_inference_steps=steps,generator=generator,
                        guidance_scale=guide,context_scale=context).videos
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
        save_videos_grid(sample,str(out/f"{Path(a.video).stem}_{'student' if is_student else 'teacher'}_{steps}steps.mp4"),fps=a.fps)
        print(f"NFE={steps} pipeline_seconds={elapsed:.3f} peak_GiB={torch.cuda.max_memory_allocated()/2**30:.2f}",flush=True)

if __name__=="__main__":
    main()
