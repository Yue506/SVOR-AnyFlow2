"""Cache real video/mask conditions with exact SVOR VAE/MUSE preprocessing. No GT."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import torch
from safetensors.torch import save_file
from predict_SVOR import process_video
from anyflow_svor.io import cfg_load, encoder_pipeline, PROMPT, NEGATIVE
from anyflow_svor.data import read_manifest, resolve_path, aspect_size

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--config", default="config/wan2.1/wan_civitai.yaml")
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--size", type=int, nargs=2, default=[384,672], metavar=("H","W"))
    p.add_argument("--frames", type=int, default=49)
    p.add_argument("--dilation", type=int, default=0)
    p.add_argument("--text-embeds", help="Fixed pos/neg .pt file, bypass UMT5")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    if a.frames < 1 or (a.frames-1)%4 or any(x<=0 or x%16 for x in a.size):
        raise ValueError("frames must be 4n+1 and H,W positive multiples of 16")
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    device = torch.device("cuda",local)
    rows = read_manifest(a.manifest)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    config = cfg_load(a.config)
    fixed = None
    if a.text_embeds:
        from anyflow_svor.io import load_text_embeds
        if any("prompt" in row or "negative_prompt" in row for row in rows):
            raise ValueError("Remove per-row prompts when using --text-embeds")
        fixed = load_text_embeds(a.text_embeds, config, device)
        fingerprint = hashlib.sha256(Path(a.text_embeds).read_bytes()).hexdigest()
    pipe = encoder_pipeline(a.base, config, device, skip_text=fixed is not None)
    for index in range(rank, len(rows), world):
        row = rows[index]
        video_path = resolve_path(a.manifest, row["video"])
        mask_path = resolve_path(a.manifest, row["mask"])
        if not video_path.is_file() or not mask_path.is_file():
            raise FileNotFoundError(f"Missing video/mask in row {index}")
        h,w = row["size"] if "size" in row else aspect_size(video_path,a.size)
        frames = row.get("frames", a.frames)
        dilation = row.get("dilation",a.dilation)
        if frames<1 or (frames-1)%4 or h%16 or w%16 or min(h,w)<=0:
            raise ValueError(f"Bad shape in row {index}")
        spec = [str(video_path), str(mask_path), h,w,frames,dilation,
                row.get("prompt", PROMPT), row.get("negative_prompt", NEGATIVE),
                str(Path(a.base).resolve()), str(Path(a.config).resolve())]
        if fixed is not None:
            spec.append(fingerprint)
        digest = hashlib.sha256(json.dumps(spec,ensure_ascii=False).encode()).hexdigest()[:16]
        target = out / f"{index:08d}-{digest}.safetensors"
        if target.exists() and not a.overwrite:
            continue
        video, mask = process_video(str(video_path),str(mask_path),frames,[h,w],dilation)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            video,mask = video.to(device,torch.bfloat16),mask.to(device,torch.bfloat16)
            z0 = pipe.vace_encode_frames(video, None, masks=mask)
            m0 = pipe.vace_encode_masks(mask,None)
            z = pipe.vace_latent(z0,m0)
            if fixed is None:
                pos, neg = pipe.encode_prompt([spec[6]], [spec[7]], True, device=device)
            else:
                pos, neg = [fixed[0]], [fixed[1]]
            shape = [z0.shape[1]//2,*z0.shape[2:]]
        sample = {"vace": z[0].cpu().contiguous(), "prompt":pos[0].cpu().contiguous(),
                  "negative":neg[0].cpu().contiguous(), "latent_shape":torch.tensor(shape,dtype=torch.int64)}
        tmp = target.with_suffix(".tmp")
        save_file(sample,str(tmp))
        tmp.replace(target)
        print(f"rank={rank} cached {target.name} latent={shape}",flush=True)

if __name__ == "__main__":
    main()
