"""Create a JSONL manifest by matching stems in video and mask directories."""
import argparse
import json
from pathlib import Path

EXTS={".mp4",".mov",".avi",".mkv",".webm",".m4v"}
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--videos",type=Path,required=True)
    p.add_argument("--masks",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--mask-suffix",default="")
    a=p.parse_args()
    def files(folder):
        result={}
        for path in sorted(folder.iterdir()):
            if path.is_file() and path.suffix.lower() in EXTS:
                if path.stem in result: raise ValueError(f"Duplicate stem {path.stem}")
                result[path.stem]=path.resolve()
        return result
    videos,masks=files(a.videos),files(a.masks)
    missing=[v for v in videos if v+a.mask_suffix not in masks]
    if missing: raise ValueError(f"Missing masks for {len(missing)} videos: {missing[:20]}")
    if not videos: raise ValueError("No videos found")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("w") as f:
        for stem,v in videos.items():
            f.write(json.dumps({"video":str(v),"mask":str(masks[stem+a.mask_suffix])},ensure_ascii=False)+"\n")
    print(f"{len(videos)} pairs -> {a.out}")
if __name__=="__main__": main()
