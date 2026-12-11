import json
from pathlib import Path
from torch.utils.data import Dataset
from safetensors.torch import load_file

def read_manifest(path):
    path = Path(path)
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError("Empty manifest")
    return rows

def resolve_path(path, value):
    p = Path(value)
    return p if p.is_absolute() else (Path(path).resolve().parent / p)

class ConditionDataset(Dataset):
    def __init__(self, directory):
        self.files = sorted(Path(directory).glob("*.safetensors"))
        indices=[p.name.split("-",1)[0] for p in self.files]
        if len(indices)!=len(set(indices)):
            raise ValueError("Cache contains multiple preprocessing variants for the same row; use a fresh cache directory")
        if not self.files:
            raise ValueError(f"No cached samples in {directory}")
    def __len__(self):
        return len(self.files)
    def __getitem__(self, index):
        state = load_file(str(self.files[index]))
        if set(state) != {"vace", "prompt", "negative", "latent_shape"}:
            raise ValueError(f"Bad cache {self.files[index]}")
        return state

def one_sample(items):
    if len(items) != 1:
        raise ValueError("Per-GPU batch size must be 1 (variable video shapes)")
    return items[0]

def aspect_size(video_path, max_size):
    import cv2
    import math
    cap=cv2.VideoCapture(str(video_path))
    try:
        w,h=cap.get(cv2.CAP_PROP_FRAME_WIDTH),cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    finally:
        cap.release()
    if min(w,h)<=0:
        raise ValueError(f"Unreadable source video {video_path}")
    area=max_size[0]*max_size[1]
    return [max(16,math.ceil(round(math.sqrt(area*h/w))/16)*16),
            max(16,math.ceil(round(math.sqrt(area*w/h))/16)*16)]
