"""Checkpoint I/O and exact public SVOR model loading."""
import json
import inspect
from pathlib import Path
from types import SimpleNamespace
import torch
from safetensors.torch import load_file, save_file
from omegaconf import OmegaConf
from accelerate import init_empty_weights
from videox_fun.models import VaceWanModel, AutoencoderKLWan, WanT5EncoderModel
from videox_fun.pipeline import SVORPipeline
from videox_fun.utils.lora_utils import merge_lora
from videox_fun.utils.utils import filter_kwargs
from transformers import AutoTokenizer
from diffusers import FlowMatchEulerDiscreteScheduler
from .model import install_head, merged_state_dict

PROMPT = "Remove the target and fill the content appropriately"
NEGATIVE = "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"

def cfg_load(path):
    return OmegaConf.load(path)

def construct_native(config):
    valid = set(inspect.signature(VaceWanModel.__init__).parameters) - {"self"}
    return VaceWanModel(**{k:v for k,v in config.items() if k in valid})

def native_base(root, cfg):
    folder = Path(root) / cfg.transformer_additional_kwargs.get("transformer_subpath", "./")
    config = json.loads((folder / "config.json").read_text())
    mapping = cfg.transformer_additional_kwargs.get("dict_mapping", {})
    for native_key, source_key in mapping.items():
        if source_key in config:
            config[native_key] = config[source_key]
    with init_empty_weights():
        model = construct_native(config)
    single = folder / "diffusion_pytorch_model.safetensors"
    binary = folder / "diffusion_pytorch_model.bin"
    if single.exists():
        state = load_file(str(single))
    elif binary.exists():
        state = torch.load(binary,map_location="cpu",weights_only=True)
    else:
        shards = sorted(folder.glob("diffusion_pytorch_model-*.safetensors"))
        if not shards:
            raise FileNotFoundError(f"No native transformer weights in {folder}")
        state = {}
        for shard in shards:
            part = load_file(str(shard))
            if state.keys() & part.keys():
                raise ValueError(f"Duplicate checkpoint keys in {shard}")
            state.update(part)
    model.load_state_dict(state,strict=True,assign=True)
    del state
    return model.to(dtype=torch.bfloat16)

def make_teacher(root, cfg, loras, weights):
    if len(loras) != 2 or len(weights) != 2:
        raise ValueError("Exactly two original SVOR LoRAs and weights are required")
    model = native_base(root, cfg).cpu().eval()
    pipe = SimpleNamespace(transformer=model)
    for path, weight in zip(loras, weights):
        state = load_file(str(path))
        if any(k.startswith("lora_te") for k in state):
            raise ValueError("Text-encoder LoRA detected: condition encoder must also be merged; unsupported in this version")
        if not state or not all(k.startswith("lora_unet_") for k in state):
            raise ValueError(f"Unexpected LoRA format: {path}; expected public SVOR VideoX-Fun format")
        layers = {"lora_unet_" + name.replace(".", "_"): module
                  for name,module in model.named_modules() if hasattr(module,"weight")}
        groups = {}
        for key,value in state.items():
            name,element = key.split(".",1)
            groups.setdefault(name,{})[element] = value
        for name, entries in groups.items():
            if name not in layers or not {"lora_up.weight","lora_down.weight"} <= entries.keys():
                raise ValueError(f"Unmatched or incomplete LoRA layer: {name}")
            up,down=entries["lora_up.weight"],entries["lora_down.weight"]
            if up.shape[1]!=down.shape[0] or tuple(layers[name].weight.shape[:2])!=(up.shape[0],down.shape[1]):
                raise ValueError(f"LoRA shape mismatch: {name}")
        # Official merge, exact order and scaling.
        pipe = merge_lora(pipe, str(path), float(weight), state_dict=state, transformer_only=True)
    return pipe.transformer.requires_grad_(False)

def write_model(model, folder, *, basis=None, shift=5., final_step_scale=0.3, extra=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    state = merged_state_dict(model)
    tmp = folder / "model.tmp.safetensors"
    save_file(state, str(tmp))
    tmp.replace(folder / "model.safetensors")
    meta = {"format_version": 1, "model_config": {k:v for k,v in dict(model.config).items() if not k.startswith("_")}, "basis": basis,
            "shift": shift, "final_step_size_scale": final_step_scale, **(extra or {})}
    tmp = folder / "metadata.tmp.json"
    tmp.write_text(json.dumps(meta, indent=2, default=list))
    tmp.replace(folder / "metadata.json")

def load_model(folder, device="cpu", *, basis=None, shift=None):
    folder = Path(folder)
    meta = json.loads((folder / "metadata.json").read_text())
    # Avoid allocating a complete FP32 model before assigning checkpoint tensors.
    with init_empty_weights():
        model = construct_native(meta["model_config"])
    state = load_file(str(folder / "model.safetensors"))
    if meta["basis"] is not None:
        # Assign plain head first, then build actual learned head on CPU.
        # Meta linear can be replaced via assign=True after head structure creation.
        install_head(model, meta["basis"], meta["shift"])
    model.load_state_dict(state, strict=True, assign=True)
    del state
    if basis is not None:
        if meta["basis"] is not None:
            raise ValueError("Cannot reinitialize trained continuous head")
        install_head(model, basis, shift)
    return model.to(device), meta

def load_text_embeds(path, cfg, device):
    """Read unpadded positive and negative T5 outputs for one fixed prompt pair."""
    data = torch.load(path, map_location="cpu", weights_only=True)
    def read(keys):
        value = next((data[k] for k in keys if k in data and torch.is_tensor(data[k])), None)
        if value is None:
            raise ValueError(f"Expected a tensor under one of {keys}")
        if value.ndim == 3 and value.shape[0] == 1:
            value = value[0]
        config = cfg.text_encoder_kwargs
        if (value.ndim != 2 or not 0 < value.size(0) <= config.text_length
                or value.size(1) != config.dim or not value.is_floating_point()
                or not torch.isfinite(value).all()):
            raise ValueError(f"Invalid text embedding for {keys[0]}")
        return value.to(device=device, dtype=torch.bfloat16).contiguous()
    return (read(("pos", "prompt_embeds", "prompt")),
            read(("neg", "negative_prompt_embeds", "negative")))


def encoder_pipeline(root, cfg, device, transformer=None, *, skip_text=False):
    root = Path(root)
    vae = AutoencoderKLWan.from_pretrained(
        str(root / cfg.vae_kwargs.get("vae_subpath", "vae")),
        additional_kwargs=OmegaConf.to_container(cfg.vae_kwargs)).to(device=device, dtype=torch.bfloat16).eval()
    tokenizer = text = None
    if not skip_text:
        tokenizer = AutoTokenizer.from_pretrained(str(root / cfg.text_encoder_kwargs.get("tokenizer_subpath", "tokenizer")))
        text = WanT5EncoderModel.from_pretrained(
            str(root / cfg.text_encoder_kwargs.get("text_encoder_subpath", "text_encoder")),
            additional_kwargs=OmegaConf.to_container(cfg.text_encoder_kwargs), low_cpu_mem_usage=True).to(device=device, dtype=torch.bfloat16).eval()
    scheduler = FlowMatchEulerDiscreteScheduler(**filter_kwargs(FlowMatchEulerDiscreteScheduler, OmegaConf.to_container(cfg.scheduler_kwargs)))
    pipe = SVORPipeline(tokenizer=tokenizer, text_encoder=text, vae=vae, transformer=transformer, scheduler=scheduler)
    vae.requires_grad_(False)
    if text is not None:
        text.requires_grad_(False)
    return pipe
