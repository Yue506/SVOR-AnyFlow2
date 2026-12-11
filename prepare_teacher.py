import argparse
from anyflow_svor.io import cfg_load, make_teacher, write_model

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--config", default="config/wan2.1/wan_civitai.yaml")
    p.add_argument("--lora", nargs=2, required=True)
    p.add_argument("--weight", nargs=2, type=float, default=[1., 1.])
    p.add_argument("--out", required=True)
    a = p.parse_args()
    cfg = cfg_load(a.config)
    teacher = make_teacher(a.base, cfg, a.lora, a.weight)
    write_model(teacher, a.out, shift=float(cfg.scheduler_kwargs.shift),
                extra={"role": "teacher", "lora_weights": a.weight, "lora_files": a.lora})
    print("Frozen merged teacher saved:", a.out)

if __name__ == "__main__":
    main()
