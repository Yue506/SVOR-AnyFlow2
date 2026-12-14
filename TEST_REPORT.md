# SVOR-AnyFlow2 验证报告

## 2026-12-14 F 组训练功能

云端 Python 3.12、PyTorch 2.5.1+cpu，运行 `python -m unittest discover -s tests -v`，18 项通过。新增 5 项覆盖参数默认值和非法输入、时序差分与梯度、MUSE 覆盖率及全空/全满 Mask、镜像损失和原始 MSE、共享参数小模型的完整训练循环。AdamW 状态验证 2 次 Student 更新对应 4 次 Fake 更新、2 次 EMA 更新，DM 预热按 Student 计数。

使用命令行替身截获 F0～F6 的 torchrun 参数，交给实际训练解析器核对各组配置。未启动真实 F 组训练，未验证 GPU、多卡通信、业务缓存和闪烁改善。

## 2026-12-14 通用优化

云端 Linux、Python 3.12、PyTorch 2.5.1+cpu、Diffusers 0.31.0。原始 8 项及新增 5 项测试全部通过。四个命令行入口的 --help 均能运行。

- 对照原版投影的 FP32 输出、输入和参数梯度，覆盖有无 bias、1/3/5 query。另测 CPU BF16 autocast 前向及逐帧回退。
- 使用小型 VaceWanModel 交替更新 Student 和 Fake，检查共享参数、Teacher 不变性、条件复用、原始和 EMA 导出及 EMA 状态重载。
- 验证固定文本张量格式和异常输入。使用简化 VAE、真实小模型与两个 scheduler 运行无 T5 推理，检查正负提示顺序、配对初始噪声及分段计时字段。
- 两进程 Gloo 在 TCP transport 初始化时遇到 Operation not permitted，指定回环网卡后仍失败。共享权重的多卡路径尚未验证。支持 Gloo 的环境可运行 `SHARE_FROZEN=1 PYTHONPATH=. torchrun --standalone --nproc-per-node=2 tests/ddp_smoke.py`。
- 未实测 CUDA/NCCL、业务权重、真实消除质量、速度或显存收益。尚不能判断 640 面积档 89 帧是否能开启 DMD。

## v0.1 原始验证记录

日期：2026-12-11。
上游：Xiaomi SVOR df1fe23248c46477aea665c0f116fff91184f26d；
NVIDIA AnyFlow2 4574824f514fbd34db6e67e4e80ba52dd31e254c。

云端实际运行环境：PyTorch 2.5.1+cpu、Torchvision 0.20.1+cpu、Diffusers 0.31.0、Transformers 4.46.2、Accelerate 1.1.1。无 CUDA、无真实模型权重和视频。

## 已验证

- Python 全仓库源码编译（compileall）、Shell 启动脚本语法。
- 四个新入口 --help（真实导入链）。
- 官方 Wan2.1-VACE-1.3B config.json（HF HEAD 574e6a744642ce3bee319afc31496b88bde8aac4）元设备构造：dim=1536, num_layers=30, vace_in_dim=96，原生完整 VACE transformer 参数量 2,153,972,032（没有算 VAE/UMT5）。
- 八项 CPU 小模型单元测试：
  1. 官方 basis 初始化复现原线性 head；multi-query 输出形状和梯度。
  2. 1/2/4/8 interval schedule 单调且最终到 0。
  3. 蒸馏 LoRA 合并前后数学等价（FP32）。
  4. 用实际小米 VaceWanModel 实现构造缩小模型，初始化等价，以及 generator/fake DTR backward；教师参数无梯度。
  5. 实际 native model 的 1/2/4/8 次 latent rollout 形状正确、无 NaN。
  6. 两份合成 VideoX-Fun LoRA 经官方 merge_lora 顺序融合，权重一致。
  7. 缓存 rollout 不跨样本更换 VACE 条件。
  8. Student BF16 safetensors 与 metadata 导出后严格重载；无 meta 参数、无训练期 adapter 键。

## 未验证 / 阻塞

- CPU 两进程 Gloo smoke 已尝试，但运行环境禁止创建 Gloo TCP transport（Operation not permitted）；未能实际验证 DDP 跨 rank 同步。请在集群运行 `PYTHONPATH=. torchrun --standalone --nproc-per-node=2 tests/ddp_smoke.py`。
- 没有真实官方 1.3B 基座/LoRA 权重，严格加载/融合在合成小模型上验证，真实权重需集群实跑。
- 没有 CUDA GPU，未实测 48GB 训练峰值、NCCL 28 卡、多节点性能及真实视频 VAE/T5 端到端推理。
- 未训练 Student，无法承诺 1/2/4/8 步的消除质量、时序稳定性或真实加速倍数。
- 相对 NVIDIA 官方 Wan trainer 的差异：原生 VACE 条件、纯 DDP 和本地 checkpoint、默认 rank64 内部 LoRA + dense curvature head；未移植官方 EMA/FSDP2/benchmark 自动调用。原 DTR 核心公式及 local re-noising、mirror、参数化 fake score 保留。真实 GPU 验证优先级高于扩大训练规模。

推荐在真实集群执行 README 的 17 帧单卡 smoke -> 49 帧单卡 -> 2 卡 -> 28 卡。先对比融合 Teacher 与原版推理的同 seed 结果。
