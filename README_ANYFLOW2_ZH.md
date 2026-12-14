# SVOR × AnyFlow 2.0 — 条件蒸馏（1/2/4/8 NFE）

## 训练性能对照

- `bash scripts/launch_f.sh F3 --fast-path` 在无 padding、同尺寸的单卡序列上，每次主干前向只展开一次 RoPE 网格，供 Q/K、VACE、主干和反向重算复用。保持原频率精度。FlashAttention 可跳过无 padding 的 K/V 打包，CUDA autocast 下 LoRA 可省去同精度往返转换。默认关闭。
- `--batch-teacher-cfg` 可单独追加。将正负条件合为 batch=2，减少 Teacher 调用次数，计算的分支数不变。需要更多激活显存，可能 OOM，也可能因内核变化产生浮点差异。先测普通 fast-path。
- 日志指标合并成每轮一次跨卡归约，保留各次更新的非有限值检查。rank 0 的 iteration_s 包括数据等待和优化器更新，data_wait_s 为读取缓存的主线程等待时间，save_s 单独记录落盘及同步耗时。峰值为 rank 0 累计 allocated 显存。
- 训练中途切换版本需重启进程。旧存档可加载，续训仍会重置轨迹和 RNG。

已设置 TEACHER、CACHE、OUT 后，在空闲的单机上执行以下命令。默认每种配置从同一 Teacher 启动，沿用 F3 的 1:2 更新，强制从首轮开启 DM。每组运行 16 轮，舍弃前 4 轮，比较剩余 12 轮的总时间和中位数。缓存最好提前预热。日志在 OUT 下独立的新目录，不写权重。此脚本只测吞吐，不能用来比较收敛质量。正式训练请勿使用 `--benchmark-only`。

```bash
NPROC_PER_NODE=1 SHARE_FROZEN=1 bash scripts/bench_f3.sh
# 如有显存余量，可增加 BENCH_CFG=1 同时测合批版本
```

## F 组训练

在仓库根目录设置 TEACHER、CACHE 和 OUT。CACHE 指向已生成的条件缓存，训练脚本不会重采样帧数，73 帧实验请选对应缓存。OUT 为父目录，脚本自动追加组名。每个分布式任务需独立 GPU 和 rendezvous 端口，多节点沿用 launch_train.sh 的环境变量。

```bash
export TEACHER=/shared/distill/teacher
export CACHE=/shared/distill/cache_73f
export OUT=/shared/distill/f_runs
export NPROC_PER_NODE=4
bash scripts/launch_f.sh F3
# 续训同一组。迭代次数表示目标总数。
bash scripts/launch_f.sh F3 --resume "$OUT/F3/step_0000600/training-state.pt"
```

| 组 | 采样步数 | Student / Fake 更新 | 时序权重 | DM 权重 | Basis |
|---|---|---:|---:|---:|---:|
| F0 | 1/2/4/8 | 600 / 1200 | 0 | 1 | 128 |
| F1 | 1/2/4/8 | 1500 / 3000 | 0 | 1 | 128 |
| F2 | 4 | 1500 / 3000 | 0 | 1 | 128 |
| F3 | 4 | 1500 / 3000 | 0.1 | 1 | 128 |
| F4 | 4 | 1500 / 3000 | 0.25 | 1 | 128 |
| F5 | 4 | 1500 / 3000 | 0 | 0.5 | 128 |
| F6 | 4 | 1500 / 3000 | 0 | 1 | 32 |

各组默认 region-weight=1、EMA=0.995、dm-warmup=200，每 300 次 Student 更新保存一次。额外参数放在组名之后，例如 `bash scripts/launch_f.sh F3 --share-frozen`。F1 的第 600 次存档可复用为同配置短训对照。F2～F6 推理请显式指定 `--steps 4`。这里的 F0 基于新版训练循环，不保证逐样本重现外部 E2 实验。

直接调用 train_anyflow2_svor.py 或 scripts/launch_train.sh 时，以下三个参数保留兼容默认值。

- `--fake-steps-per-student 1` 为正整数。每轮先更新一次 Student，再独立更新 N 次 Fake，各自按预算推进轨迹。预热期照常训练 Fake。EMA、存档、DM 预热和 iterations 均按 Student 计数。改变比例也会改变共享数据流和随机数的消费顺序。
- `--region-weight 1.0` 为正数。仅对 Student 速度回归加权。MUSE 的 64 个子像素通道取均值得覆盖率 m，权重为 (1−m)+m×region_weight，再除以该样本时空平均权重。完全覆盖时设 1.5 即为背景的 1.5 倍。默认走原始 MSE 路径。
- `--temporal-weight 0`（别名 `--temporal-velocity-weight`）为非负数。对 Student 与 Teacher 的速度残差沿 latent 时间轴做相邻差分，取平方均值。单时间点返回零。主查询与镜像分别计算、等权平均，复用已有 Teacher 输出。73 帧对应 19 个 latent 时间点，含 18 个差分。时序项使用全空间，不随区域权重改变。
- Student 总损失为 trajectory_weight × 区域回归 MSE + temporal_weight × 时序 MSE + 预热后的原始分布匹配项。Fake 的损失函数保持原样。
- 日志中的 temporal 和 temporal_weighted 分别为启用时的时序原值及加权值。fake、fake_grad 为轮内均值，fake_steps 为最后一次预算，fake_budgets 为全部预算。student_updates 和 fake_updates 为累计更新数。新存档记录 Fake 计数，旧版按存档中的比例推算，缺省按 1:1。续训需传回相同实验参数，轨迹和 RNG 仍按原逻辑重置。

## 通用优化（2026-12-14）

保留原 DTR 目标、CFG、步数配比和 checkpoint 参数名。已有 Student 可直接加载。

| 功能 | 入口与默认行为 |
|---|---|
| 曲率头 | 训练与推理默认先按每条样本的时间系数合成权重，再对 token 投影。逐帧时间表回退到原实现。两端都支持 `--reference-head` 对照，浮点运算顺序有变化。 |
| 轨迹缓存 | 仅新轨迹读取条件，后续区间沿用对应角色和步数的缓存。会改变固定 seed 下的样本消费顺序。每次更新后及时释放梯度。 |
| 共享冻结权重 | 训练追加 `--share-frozen`。仅限同源 LoRA 模式。三个模型的模块对象独立，仅共享冻结参数，默认关闭。 |
| EMA | 训练追加 `--ema-decay 0.999`。仅 rank 0 对 Student 可训练权重进行滑动平均。额外占用一份可训练参数的显存，并额外导出完整 `student_ema/`。默认关闭。续训要保留 EMA 时传入相同 decay。 |
| 固定文本 | 缓存与推理两端均可追加 `--text-embeds /path/text_embeds_bf16.pt`，跳过 tokenizer 和 UMT5 加载。使用相同文件并新建缓存目录。 |
| 对照推理 | `predict_anyflow2_svor.py` 默认用 FP32 抽取配对噪声，Teacher 随后转为模型精度。复现原 SVOR 时用 `--legacy-teacher-noise`。原 `predict_SVOR.py` 默认行为保持不变。 |
| 性能 | 每个步数独立重置 CUDA 峰值并输出 JSON。可加 `--profile` 同步计时，分为文本、VAE 与 MUSE 条件、初始化、去噪、解码。pipeline_seconds 不含视频文件读写和模型加载。同步会影响性能。 |

固定文本文件使用 `torch.save({"pos": pos, "neg": neg}, path)`，两个张量均为去除 padding 的浮点 T5 输出，形状分别为 `[L,4096]` 或 `[1,L,4096]`，各自长度 1～512。也支持 `prompt_embeds/negative_prompt_embeds` 和 `prompt/negative` 张量键。固定模式下请省略 manifest 中的 prompt、negative_prompt 字段以及推理参数 `--prompt`。模型目录仍需包含 VAE。

## 1. 代码来源与边界

- 小米 SVOR: https://github.com/xiaomi-research/svor, commit df1fe23248c46477aea665c0f116fff91184f26d。
- NVIDIA AnyFlow 2.0: https://github.com/NVlabs/AnyFlow/tree/main/AnyFlow2.0, commit 4574824f514fbd34db6e67e4e80ba52dd31e254c。
- 保留 Xiaomi 原始版权与 LICENSE，NVIDIA 代码见 LICENSE-ANYFLOW2 与文件内版权声明。
- 原版 AnyFlow2 的 Wan 14B T2V trainer 使用 Diffusers 0.42.1；本适配保留小米原生 VideoX-Fun VACE 和 Diffusers 0.31.0。官方 basis head 和 FlowMap scheduler 移植，DTR 训练逻辑改写为原生 VACE 条件。不是把 T2V checkpoint 当成 SVOR。
- 本 ZIP 包含核心可运行代码、配置、训练和推理工具，不包含模型权重或示例视频/网页素材。无需原 SVOR 训练代码，也无需 GT。
- 本版本默认在已融合原双 LoRA 的 backbone 上训练 rank64 的内部适配器及完整 curvature projection；导出时把蒸馏 adapter 合并进 backbone，部署不挂载原双 LoRA 或蒸馏 LoRA。训练时 Teacher、Student、Fake 三个相互独立的 transformer。仅 Student 用于部署。

## 2. 环境（L40S / 48GB）

建议 Python 3.10～3.12、PyTorch 2.5+ CUDA、与 torch 匹配的 torchvision、NCCL，安装与你们驱动匹配的 torch 后：

```bash
pip install -r requirements-distill.txt
# 强烈建议安装支持 Ada L40S 的 FlashAttention 2，或确认 PyTorch SDPA flash backend 已启用。
# 具体 CUDA wheel/编译方式取决于集群环境：
pip install flash-attn==2.7.4.post1 --no-build-isolation
```

默认 DDP 每卡 1 条视频，28 卡 global batch=28（generator / fake 各自一次更新）。
28 卡具体节点拓扑未知，所以提供通用 torchrun rendezvous 参数。
初始 LoRA 模式不是已实测 48GB 上限：先单卡 17 帧试跑，再 49 帧、2卡，最后 28 卡。
如 OOM 优先降低帧数/面积、rank 或关闭 mirror；默认禁止直接宣称 48GB 已验证。
`--full-student` 是实验选项，FP32 全参数训练可能需要额外 FSDP/ZeRO，本版不保证 48GB 可运行。
推荐用同一环境先运行：
```bash
python -m unittest discover -s tests -v
```

## 3. 准备 Teacher（只执行一次）

权重目录采用官方 SVOR 格式。base 目录包含 config.json、diffusion_pytorch_model*.safetensors、Wan2.1_VAE.pth、models_t5_umt5-xxl-enc-bf16.pth、tokenizer。两份原 LoRA 放在独立路径。

```bash
export BASE=/shared/models/Wan2.1-VACE-1.3B
export TEACHER=/shared/distill/teacher
python prepare_teacher.py --base "$BASE" \
  --lora /shared/models/remove_model_stage1.safetensors /shared/models/remove_model_stage2.safetensors \
  --weight 1 1 --out "$TEACHER"
```

严格校验 base tensor 与 LoRA key/shape，然后调用小米官方 merge_lora 顺序融合。若发现缺失键或非公开 VideoX-Fun LoRA 格式立即报错，不猜测映射。当前不支持含文本编码器 LoRA 的私有 checkpoint；官方 SVOR transformer LoRA 是适配目标。
融合后 Teacher 只保存 transformer，T5/VAE 仍用 base。
推荐先用原版 predict_SVOR.py 与已融合 teacher 做同 seed 对照，确认模型身份。融合 Teacher 可用 predict_anyflow2_svor.py --teacher "$TEACHER" --steps 20 --legacy-teacher-noise（其余输入参数同 Student）。

## 4. 训练数据（无 GT）

每行一条 JSONL，视频与 mask 需帧级对应、0=背景/255=待消除区域。
路径可绝对，也可相对 JSONL 所在目录。
示例：
```json
{"video":"videos/0001.mp4","mask":"masks/0001.mp4"}
{"video":"videos/0002.mp4","mask":"masks/0002.mp4","prompt":"Remove the target and fill the content appropriately","frames":49,"dilation":0}
```
默认使用官方 prompt 与 negative prompt。支持每条记录指定 size: [H,W]、frames、dilation、prompt、negative_prompt。未显式指定 size 时按照官方面积预算保留原视频长宽比、16 对齐。49 帧=13 latent frames。对于 shorter clips，沿用官方末帧补齐；请保证 source/mask 对齐。不要把评测样本混入训练集。

```bash
python scripts/make_manifest.py --videos /data/videos --masks /data/masks --out /shared/distill/train.jsonl
export MANIFEST=/shared/distill/train.jsonl
export CACHE=/shared/distill/cache_49f
python prepare_conditions.py --base "$BASE" --manifest "$MANIFEST" --out "$CACHE" --size 384 672 --frames 49 --dilation 0
```

缓存通过小米官方 process_video、VACE VAE 编码和 MUSE mask encoding 产生，保存 [96,F,H,W] VACE 条件、正/负文本 embedding 和 latent shape。无 pseudo GT，无 Teacher 视频预生成。384×672×49 的单条 BF16 VACE 条件约 10 MiB（未计文本与文件头），大数据集需规划共享盘。缓存避免训练中常驻 UMT5 / VAE。可使用 launch_cache.sh 在多卡多节点并行生成；并行时按 global rank 自动分片，无需 NCCL。
cache 目录只用于一套预处理参数，修改数据或配置时使用新目录。

## 5. 蒸馏训练

快速试跑时先使用 17 帧 cache、至少两个样本：
```bash
python train_anyflow2_svor.py --teacher "$TEACHER" --cache /shared/distill/cache_17f \
  --out /shared/distill/smoke --iterations 3 --save-every 3 --dm-warmup 0 --basis 16 --rank 8
```

正式训练：
```bash
export OUT=/shared/distill/run01
# 例：7 节点 × 4 张 L40S = 28 张，并非假定你的实际节点布局。
export NNODES=7 NPROC_PER_NODE=4
export MASTER_ADDR=10.0.0.1 MASTER_PORT=29500
# 各节点分别设置 NODE_RANK=0..6，同一 master 地址。
export NODE_RANK=0
bash scripts/launch_train.sh
```
单节点 28 卡（若真实硬件如此）则设置 NNODES=1 NPROC_PER_NODE=28 NODE_RANK=0。
`--steps 1 2 4 8 --iterations 5000 --lr 5e-5 --rank 64 --alpha 64 --basis 128 --guidance 6 --shift 5 --final-step-size-scale .3 --dm-warmup 200` 为建议初值，非最优实测。
默认采样各预算等概率。每种角色、步数的 rollout 缓存保留其原始 VACE/text 条件；绝不会把下一批 mask 混到上一条轨迹中。Student 在区间 [t,r] 的连续 query 预测平均 velocity 与点 velocity；沿同一个 on-policy state 做 teacher CFG velocity regression 与 score distribution matching。Fake score 训练保留官方区间条件和 clean extrapolation；generator 梯度不进入教师或 fake。原官方 mirror regression 可用 --no-mirror 关闭。
注意：这里是对官方 WanAnyFlow2Trainer 的条件版移植，不是官方已验证的 VACE release。原 T2V 14B 的权重和脚本不可直接运行在本模型。

Checkpoint 每 250 iteration 保存一个目录：
- student/model.safetensors + metadata.json：部署独立模型（BF16）。
- training-state.pt：继续训练所需的 adapter / head 参数及 optimizer。
恢复：同配置追加 --resume /path/step_0000250/training-state.pt。恢复迭代和 optimizer，rollout 与数据流/RNG 重置，不保证位级重现。默认导出当次 Student 参数，可选 EMA 另存。
请按显存/速度设置保存频率，导出完整模型可能占数 GB/次。

## 6. 推理

```bash
python predict_anyflow2_svor.py --base "$BASE" \
  --student "$OUT/step_0005000/student" --video /data/test/v.mp4 --mask /data/test/m.mp4 \
  --out /shared/distill/results --size 384 672 --frames 49 --steps 1 2 4 8 --fps 30 --dilation 0
```
默认四个预算使用同一 seed、CFG=1、相同条件和预处理。原版 predict_SVOR.py 仍可用原始 LoRA 作为 baseline；Student 推理不需要两份原 LoRA，只需要导出模型 + 公共 VAE/T5/tokenizer。
训练与推理必须使用一致的 scheduler shift、final step scale、context_scale、mask dilation 与视频输入规范；Student metadata 保存并检查前三项。
Student 输出仅有一次基座 forward/NFE，不含 Teacher / Fake Score。1 NFE 能否达到可用质量需真实测试；不承诺 40× 端到端加速。
对比同一 input/mask/prompt/seed 的 Teacher 20 step CFG6，记录 1/2/4/8 NFE、pipeline 时间、peak 显存、主观消除完整性、mask 外背景保持、闪烁、运动及阴影残留，必要时使用小米 PROVE benchmark，只用独立测试集。

## 7. 修改文件

- anyflow_svor/curvature.py: NVIDIA basis head 与共享时间系数的投影优化。
- anyflow_svor/scheduler.py、time_weight_util.py: NVIDIA scheduler 移植，兼容旧 diffusers。
- anyflow_svor/dtr.py: 条件 DTR（teacher、student、fake 携带同一 VACE context）。
- anyflow_svor/model.py: 原生 SVOR head 改造、训练期 LoRA 与合并导出。
- anyflow_svor/io.py、data.py: 模型载入、缓存、严格校验。
- videox_fun/models/vace_transformer3d.py: 接收区间 query，输出普通/多 query latent。
- videox_fun/pipeline/pipeline_SVOR.py: 仅 AnyFlow2 模型走 interval sampler，原教师路径保留。
- prepare_teacher.py、prepare_conditions.py、train_anyflow2_svor.py、predict_anyflow2_svor.py: 四个完整入口。
- tests/test_core.py: CPU 合成小模型验证。

## 8. 验证边界

本适配没有实际 1.3B 权重、真实视频或 CUDA 卡以运行生产级训练。必须先执行短视频单卡 smoke，确认 all losses / grad finite、LoRA 合并正确、MUSE 条件形状匹配、保存/重载成功，然后扩至 28 卡。
具体云端测试结果见 TEST_REPORT.md。任何真实视频效果和 L40S 峰值显存都需要实测。
