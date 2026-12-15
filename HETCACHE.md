# SVOR × AnyFlow2 推理消融 H1–H6

参考 [HetCache, CVPR 2026](https://arxiv.org/abs/2603.24260)。本分支是适配 SVOR 的实验实现。H3、H4 使用近似探针，未复现论文的全部设置及 EMA 更新。H6 指跨视频时间位置的 K/V 合并。训练、权重、VACE 分支和采样器保持原样。所有开关默认关闭。

## 运行

在仓库根目录按 README_ANYFLOW2_ZH.md 配置环境。以下路径用自己的模型和输入替换。只选导出模型支持的步数，尺寸和帧数与训练约定一致。

```bash
export BASE=/models/base STUDENT=/models/student EMBEDS=/models/text_embeds_bf16.pt
export VIDEO=/data/example.mp4 MASK=/data/mask.mp4 OUT=runs/example
export STEPS="4 8"
DRY_RUN=1 bash scripts/ablate_hc.sh --frames 49 --size 384 672
bash scripts/ablate_hc.sh --frames 49 --size 384 672

# 单次组合，去掉全部 --hN 即可跑 baseline
python predict_anyflow2_svor.py --base "$BASE" --student "$STUDENT" \
  --video "$VIDEO" --mask "$MASK" --text-embeds "$EMBEDS" --out "$OUT/pair" \
  --frames 49 --size 384 672 --steps 4 --profile --seed 43 \
  --h2 --h3 --h5 --hc-keep 0.4 --hetcache-layers 4

# 使用融合 Teacher 时
unset STUDENT
export TEACHER=/models/teacher STEPS=20 OUT=runs/example_teacher
bash scripts/ablate_hc.sh --frames 49 --size 384 672
```

不使用固定文本时取消 EMBEDS，并从单次命令移除 --text-embeds。批量脚本启动 15 个独立进程，按组保存视频和 run.log。每次重复或换视频请换 OUT，同目录同名输出会覆盖。脚本额外参数只传各组共用的设置，单独的 H 开关请在单次命令中使用。

## 开关与计算范围

| 开关 | 功能 | 单开效果 |
|---|---|---|
| --h1 | 在选中层对刷新位置压紧计算 FFN，其他位置复用前一全算步输出 | 按相对漂移排序 |
| --h2 | 全量投影和 RoPE 后压紧 Q，复用未选中位置的注意力输出 | 保留全部 K/V，除非启用 H6 |
| --h3 | uniform 均匀抽样、attention 相关性、cluster 相关性加球面 K-Means | 单开记录候选数量，搭配 H1/H2 执行 |
| --h4 | 比较相邻步下采样 latent 的相对 L1，取 CFG 最大值并累加，足够小时复用上一全算步输出 | 跳过整次模型调用，仍执行当前 scheduler 更新 |
| --h5 | 使用压缩前 Mask 变化、占用率和共同可见背景帧差，提升运动路径附近的刷新优先级 | 单开记录统计，影响 H1/H2 的排序和 H6 候选资格 |
| --h6 | 保留首帧，对 T1/T2、T3/T4 等相邻时间片同位置的背景 K/V 做成对均值合并 | 可用于单步，所有 Q 保留，除非启用 H2 |

H1/H2/H3/H5 共享第一选中层的归一化调制输入，每隔 32 通道取样。H3 在全算步抽取 ROI Query 和部分头计算相关性，下次局部刷新时使用缓存分数，cluster 在当前条件分支背景特征上迭代三次，按簇内相对排名分配固定总预算。H5 把归一化运动分数加到排序分数上，不改变核心保护区。uniform 与 H5 同开时由运动分数决定排序。H3 的相关性衡量背景作为 K/V 的参考价值，对 Query 刷新价值只是代理指标。

首帧独立，其余每四帧取 Mask 并集，空间以 16×16 像素为格。H1/H2 保护目标和时空邻域，首尾步全算，局部刷新后强制重新建立锚点。空遮罩、全保护或 1/2 步时不做 H1/H2 局部刷新。H4 不受空间保护约束，首尾不跳，跳过后清空局部缓存。H6 允许在首尾步压缩，按共同可见区域 RGB 变化和 RoPE 后采样 Key 的相似度筛选，两路 CFG 必须同时通过。全算步在日志中表示未发生 H1/H2/H4 复用，是否压缩 K/V 另看 kv。

## 参数与日志

| 参数 | 默认值 | 含义 |
|---|---:|---|
| --hetcache-layers / --hetcache-margin | 4 / 1 | 主干中间连续层数和空间保护格数，时间保护固定前后各一格 |
| --hc-keep | 0.4 | 保护区外重算比例，向上取整，设 1 禁用局部复用 |
| --hetcache-threshold | 未设 | 有 H1/H2 时额外强制高漂移位置刷新，可能超过预算。无任何 H 开关时保持上一版 FFN 实验行为 |
| --hc-selector / --hc-clusters / --hc-probes | cluster / 8 / 16 | H3 策略、簇数、最大 ROI 查询数 |
| --hc-reuse / --hc-max-reuse | 0.05 / 1 | H4 累积漂移阈值、最大连续跳步 |
| --hc-partial-limit | 未设 | H4 高于此值时禁用局部刷新，例如与 0.05 搭配设 0.075 |
| --hc-motion / --hc-similarity | 0.04 / 0.95 | H6 的 RGB 运动上限和 Key 余弦相似度下限 |
| --hc-no-mass | 关闭 | H6 默认用扩展点积通道对合并项加 log(2)，此开关关闭补偿 |

每个预算输出 JSON，记录 pipeline_seconds、peak_GiB、分阶段计时及 hetcache.config、backbone_calls、events。mode 为 full、partial 或 reuse。selected 包含保护区，q_tokens 和 ffn_tokens 为单个选中层的实际计算长度，kv 按被包装层顺序记录。未包装模块没有对应计数。H6 合并不改变 NFE。输出名包含开关和配置摘要。

## 验证建议与限制

- 仅单设备、单视频、未填充网格、全局双向注意力、eager eval，允许批内双路 CFG。包装期间独占模型，不并发、不导出。旧版 --hetcache-threshold 单开路径和新版 --h1 的探针位置不同。
- 比较 H3/H5 时固定 keep，关闭额外漂移保护，核对 selected。H4 需加相同实际 Backbone 调用次数的原生少步对照。H6 用 --hc-no-mass 对照。各组同输入同 seed，预热后重复并取中位数，同时看遮罩内残留、边界、闪烁和背景漂移。
- H1/H2 每层各缓存一份完整输出。索引、聚类、CPU 运动预处理、设备同步及补偿增加的头维度可能抵消收益。若后端不支持扩展头维度，先用 --hc-no-mass。未验证 GPU FlashAttention、真实权重、手机算子和画质。H4 对少步模型风险尤其高。
- CPU 测试运行 python -m unittest discover -s tests -p 'test_h*.py' -v。测试覆盖所有开关组合、CFG、异常恢复、权重补偿及预算约束。
