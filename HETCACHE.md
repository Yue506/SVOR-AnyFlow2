# SVOR 遮罩感知 FFN 缓存实验

参考 [HetCache, CVPR 2026](https://arxiv.org/abs/2603.24260)。本分支验证一个更小的问题：少步蒸馏后，在保留全局注意力的条件下，背景 FFN 是否还有值得利用的跨步冗余？

## 实现边界

- 只在 predict_anyflow2_svor.py 显式提供 --hetcache-threshold 时启用。模型权重、训练、VACE 条件分支、注意力、位置编码、时间门控和曲率头保持原样。仅支持单设备、单视频、无填充的原生 Wan 网格。一次请求独占模型，禁止并发或在包装期间导出。
- 对预处理后的 mask 做 16×16 最大池化，首帧单独保留，后续每四帧取并集。默认向空间扩一格、时间前后各扩一格。保护区始终刷新。1/2 步、空遮罩和全保护区直接绕过。
- 默认取中间四层。在所选第一层的调制后 FFN 输入每隔 32 通道采样，用相对 L1 距离逐 token 比较最近全算步。CFG 两路取最大漂移，各自保存输出。所有选中层共享刷新索引。未刷新的位置沿用上次全算的 FFN 输出，当前时间门控仍重新计算。
- 首尾全算，最多连续一次局部刷新。需刷新比例达到 90% 时全算。没有实现论文的整步跳过、聚类、注意力相关性筛选或 EMA。探针可能漏掉深层变化，保护区也可能通过后续注意力间接受到影响。
- 缓存常驻量约为 层数 × CFG批量 × token数 × 隐藏维度 × 元素字节数，另有探针和临时张量。动态索引会触发同步。长序列注意力占比高时可能更慢。

## 同输入对照

在仓库根目录设置 BASE、STUDENT、VIDEO、MASK、EMBEDS 环境变量。示例阈值仅用于扫参，先确认导出模型支持 4 步和 8 步。按实际训练尺寸和帧数修改。

```bash
set -eo pipefail
args=(--base "$BASE" --student "$STUDENT" --video "$VIDEO" --mask "$MASK"
      --text-embeds "$EMBEDS" --frames 49 --size 384 672 --steps 4 8
      --seed 43 --profile --out runs/hc)
python predict_anyflow2_svor.py "${args[@]}" | tee baseline.log
for d in 0.1 0.25 0.5; do
  python predict_anyflow2_svor.py "${args[@]}" --hetcache-threshold "$d" \
    --hetcache-layers 4 --hetcache-margin 1 | tee "hc-$d.log"
done
```

Teacher 可替换为 --teacher "$TEACHER" --steps 20 并移除 Student 参数和原步数。不同视频使用独立目录。每组预热后重复至少三次，交替顺序，记录 pipeline_seconds 中位数、去噪时间、peak_GiB 和 hetcache.events。tokens 为每个选中 FFN 实际重算的序列长度，不代表全模型 FLOPs。若全是 full，先看遮罩占比和阈值。单独对比小目标、快速移动、触边和大遮罩，逐帧检查残留、接缝和闪烁。出现质量回退或无端到端收益时关闭开关。未完成实卡验证。

CPU 单测可运行 python -m unittest discover -s tests -p test_hetcache.py -v。
