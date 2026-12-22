# FlexBal 副本通信分析

用已有训练报告和原始 Timer 统计副本权重预取、FP32 dW 归主，以及它们与 dX、重传 X 的重叠。离线解析只需要 Python 3.10+ 和本仓源码。无需导入 torch、安装训练包或访问 NPU。独立计算回放见 [MatmulBench](../matmulbench/README.md)，五段通信回放见 [CommBench](../commbench/README.md)。

## 复算

从仓库根目录运行。每次指定新的输出文件。省略 `--out` 时输出 JSON 到标准输出。

```bash
python -B -m experiments.megamoe.tests.flexbench perf-dir --phase off --out perf.json
python -B -m experiments.megamoe.tests.flexbench timer-dir --phase both --out traffic.json
python -B -m experiments.megamoe.tests.flexbench timer-dir --phase backward --ranks 0 3 --out subset.json
python -B -m unittest experiments.megamoe.tests.flexbench.test_flexbench
```

- 每个目录放一份 [训练脚本](../w8a8/run_flexbal_training.py) 的 `report.json`。解析打点时，另需同次采集的 `timer/rank_<r>_<forward|backward>_time.bin`，也可放在报告同级，支持单文件 gzip。每个 rank 和阶段只留一份。不要混用不同轮次的报告与打点。
- 支持完整融合共享专家、X 重传、FP32 dW、每卡物理槽为原生专家数两倍的副本布局。校验全 rank 的放置、8 项输出检查和 4 个 dW 的实际 dtype。打点分析要求 H、F 均按 256 对齐、原始条带和归主事件完整、`timer_exact` 通过。只支持当前拉取式协议，不覆盖 owner push。若精度、配对、覆盖检查失败，先检查捕获是否截断或协议是否变化。
- `--phase` 默认 `backward`。`--ranks` 只筛选打点，`partial=true` 表示该阶段字节量只覆盖所选卡。主核指标始终使用全 rank。缺失区间不填零。若仅需运行报告和主核指标，使用 `--phase off`。

## 采集示例

沿用训练环境和原多机启动参数。以下示例是 EP32 的四机配置。四台均设好本机 `NODE_RANK`、同一 `MASTER_ADDR`、`MASTER_PORT`、冻结的 `ROUTES` 路径和本轮新的共享输出目录 `OUT`。先用 Timer 关闭、支持同流同步的 Perf 包跑性能。再用同提交的 Timer 包，另换输出目录，在末尾追加 `--timer --skip performance`，只做校验和采集。

```bash
torchrun --nnodes 4 --nproc-per-node 8 --node-rank "$NODE_RANK" \
  --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT" \
  experiments/megamoe/tests/w8a8/run_flexbal_training.py \
  --seq 4096 --hidden 3584 --ffn 1792 --topk 8 --expert-per-rank 8 \
  --flexbal --flexbal-proportional --flexbal-planner device --fuse-shared-and-redispatch \
  --routes "$ROUTES" --max-recv-tokens 78080 --weight-quant 2d \
  --topk-weight-dtype bf16 --weight-grad-dtype fp32 --swiglu-limit 10 \
  --save-gmm1-output bf16 --shared-gmm1-save-type bf16 \
  --forward-dispatch udma --forward-combine udma --backward-redispatch udma \
  --backward-dispatch udma --backward-combine udma \
  --kernel-benchmark device --warmup 5 --loops 30 --output "$OUT"
```

## 指标解释

1. 对照前核对路由文件、输入种子、节点及顺序、容量、开关、`shape`、`plan` 和 `outputs_sha256`。输出摘要由逐 rank 的原始输出摘要按 rank 排序再哈希得到。各自报告通过精度检查仍需单独确认跨版本一致性。
2. `kernel` 仅在报告含设备同步的主核计时时生成。每轮先取全部 rank 的最大值，再取 P50 和最近秩 P95。配对先同轮同 rank 相加。前向有效 FLOPs 为每卡 `6 × M × H × F × (TopK + 1)`，反向两倍，配对三倍。默认峰值 864 TFLOP/s，可用 `--peak` 改。正式比较使用 Perf 包的报告，完整 Event 另看原测量。
3. `payload_bytes` 统计发往所选 rank 的逻辑有效字节，含柜内或机内的副本传输。前向 W1/W2、反向 W1ᵀ/W2ᵀ 按矩阵、物理槽和 256 行条带去重，计 MXFP8 数据和 scale。dW1/dW2 按最终 128×256 FP32 tile、活跃来源和 GET 掩码计数，多源同一 tile 可同时使用 GET、MTE。空来源无负载。`udma_pct` 分矩阵计算 GET 字节占比。这里不含协议开销，不能直接当作网口吞吐。
4. 每卡 `union_us` 合并同类并发区间，`end_us` 相对该卡最早的主核起点。`weight_inflight` 从同核同队列首次发起至回收结束，`owner_pending` 仅计可配对的异步归主提交结束到 SUM 开始，`owner_get_service` 计带 GET 的 SUM 区间，`x_inflight` 从 X 提交开始到等待结束。`overlap_us` 取这些区间与 X、dX PUT 或 quiet 的同卡交集。重叠只能揭示可能的竞争，需结合相同配置的 Perf 结果和末次完成时间判断影响。
