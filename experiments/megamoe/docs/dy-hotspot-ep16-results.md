# FlexBal dY Dispatch 热点路由验证

## 配置

- 对照版本 6958fdc，候选版本 9500481，均以 flexbal_train 和 Timer OFF 构建。
- 200B EP16，每卡 M4096 或 M8192，H3584、FFN1792、256 个专家、Top8、1 个共享专家。FP32 dW，clipping 10，五段 UDMA，Routed 和 Shared Gate/Up 均保存 BF16。
- 源端负载使用 flexbal-benchmark 0a726ae 的 source_hotspot.py，seed 20261224，热点专家 0–7。取每个 EP32 来源上的偶数位置 token，再将相邻两个来源合为一个 EP16 来源。每个 token 的 Top8 槽位顺序保持一致。生成物的 SHA256 和验证指标随表归档。
- 同一节点组完成候选与原版的比较。每次预热 5 轮、采样 30 轮，前反向调用前各暂停 2 ms。各 rank 的前反向先配对再取每轮最大值，以 864 TFLOP/s/卡为 MFU 名义峰值。

## 实测

| 每卡 M | 版本 | 反向主核 P50 | 反向主核 MFU | 反向 Event P50 | F+B Event P50 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4096 | 6958fdc | 5.709 ms | 57.60% | 8.422 ms | 13.352 ms |
| 4096 | 9500481 | 5.595 ms | 58.77% | 8.616 ms | 13.890 ms |
| 8192 | 6958fdc | 8.781 ms | 74.90% | 11.543 ms | 18.152 ms |
| 8192 | 9500481 | 8.590 ms | 76.56% | 11.266 ms | 17.705 ms |

四组均通过 128/128 位级检查、未拆分 dW 误差和 CPU 放置校验，逐卡主核实际间隔均超过 2 ms。前反向流水 mask 为 31/15。原始 P50/P95、MFU、实际间隔和 flags 见 [CSV](dy-hotspot-ep16-results.csv)。输入 SHA256 见 [清单](dy-hotspot-ep16-fixtures.json)。

4K 的反向主核省约 113 µs，但完整反向 Event 增约 195 µs。8K 的反向主核省约 191 µs，完整反向 Event 省约 277 µs。本报告为一次同机配对。EP32 和整网收益需要独立验证。EP32 的 32 worker 布局在基线中已有 128 行分条策略。

CPU 测试使用真实的通道映射函数，检查每行唯一搬运、每 tile 完成计数和访问顺序。测试涵盖 8、16、32、36 个逻辑 lane。
