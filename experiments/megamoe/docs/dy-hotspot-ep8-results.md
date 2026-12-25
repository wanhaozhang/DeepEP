# FlexBal EP8 source-rank 热点路由验证

## 配置

- 2026-12-24，单机 8 张 Ascend 950DT，同机依次测 8K 原版、8K 候选、4K 原版、4K 候选。原版 `6958fdc6`，候选 `95004819`，两版均使用 `flexbal_train` 和 Timer OFF。
- 200B 单层 MoE，H3584、FFN1792、256 个路由专家、Top8、每卡 32 个本地专家和 1 个共享专家。MXFP8 W8A8、BF16 master、FP32 dW、FP32 TopK 权重、canonical 布局、clipping 10、五段 UDMA。实测前反向 transport flags 为 15607 / 2732815，流水 mask 为 31 / 15。
- EP32 源路由来自 [flexbal-benchmark 0a726ae](https://github.com/wanhaozhang/flexbal-benchmark/tree/0a726aeec248bc151089602a7f57fdea2d2dbf58) 的 `source_hotspot.py`，seed 20261224，热点专家 E0–E7。取每个源 rank 上索引 0、4、8 等位置的 token，再按源 rank 顺序每四组拼接为一个 EP8 源 rank。转换为 `np.ascontiguousarray(original[:, ::4, :]).reshape(8, original.shape[1], 8)`，保留 Top8 槽位顺序和 `int32` dtype。转换前后的 NPY 哈希、容量与 CPU 规划预期见[路由清单](dy-hotspot-ep8-fixtures.json)。
- 每个版本预热 5 轮、采样 30 轮。每轮取 8 卡最大值，配对先在同一 rank 上组合前反向，再取 8 卡最大值。MFU 按每卡 864 TFLOP/s 名义峰值计算，包含共享专家有效计算。完整 Event 包含调用开销，统计窗口避开显式间隔。

## P50 实测

| 每卡 token | 版本 | 主核前向 ms / MFU | 主核反向 ms / MFU | 完整前向 Event ms | 完整反向 Event ms | 完整 F+B Event ms |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 8192 | 6958fdc6 | 4.433 / 74.17% | 11.646 / 56.47% | 8.781 | 16.190 | 24.967 |
| 8192 | 95004819 | 4.452 / 73.86% | 11.676 / 56.32% | 8.898 | 17.367 | 26.239 |
| 4096 | 6958fdc6 | 2.535 / 64.85% | 7.948 / 41.37% | 6.875 | 12.558 | 19.442 |
| 4096 | 95004819 | 2.554 / 64.36% | 8.066 / 40.77% | 6.951 | 12.579 | 19.508 |

四组均通过 64/64 逐位门禁、放置及归主校验。实测最短 kernel 间隔为 8.365 ms，低于 2 ms 的样本为零。四组正常退出并释放设备。

本轮 EP8 未观察到候选收益。8K 候选反向主核增加 31 µs，完整反向 Event 增加 1.177 ms，完整 F+B Event 增加 5.10%。4K 候选反向主核增加 118 µs，完整 F+B Event 增加 0.34%。每个负载各有一组同机对照，8K 完整反向 Event 的差异尚需打点定位。

[P50、P95、MFU 和实际间隔](dy-hotspot-ep8-results.csv) · [同候选的 EP16 结果](https://github.com/wanhaozhang/DeepEP/blob/a6e04341f0c49a3ce5597b9f83e5b25d32b53761/experiments/megamoe/docs/dy-hotspot-ep16-results.md)
