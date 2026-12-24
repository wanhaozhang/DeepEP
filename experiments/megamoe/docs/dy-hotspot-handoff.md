# FlexBal 反向 dY Dispatch 热点路由实验交接

实验分支为 `experiment/flexbal-dy-hotspot-ep16-1224`，从 W8A8 的 `6958fdc692f5f67b129fd5f4fdbddf824532eeff` 拉出。此次候选代码为 `95004819f972a6649d1f3a7b8f168dd1faa4dd14`，编译和复测按这两个代码提交锁定。

## 实现

反向 FlexBal 高速路径将已打包 wave 的行按 128 行分条轮转给 Dispatch worker。原版启用条件为 EP32 且 32 个 worker，候选放宽到 `workers >= world`，分条映射使用实际 worker 数。该路径仍受 MXFP8、UDMA 和放置表门控，继续使用原有的物理 QP、连续来源段 GET 和 tile 就绪计数。EP32 恰好 32 个 worker 时，两版的分条映射一致。CPU 测试覆盖 8、16、32、36 个逻辑 lane 的唯一搬运、就绪计数和访问顺序。

## 实测状态

| 热点负载 | 候选相对原版反向主核 P50 | 完整反向 Event P50 | 验证 |
| --- | ---: | ---: | --- |
| EP8 8K | +31 µs | +1.177 ms | 64/64 逐位通过 |
| EP8 4K | +118 µs | +0.021 ms | 64/64 逐位通过 |
| EP16 8K | −191 µs | −0.277 ms | 128/128 逐位通过 |
| EP16 4K | −113 µs | +0.195 ms | 128/128 逐位通过 |
| EP32 | 待测 | 待测 | 未形成完整同机对照 |

EP8 和 EP16 各负载只有一组同机配对。EP16 8K 有正向信号，EP16 4K 的主核缩短未转化为完整反向收益。EP8 8K 的主要差距出现在完整 Event，尚无打点可归因。汇总时前反向主核、各自完整 Event 与同 rank 配对 F+B 分别比较。

- [EP8 完整结果](dy-hotspot-ep8-results.md) · [CSV](dy-hotspot-ep8-results.csv) · [路由清单](dy-hotspot-ep8-fixtures.json)
- [EP16 完整结果](dy-hotspot-ep16-results.md) · [CSV](dy-hotspot-ep16-results.csv) · [路由清单](dy-hotspot-ep16-fixtures.json)

## 接手 EP32

- 共享目录为 `/mnt/share/z00956592/lab12-dy-handoff-1224/`。两个代码提交对应的 Timer OFF wheel 在 `builds/<完整提交>/perf/`。原始报告和失败日志在 `runs/<运行 ID>/`。
- 冻结 EP32 路由为 `payloads/flexbal/routes/source-hotspot-8k.npy` 和 `payloads/flexbal/routes/source-hotspot-4k.npy`，直接使用这两份。路线生成基于 [flexbal-benchmark 0a726ae](https://github.com/wanhaozhang/flexbal-benchmark/tree/0a726aeec248bc151089602a7f57fdea2d2dbf58)。
- 只使用复查确认空闲的 lab12 四台机器。先 8K，再 4K。每个负载在同一组节点对照两版，保持现有 `flexbal_train`、FP32 dW、clipping 10、canonical 权重布局和相同接收容量。每次前向或反向调用间隔至少 2 ms，预热 5 次、采样 30 次。运行中遇到外部占用就退出本轮。
- 先验 256/256 逐位、未拆分 dW 及放置，然后报前反向主核 P50/P95、MFU、完整 Event 和同 rank 配对 F+B。跑通后先复测差异，必要时补采反向 dY Dispatch 和等待事件，确认收益后再考虑合入 W8A8。
