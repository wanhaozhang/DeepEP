# EP32 200B 候选 750517a 复核

独立 worktree 在 D:/megamoe_train/w8a8/ep64-200b-93a22c7/opt-fullmx，分支 experiment/lab15-fullmx-fused，commit 750517a81b88dcd55e7f6a81edb091590fa0e85e 直接基于 f9c212d。只改 experiments/megamoe/csrc/kernels/mega_moe/epilogue/block_epilogue_swiglu_w8a8_backward.hpp。该候选不包含 sweep 3150a0b 的测试开关，也未带上另一条线的 136956b 测试修正。

## 选点依据

123722-15ba5ad 单帧标准 Timer 的最晚归主为 R19 的 4489.4 µs，R16 为 4460.1。按 rank 内主核相对时间对齐，若由此减少 200 µs，需同时让 R6、R12、R16 的末 dW1 从 4377.0、4330.9、4343.9 降至约 4290 以下。全部 rank 的第一次或第二次 fold 完成也晚于 4290，R16、18、19、21 的 dX quiet、dP 都晚于 4100。跨 rank 计时有微小起点偏移，具体用作优先级参考。

R6、12、16、19 最慢 dZ 的 AIV0 上分别有 29、28、29、29 个完整的 128×256 块，累计约 1246、1207、1240、1233 µs。全局 AIV0 和 AIV1 满块总时长的中位为 1199 和 1155 µs。每满块需净节省约 7 µs 才能形成 200 µs 以上的局部提前量，实际全局收益还需穿过 dX、dP、折叠、归主和 dW1。见 sweep_timing.py、sweep_time.csv、sweep_lanes.csv。独立的 X 路径见 sweep_x.py 与 sweep_x.csv，0x2053 首任务到下一打点间隔含未标记工作，不可直接当作整个 X 转置耗时。

## 数据流与安全条件

旧路径每次 64 行单路 MX 解码，在 UB 中写入 BF16 的完整 Gate、Up 两个 64 KiB 平面，再读出用于梯度。新路径每次 16 行成对搬运 Gate 和 Up，解码后的 BF16 保留在寄存器。跳过每满块合计 256 KiB UB 写读。每个慢 lane 有 29 满块时对应 7.25 MiB。MTE2 命令由每满块 10 次增到 41 次，更小的单次传输和寄存器压力都可能抵消收益。

只在 deferredDhp、fusedDp、满 128×256、MXFP8 保存、无 clip、无 mask、启用 Hp 消费的路径触发。deferredDhp 由 f9c212d 的 GradientTile 在 EP32 H3584 F1792、readyGrad、aggressivePipe 成立时传入。其他路径仍走原解码。两条 E8M0 的 Gather 索引由 2*i 改写为 column/32，column 每次增 64。E4M3→FP32 后乘 E8M0 解出的比例，再做 RINT 到 BF16。直接读取低半宽有效通道与原 PACK_B32 后 UNPACK_B16 的通道相同。随后使用同一个 ComputeContiguousGrad 实现，保留 dHp×p、两个 Div、两个 FP32 dP 半平面、原梯度舍入和 Hp 消费顺序。

| UB 字节范围 | 用途 |
|---|---|
| [0,65536) | 当前 dHp，计算后变成 dGate |
| [65536,131072) | dUp |
| [131072,196608) | Hp |
| [196608,206336) | Gate 和 Up 的第 0 组数据、比例及保护区 |
| [206336,216064) | Gate 和 Up 的第 1 组数据、比例及保护区 |
| [216064,232448) | 第 0 组 FP32 dP |
| [232448,248832) | 第 1 组 FP32 dP |
| [253440,253952) | packedP，按 248 KiB UB 预算 |

每组包含两个平面，每平面 4096 B 数据、512 B 比例、256 B 的向量读取保护区。入口继承 V_MTE2 和 MTE3_MTE2 栅栏。第一组 MTE2_V 等待覆盖最先排入的 packedP。每个通道的 V_MTE2 只在该组所有向量读取完成后放行下一次输入。MTE3_V 在相同 dP bank 被复写前消费，V_MTE3 在输出传输前保证 FP32 dP 可见。低半 dP 写回与原 dHp 占用同样的 GM 字节范围，每组只复写已被本组读完的 16 行。最后完整消费双组两种信用并保留 MTE3_MTE2、V_MTE2、V_MTE3 边界。Hp 复用 UB 前上述 dP bank 已无未退役输出。

## CPU 验证

项目根目录执行 python analysis15/fullmx_test.py，随后执行 wsl -e sh analysis15/check_fullmx.sh。前者从冻结的 f9c212d 和 opt-fullmx 提取真实解码、梯度、dP 搬运代码，后者用本地 Zig C++17 编译 CPU 模拟器。fullmx_shim.hpp 中的模型延迟 MTE2 与 MTE3 至相应信用被消费，并检查重复发布、漏消费、越界。fullmx_main.hpp 首先依次装入 dHp、packedP，然后用同一份输入验证 f9c212d 的穿插装入和 750517a。覆盖 1 至 127 行的所有尾块、56 个满块、七个 256 列带、四种行起点、BF16 与 FP32 的 p，比较整个 dGate/dUp/Hp 和两路 FP32 dP 区域，结果见 fullmx_test.log。sweep_gradient.py 另核对 UB 分区、dP 地址及 192 个 placement 的 X 布局。

上述 183 个 tile 均通过，使用有限 FP8 输入和 CPU 数学函数。该回放只证明所建地址、通道、事件与数值模型下两边相等，无法模拟编译器排程、实际指令异常值、寄存器溢出或网络。构建会话回报 Perf 和 Timer 均已成功编译、安装与导入，分别用时 217.61 s 和 221.15 s。构建记录归在 build/750517a81b88dcd55e7f6a81edb091590fa0e85e，设备精度及计时仍需另行验证。

## 13 组策略运行器

sweep_verify.py 使用 123722 的 P50、P90 报告和 Event 时长，按原实测时长合成 profiler 容器。运行真实 host.complete_report 和 verify.verify('perf')，13 组全部被接收，篡改 oracle 溯源、策略号、输出 hash、plan_digest、fixed_owner_dw 的五个负例均被拒绝。见 sweep_verify.log。sweep_fixture 是合成测试目录，不能用于声称 3150a0b 的实测结果。

策略解释有两处限制。V2 在 freeze 处提前保护两槽，但若直至该槽才 StartDrain，后续 First 可能重设保护。V4 在 dP 释放前尝试两次 SUM，实际只完成一次时 DrainReady 返回 false，还可能接着处理一页 dP。高位标记证实运行时选择的路径，无法证明每个分支实际执行次数。该协议只允许 --perf-only。


## 构建交接

构建会话确认 Perf 与 Timer 均已 READY 并独立复核，相比 f9c212d 两个模式都只有 mega_moe_w8a8_backward.o 与 libmegamoe_kernel.so 内容变化。共享构建目录 /mnt/share/z00956592/ep32-lab15-20261218/build/750517a81b88dcd55e7f6a81edb091590fa0e85e。

| 模式 | wheel SHA256 |
|---|---|
| Perf | 36bbe1af20f4f0dfe1e1016647b38875d53823810bbe131c2528842fcce92366 |
| Timer | 097567e1d22730c05ed301c4e553c22a2f3718c23ed02b38aab370909b0e2ed1 |
