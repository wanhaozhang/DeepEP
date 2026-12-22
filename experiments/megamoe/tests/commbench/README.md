# MegaMoE 通信 Benchmark

独立测试 SHMEM UDMA 在不同 EP、目的地址、提交粒度和数据到达节奏下的表现。默认采用 W8A8 训练的前向分组、peer 顺序和队列映射。参考 [PR #50 的分阶段提交和分组排空](https://github.com/sixer567/DeepGEMM-Ascend-public/blob/6323e9b8e462d91be91b9b3bb448982330056821/tests/comm_scenarios/cases.py#L251-L289)。在 DeepEP 仓库根目录执行命令。探针随源码分发，独立编译，不进入训练 wheel。

**结果口径**　CPU 输出只包含计划量。使用 `run` 测量实际设备带宽，训练 kernel 和梯度需单独验证。

## 本地先看计划

Python 3.11+、NumPy。无须 torch 或 CANN。带 `--out` 时生成新文件，目标文件已存在会退出。

```powershell
py -3 -B -m unittest experiments.megamoe.tests.commbench.test_commbench experiments.megamoe.tests.commbench.test_dx_windows -v
py -3 -B -m experiments.megamoe.tests.commbench matrix --stages dispatch,combine,x,dy,dx
py -3 -B -m experiments.megamoe.tests.commbench matrix --routing random --stages dispatch
py -3 -B -m experiments.megamoe.tests.commbench plan --ep 32 --sweep window --out window.json
py -3 -B -m experiments.megamoe.tests.commbench plan --ep 32 --sweep joint --routing random --out joint.json
py -3 -B -m experiments.megamoe.tests.commbench plan --ep 128 --stages x,dy,dx --rank 127
```

`matrix` 快速检查各预设在 EP 16、32、64、128 下的 rank 0。X 和 dY 的来源分工回放只覆盖 EP16、EP32。整行 `--sweep pipe`、非默认 `--pipe-layout` 及 `--owner-xor4` 只覆盖 EP32 P2 Small。单配置用 `plan`，默认逐 rank 遍历，指定 `--rank` 可缩小范围。完整文件保存每卡、每阶段及每个 peer 和 AIV 的软件请求量。CPU 计算量随 EP、路由量和候选数增长。

### 反向 dX 的跨专家窗口回放

用 `dx_windows` 单独分析一个发送核上的 dX PUT。输入矩阵的行是本地专家，列是源 rank，元素是实际接收行数。下面模拟 EP32 均衡路由，每卡 8 个本地专家，每个专家从每个源接收 128 行。

```python
from experiments.megamoe.tests.commbench.dx_windows import dx_spans, replay

counts = [[128] * 32 for _ in range(8)]
events = [("put", part.peer, part.rows) for part in dx_spans(counts, rank=0, owner=0)]
for slots, rows, single in [(4, 32, False), (16, 64, True), (32, 32, False)]:
    stats = replay(events, rank=0, slots=slots, limit=rows, replace_one=single)
    print(slots, rows, stats["quiet"], stats["end_rows"])
```

示例只在槽满、超出行数上限和收尾时确认。模拟实际训练时，按打点顺序在相应位置插入 `("get", peer, 0)` 和 `("dp", 0, 0)`，分别表示读取同一 peer 前确认、分担 dP 前排空。槽数取 EP 可模拟按 peer 直接索引的确认次数。共享物理队列可能一次确认多笔请求，软件 quiet 次数无法直接换算为硬件等待时间。

`plan` 和 `run` 可用 `--expert-per-rank` 指定每卡 1 至 128 个路由专家，不计共享专家。默认 P1 全局 384 个、P2 Small 全局 256 个，默认报告字段不变。显式指定时，报告在 `configs[].shape.expert_per_rank` 记录每卡数量，`routed_experts` 记录全局数量。该选项不能与 `matrix` 或 `--raw-bytes` 一起使用。

例如，P1 EP32 指定每卡 6 个专家后，全局为 192 个。均衡时每个专家接收 4096 行，与 P1 EP64 默认的本地负载相同。通信仍走 32 个 rank，不能据此推算 EP64 的实际带宽。回放真实输入时使用形状为 `[32,4096,6]` 的整数数组，专家 ID 取 0 到 191。

```powershell
py -3 -B -m experiments.megamoe.tests.commbench plan --model p1 --ep 32 --expert-per-rank 6 --rank 0
py -3 -B -m experiments.megamoe.tests.commbench plan --model p1 --ep 32 --expert-per-rank 6 --routing trace --routes p1-e6-random.npy --rank 0
```

每台机器连续分配 8 个 rank。回放只统计跨机请求，同机行保留在源序列、目标地址和分核中的位置。

每个 rank 的 `stages` 按阶段给出 `max_owner_rows`、`max_owner_quiet` 和 `max_owner_submits`。三项分别取 32 个 owner 中的最大值，最大值可能来自不同的核。`max_owner_rows_over_mean` 为最大行数除以 32 个核的平均行数，均值包含空闲核。`rows_per_quiet` 为本阶段总行数除以总 quiet 次数。没有跨机流量时三个最大值为 0，两项比值为 `null`。例如 EP16、M4096、H3584、F1792、TopK8、均衡 256 专家时，6/48 和 8/64 平均各搬 512 行，最忙核分别搬 848 行和 512 行。

| 阶段 | 方向 | 默认每次提交 WQE 上限 |
|---|---|---:|
| dispatch | 前向 X GET | 6 |
| combine | 前向 Y PUT | 4 |
| x | 反向 X 重传 GET | 32 |
| dy | 反向 dY GET | 32 |
| dx | 反向 dX PUT | 8 |

反向 x、dy 每行两笔 WQE，数据和 Scale 平面分别寻址。反向按专家、来源和 256 行块分配，作为通信量与压力对照。尚未模拟反向逐轮 dHp 分核、X 预取、dP 分担及 dX 物理队列淘汰策略。前向首波完整推进，后续假设 Combine 仍有积压。与真实训练遇到追平后恢复整波推进的执行次数可能有差别。

## 按来源分核回放 dY

默认 `--stages dy` 保留通用压力测试，窗口为 64 行。加 `--dy-source-bands` 后，按 W8A8 保存 MXFP8、每个核只处理一个来源的 `DispatchTiles` 路径生成跨机 GET，映射表和窗口默认均为 128 行。仅支持 EP16、EP32 的独立 dY，不能混测其他阶段或叠加自定义 Wave、发放间隔及前向计时。支持 `--routing trace --routes topk.npy`。此模式下 `matrix` 只检查 EP16 和 EP32。

```powershell
py -3 -B -m experiments.megamoe.tests.commbench plan --ep 32 --stages dy --dy-source-bands --rank 0
py -3 -B -m experiments.megamoe.tests.commbench plan --ep 32 --stages dy --dy-source-bands --dy-map-rows 96 --window 64 --rank 0
py -3 -B -m experiments.megamoe.tests.commbench plan --ep 32 --stages dy --dy-source-bands --sweep dy --reverse --out dy.json
```

每个专家内，EP32 的每个来源分给一个 AIV1，EP16 分给相邻两个 AIV1，奇数行时前者多一行。沿用原物理 QP 映射。每个核按 dHp 的访问顺序处理自己的片段，在专家内每个 M256 边界切开。每次读取映射表后重新计算窗口。每行数据和 Scale 各占 1 笔 WQE，默认每 32 笔提交，窗口和映射表均以行计。

`--sweep dy` 在同一路由上依次比较以下四组。表内为 EP32 P2 Small、M4096 均衡时每卡的跨机请求计划。每个专家从每个来源取 128 行，四组均有 24,576 行、49,152 笔 WQE、1,536 次提交。

| 映射表行数 | 窗口行数 | 每个来源片段的分段 | 映射批次 | quiet 次数 |
| ---: | ---: | --- | ---: | ---: |
| 96 | 64 | 64 + 32 + 32 | 384 | 576 |
| 96 | 128 | 96 + 32 | 384 | 384 |
| 128 | 64 | 64 + 64 | 192 | 384 |
| 128（默认） | 128（默认） | 128 | 192 | 192 |

`source_map_batches` 统计计划中的映射批次。独立探针使用预生成索引，未执行训练内的映射表拷贝、同机搬运、容量裁剪、dHp 就绪发布和计算调度。吞吐仅代表此请求序列的独立回放，训练收益需在同输入下另测。

### EP16 / EP32 的 X 首窗和 MXFP8 提交对照

`--stages x --x-source-bands` 按本地专家、来源和通信核回放重传 X。EP32 的一个核负责一个来源，EP16 由两个核平分。每个来源分给该核的行先取 128 行，余下以 256 行为上限继续取。可用 `--window` 单独修改首窗。X 不按 M256 边界切开，dY 仍按 M256 切开。未指定这两个来源选项时，沿用原来的压力回放。

```powershell
py -3 -B -m experiments.megamoe.tests.commbench plan --ep 32 --stages x --x-source-bands --sweep mx --reverse --out x.json
py -3 -B -m experiments.megamoe.tests.commbench plan --ep 32 --stages dy --dy-source-bands --sweep mx --reverse --out dy-mx.json
```

两种来源回放都接受 `--sweep mx`。它固定来源和窗口，依次选择下表中的配置。下表为 P2 Small EP32 严格均衡 M4096 的单卡跨机计划量，四组各传输 90,832,896 B（每行 3584 B 数据及 112 B scale），各有 192 次确认。单独选择任一配置时，去掉 `--sweep mx` 并使用首列参数。

| 参数 | 最多行/提交 | WQE | 提交次数 | 目的端布局 |
|---|---:|---:|---:|---|
| `--submit 32` | 16 | 49,152 | 1,536 | 直接写两个平面 |
| `--submit 64` | 32 | 49,152 | 768 | 直接写两个平面 |
| `--mx-packed --submit 32` | 32 | 24,576 | 768 | 只写连续行包 |
| `--mx-packed --submit 32 --mx-unpack` | 32 | 24,576 | 768 | 完成确认后在同核拆回两个平面 |

使用本版 `probe.cpp` 重建动态库。双平面每行 2 笔，打包每行 1 笔。首两组隔离提交频率，第二和第三组在相同行数上限下比较 WQE 变化。后两组的源行预先打包，**均未计入源端打包时间**。最后一组在计时内用 MTE2 和 MTE3 分批读取和写出，`local_unpack_bytes` 单列本地逻辑读写量，不计入网络带宽。比较第三和第四组可评估当前拆包实现的代价。校验同时覆盖收到的行包、分开的数据和 scale 以及同机未写区域。

X 的每个窗口紧接一次 quiet，仅回放训练的分段和批次。真实训练可在提交和确认之间插入计算，还会等待来源就绪、释放同 peer 的 dX 队列。独立结果不能代表这些等待或整核收益。真实路由可用 `--routing trace --routes FILE.npy` 复查。在报告中按 `x_source_bands`、`dy_source_bands`、`mx_packed`、`mx_unpack` 及提交粒度区分各配置，缺省标志按关闭处理。

## 如何分辨窗口和调度收益

commbench 独立生成请求计划，不读取训练调度环境变量。训练保留五段 UDMA 调优并设置 `DEEPEP_MEGAMOE_W8A8_UDMA_SCHEDULE=0` 时，按下表显式指定各阶段的回放参数。EP32 模拟 P1 每卡 6 个专家时另加 `--expert-per-rank 6`。

| 回放阶段 | 关闭新调度时的参数 |
|---|---|
| P1 前向 Dispatch | `--model p1 --stages dispatch --groups 4 --turn 24 --window 24` |
| P2 Small 前向 Dispatch | `--model p2small --stages dispatch --groups 6 --turn 24 --window 24` |
| 前向 Combine | P1 用 `--model p1 --stages combine --groups 4`，P2 Small 用 `--model p2small --stages combine --groups 6` |
| EP16/32 反向 dY | `--stages dy --dy-source-bands --dy-map-rows 96 --window 64` |

- `--submit` 控制每批 WQE 数，一般上限 32。X 和 dY 的双平面来源回放上限为 64，双平面选择偶数。同一批不跨 peer、QP、阶段，余量会提交。
- `--window` 控制每个 peer 在一次完成确认前的行数，GET 段末会提前 quiet。Dispatch 在专家边界也会结束当前段，即使后续仍访问同一 peer。PUT 默认每 Wave 按访问过的 peer 收尾。窗口设成正数可以增加中间确认。
- `--turn` 控制前向 Dispatch 每个 AIV 一次推进的行数。首波不限制推进量，接收窗口仍生效。默认每批最多提交 6 笔 WQE。
- 单测 P2 Small Dispatch 时，用 `--groups 6 --turn 24 --window 24` 复现 `train-w8a8@123a349b`，用 `--groups 6 --turn 48 --window 48` 或 `--groups 8 --turn 64 --window 64` 复现中间版本。多阶段命令中的 `--groups` 和 `--window` 会同时覆盖其他阶段，五段默认回放请省略它们。旧打点回放时用 `--groups` 指定原始分组。
- 显式 `--groups` 关闭自动分段，单独调整固定 Wave 的 M256 容量，保持该 shape 的默认推进量和窗口。可用 `--head 4 --groups 8 --tail 4` 改首尾。中间如果有余量会多出一波。使用 `--sweep edges` 固定通信参数，比较自动分组和三种首尾组合。
- `--sweep window` 固定 Wave，交叉验证 24 与 48，再试 64，默认窗口大于 64 时补测该窗口。`--sweep wave` 联合改变分组和窗口到 4/32、6/48、8/64、12/96。若要隔离分组影响，应分别指定 `--groups`，保持 `--turn` 和 `--window` 一致。
- `--sweep joint` 依次回放 Dispatch 的 6/48、8/64、12/96、16/128 和 8→16→8/128。斜线后是 turn 和窗口的共同上限。查看 `window_histogram` 核对每次 quiet 对应的实际行数。
- 单独复现分段配置用 `--groups 16 --edge-groups 8 --edge-waves 2 --turn 128 --window 128`。前 2 波每波最多 8 组，稳态最多 16 组，剩余不足 2 个稳态 Wave 时恢复 8 组。各专家不足 256 行的尾块仍计 1 组。此规则仅用于前向，和 `--head`、`--tail` 互斥。这里只回放通信分段，未模拟计算和 ready 延时。
- `--rotate-partial-waves` 是默认关闭的 Dispatch 实验。原策略仅在该波总行数能被 256 整除时做四核组内轮转。开启后，每波都按 `job = (owner & ~3) | ((owner + (owner >> 2) + wave) & 3)` 选择逻辑任务，再按全局行前缀轮转余行。物理 QP、每段地址、请求总量和 Combine 分核保持不变。比较时应核对每个核及两个平面的行数与 quiet 次数，负载可能从一个平面转移到另一个。
- `--sweep submit` 扫描 2、4、6、8、12、16、24、32。`--reverse` 在同一次建链中补反序，独立启动的结果另存。

## 按专家行数选择前向 Wave

自动策略对应融合共享、完整工作区、UDMA 调优开启的 W8A8 训练。Dispatch 和 Combine 采用相同的前向分组，反向独立。`--wave-policy extra-round` 为默认，`--wave-policy edge` 用于比较非整分时的中段宽度。显式分组、首尾设置和 `--sweep joint` 采用对应的实验计划。

1. 先将每波至少覆盖 32 个 AIC 的 GMM1、GMM2 任务所需组数向上对齐到偶数。每组 GMM1 有 `ceil(F/256)` 个配对任务，GMM2 有 `ceil(H/256)` 个任务。
2. 在不增加 GMM1 轮次的范围内找最小偶数组数 `e`，要求名义每专家行数可被 `256e` 整除。找不到就沿用原组数。只有翻倍后仍可整分、每核不超过 128 行，且 GMM1 或 GMM2 节省至少一轮时，才允许合并中间两波。
3. 允许合并时，首两波各 `e` 组。按本 rank 的实际行数判断，所有专家都能被 `256e` 整除时中段宽度为 `2e`，空专家允许。存在余行时，edge 回到 `e`，extra-round 在比 `e` 多一轮 GMM1 以内取最大偶数组数，上限 `2e`。剩余组数足够完整中段加两波尾段时才发出中段，最后恢复 `e`。各专家的尾块独立计组。

| M4096 | 均衡 | 有余行的 rank，edge | 有余行的 rank，extra-round | Dispatch 窗口与推进上限 |
| --- | --- | --- | --- | ---: |
| EP16 P1 | 固定 4 | 固定 4 | 固定 4 | 48 |
| EP16 P2 Small | 固定 8 | 固定 8 | 固定 8 | 64 |
| EP32 P1 | 4→8→4 | 固定 4 | 4→8→4 | 64 |
| EP32 P2 Small | 8→16→8 | 固定 8 | 8→12→8 | 128 |

窗口按 Host 可选最大宽度分配，即使实际分组收窄也维持原上限。查看每卡 `stages.dispatch.groups`、`window_histogram` 和 `max_owner_quiet` 核对生效情况。独立回放只反映请求序列，训练收益仍需整核测量。

## 路由、节奏和并发

```powershell
py -3 -B -m experiments.megamoe.tests.commbench plan --ep 64 --stages dispatch --routing rank_hot --rank 0
py -3 -B -m experiments.megamoe.tests.commbench plan --ep 32 --stages combine --gap-us 10 --sweep edges --rank 0
py -3 -B -m experiments.megamoe.tests.commbench plan --ep 32 --stages combine --groups 6 --timing timing.json --arm A
py -3 -B -m experiments.megamoe.tests.commbench plan --ep 32 --routing trace --routes topk.npy --stages dispatch,combine
```

- `balanced` 用 `(token*K+slot)%E`，`fixed` 用 `(token+slot)%E`。合成 random 采用 NumPy 无重复抽样，默认种子 20260825。三种热点模式 `expert_hot`、`rank_hot`、`node_hot` 各有 25% 概率把第一个槽放入目标 0 对应范围。热点结果是通信压力测试，未应用框架容量裁剪。
- 精确路由输入为整数 NPY，按来源 rank、token、路由槽的顺序保存全局 expert ID。同一个 token 的专家 ID 不能重复或越界。单独的专家计数或种子无法还原任意一次随机训练的地址顺序。
- `--gap-us` 从第一个 M-group 开始按绝对间隔释放已生产数据。历史 `timing.json` 的 `combine_start` 是各 rank 每波首个 Combine 调用，标为 `wave_combine_start_proxy`。它包含原策略的等待。不能用它证明调度改变后计算会等幅提前。
- 逐组精确回放使用相同的 `per_rank[arm][rank]` 结构，在每个 Wave 里给出长度等于 groups 的 `ready_us` 数组，起点为该 rank 的内核开始。必须提供与本次路由相同的顶层 `route_sha256`，即 C 连续小端 uint16 ID 字节的 SHA-256。回放前核对输入配置、Wave 行数和分组，有 `layout_sha256` 时额外核对每波专家切片。历史无路由哈希的均衡数据只能用于近似回放。
- 多段同测时每个 AIV 交替提交各段的命令，使用独立缓冲区和相同的物理 QP 映射。一个 quiet 可能同时完成其他阶段的请求。计数是软件提交与等待的上限描述，实际 SQ 别名和门铃次数需要专门采样。尚未接入 FSDP、MoonEP 或真实 Cube 反馈。

### EP32 P2 Small 的整行 GET 与六槽拆包

仅限 EP32、H3584、F1792、TopK8、每卡 8 个 routed 专家。保留原 `--sweep mx` 的 3696 B 连续行实验。新实验要用相同源码重编独立探针库，无需重编训练 wheel。

```powershell
py -3 -B -m experiments.megamoe.tests.commbench matrix --stages dispatch --sweep pipe
py -3 -B -m experiments.megamoe.tests.commbench plan --rank 0 --stages dispatch --routing random --sweep pipe --reverse
py -3 -B -m experiments.megamoe.tests.commbench plan --rank 0 --stages x --x-source-bands --sweep pipe --reverse
py -3 -B -m experiments.megamoe.tests.commbench plan --rank 0 --stages dy --dy-source-bands --owner-xor4 --routing random --sweep pipe --reverse
```

设备验证把 `plan --rank 0` 换为下文的多机 `run` 入口，EP32 用四机、每机 8 卡。两种路由分别跑，每次采用相同的 seed 或 TopK 文件。只比较拆包时，前向保留自动调度。均衡一般走 8→16→8，专家行数不整齐时会收窄到 8→12→8，窗口仍为 128 行。要复现固定 8→16→8 的实验，另加 `--groups 16 --edge-groups 8 --turn 128 --window 128 --submit 6`，将结果与自动调度单列。

反向可用 `--owner-xor4` 将物理 AIV 编号 `w` 的来源任务从 `w` 换为 `w ^ 4`。例如 AIV 0 和 4 互换来源。每个 AIV 仍用自己的 QP 提交和确认，一个来源会改用另一条同平面的 QP。只比较分工时，在同一路由、同一布局下分别带和不带该参数跑一轮。

| 阶段 | 依次测试 | 拆包落地 | 每个跨机行的本机额外读写 |
| --- | --- | --- | ---: |
| Dispatch | 3744 B 纯 GET、同包加拆分 | 3584 B 数据、112 B scale、256 B metadata | 3744 + 3952 B |
| X / dY | 3584 + 112 B 双 GET 直写、3712 B 单 GET、同包加拆分 | 3584 B 数据、112 B scale | 3712 + 3696 B |

单项用 `--pipe-layout pure` 或 `--pipe-layout unpack`。反向双笔的默认 32 WQE 代表 16 行，单笔代表 32 行。要隔离每次提交行数，去掉 `--sweep pipe`，另做双笔 `--submit 64` 对照。每包 scale 后 16 B 填充只在原包中保留。前向另有 32 B 权重，按 TopK 槽选 4 B 写入路由记录，校验来源、token、slot、权重及剩余哨兵。探针只写一份 256 B 记录，不生成 saved row 和 run length。训练开启保存路由时还要写第二份 256 B 记录。

每段 quiet 完成后，沿对应 GET 的起点和行数读入 UB，先发起本行 MTE2，再由 MTE3 写出上一行。6 个槽用事件 1 到 6，SHMEM 使用事件 0。前向最多使用 6 × (3744 + 256) B，反向 6 × 3712 B，均落在原 64 KiB 的拆包区，另有 4 KiB WQE 暂存。为独立校验，保留完整 GM 收包区并逐段排空。训练可跨段延续局部流水，其暂存复用、ready 发布、路由索引搬运、源端打包及计算争用均未复现。

带宽的分子为实际网络请求字节。比较反向有效载荷时把 3712 B 方案的 GB/s 乘 `3696/3712`。拆包新增本地 GM 读写只计入时间，不计入网络分子。判断是否值得接入训练应先看相同路由下含拆包的 P50，再看完整训练 kernel 和逐 bit 验证。

## 拓扑和连续地址基准

```powershell
py -3 -B -m experiments.megamoe.tests.commbench plan --ep 16 --raw-bytes 1024 --sweep plane
py -3 -B -m experiments.megamoe.tests.commbench plan --ep 128 --raw-bytes 2048 --pack 2 --stages combine --sweep hop --rank 0
```

`--raw-bytes` 开启连续地址基准，每卡访问偏移 hop 台机器上的同卡号 peer。把源和目标放到相隔 8 台的对应节点可用 `--ep 128 --hop 8`，实际柜间关系由节点顺序确定。`--sweep hop` 覆盖所有非零节点偏移。`--pack` 为一笔连续搬运的行数，单笔不超过 64 KiB；此时 window 的单位是合并后的请求。不能将此吞吐当成真实离散地址的吞吐。

`--sweep plane` 依次选双平面、仅六口、仅两口，物理建链固定 24:8，使用对应 QP 的 32、24、8 个 owner 分担同一批行。这个对照同时改变活跃 AIV 数。重建 32:0 需另做对照。每机 8 rank 的跨节点回放（含 EP16）按训练版的 `W8A8UdmaQueueForOwner` 规则轮转。低位和高位 peer 均使用显式编号，无 32/64 位位图截断。

## 设备入口

仅在已有训练环境和分配到的机器上运行。沿用训练 wheel、配套 SHMEM SDK、CANN 和原有日志配置。指定新的构建目录，脚本不安装 wheel。每次测试使用独立 SHMEM 端点和新的 JSON 输出。先检查 SHMEM SDK 和训练包中 libshmem.so 的 SHA-256 一致。

```bash
bash experiments/megamoe/tests/commbench/build.sh "$SHMEM_SDK" "$BUILD_DIR"
export SHMEM_UDMA_CONNECT_TIMEOUT_MS=3600000
# 在 SHMEM_LOG_PATH 下开启 UDMA route selected 日志。
# DEEPEP_SHMEM_ENDPOINT 与 torchrun 的 master_port 使用不同端口。
torchrun --nnodes=2 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  -m experiments.megamoe.tests.commbench run --ep 16 --stages dispatch \
  --lib "$BUILD_DIR/libcommbench.so" --out "$RUN_DIR/window.json" \
  --sweep window --reverse --warmup 3 --loops 23
```

按[设备入口](npu.py#L145)设置训练 wheel 解包根目录的环境变量，确认能从该目录导入 `deep_ep` 和 `deep_ep_experimental.megamoe`。默认每微秒 1000 周期，paced 测试应按目标设备的 Timer 标定值设置 `--cycles-per-us`。所有进程要能读取相同代码和输入文件。运行入口不执行 SSH、设备抢占、清理或环境安装。

各 rank 同流 barrier 后记录 ACL Event，计入描述符读取、WQE、提交、最终 quiet 及主动等待。paced 吞吐含起始空档和生产间隔。每轮先取最慢卡，再给 P50 和最近秩 P95。带宽按所有 rank 的跨机请求总字节除以 EP 和 P50，GET 的重复读取按实际请求计数。混合阶段的 GB/s 是请求合计。每次校验收到的字节及同机保留区，再更换载荷并清空接收区单轮复验。整核 MFU 和梯度逐 bit 另用训练入口验收。

## 结果导入与验证

```powershell
py -3 -B -m experiments.megamoe.tests.commbench.evidence report.json --out samples.json
```

读取新报告或带 SHA-256 的旧 EP32 报告，复算逐轮最大值、慢 rank、P50/P95 和有效带宽。仅在同一份报告内合并完全相同的重复配置。保存原始轮次和各次启动摘要供求解器使用，不自动改写任何校准系数。CPU 计划、缺 rank、校验失败和被隔离的计时报告不能作为样本。

主机单元测试在临时目录编译与设备共用的 C++ 请求循环，用记录器核对实际发出的源、目标、peer、QP、字节数、提交和收尾。它无法验证 Ascend 编译兼容性、硬件完成顺序或性能。

### 改变行宽和多机初始化

在相同模型、EP、路由及种子下，`--hidden` 仅改变 H 和由它派生的行宽、分波与请求，不改专家分配。支持 1024 至 8192 的 256 倍数。可用下面的命令分别检查默认 H 和 H4096 的五段请求，比较报告中的 `route_sha256`。

```bash
python -B -m experiments.megamoe.tests.commbench plan --ep 32 --model p2small --rank 0 --stages dispatch,combine,x,dy,dx --out h3584.json
python -B -m experiments.megamoe.tests.commbench plan --ep 32 --model p2small --rank 0 --stages dispatch,combine,x,dy,dx --hidden 4096 --out h4096.json
```

H4096 的前向 GET 为 4256 B（4096 数据、128 scale、32 权重），X 与 dY 双请求分别为 4096 和 128 B，Combine 与 dX 各 8192 B。六槽专用拆包仍限 H3584，八行 MX 拆包须满足 64 KiB UB 容量。原始字节模式及预设矩阵不接受 H 覆盖。

`run` 默认沿用 hostname 和环境变量初始化 Gloo。多台容器同名时可加 `--node-id hccl-ip`，要求每台的 8 个连续 rank 共用同一个有效 `HCCL_IF_IP`，节点之间各不相同。可另加 `--gloo-store /共享目录/本轮唯一文件`，所有 rank 使用同一绝对路径和支持文件锁的共享文件系统，每次指定全新的文件名。此选项只改变 Gloo 初始化，SHMEM、物理 QP 和逐行校验保持不变。
