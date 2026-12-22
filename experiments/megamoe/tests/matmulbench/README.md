# W8A8 训练计算基准

在单卡上回放均衡 EP 的本地计算，支持 P2 Small、P1 和自定义尺寸。每张卡独立测量，**`--ep` 决定每卡专家数和每专家行数，`--devices` 决定实际用几张卡**。无需训练 wheel 或跨机组网。FlexBal 的混合核头文件依赖 SHMEM SDK，运行计算回放时不初始化通信。所有探针都在本目录单独构建，不加入正式训练目标。

## 选择测量范围

| `--mode` | 执行内容 | 如何使用结果 |
| --- | --- | --- |
| `gemm` | 路由 GMM1、GMM2、dHp、dX、dW1、dW2。比较五种分块、Gate128/Up128 预排与 dW2 末轮减半 | 单独评估矩阵吞吐。dW2 对照取当前的尾轮拆分，其余取 256×256 |
| `wave` | 同样六项，额外对比切波、GMM2 落后一波、dHp 切段和遍历来源起点 | 输入预置，隔离切波与分核开销。dX、dW1、dW2 的两轮使用相同实现，作为波动参照 |
| `pipeline` | 共享六项独立矩阵、共享单跑、路由与共享合流。后两者均对比预置激活与实时执行 SwiGLU | 观察真实本地生产、消费、就绪及等待。整段建模优先看 `full` 的实时列 |
| `all` | 依次执行以上三层，共用矩阵库，并交叉核对 GEMM 与 Wave 的参考输出摘要 | 同一配置做完整分析，保留各层独立结果 |

### 只看计划或生成源码

在仓库根目录进入 `experiments/megamoe/tests/matmulbench`。下面三条命令只需要 Python 标准库，不加载 torch 或 NPU 运行时。

```bash
python -B run.py --mode all --preset p2small --ep 32 --plan-only
python -B run.py --mode all --preset p1 --ep 64 --plan-only
python -B run.py --mode all --preset p1 --ep 128 --generate-only --build /tmp/p1-128-src
```

`--generate-only` 要求全新目录，便于逐项审查生成的形状常量、地址和计算片段。该目录没有可运行的库。后续编译请另用新目录。

### 独立编译、正序和反序

目标为 32 AIC 的 Ascend 950DT，使用与训练相同的 CANN 9.2、CATLASS、torch_npu 环境。先加载 CANN 环境脚本并准备仓库锁定的 CATLASS，默认路径为 `third-party/catlass`，也可以设置 `CATLASS_ROOT`。设置 `SHMEM_ROOT` 指向与训练一致的 SHMEM SDK（默认 `third-party/shmem/install/shmem`）。先确认可见设备空闲。以下示例用一张可见卡，按逻辑编号从 0 开始。

```bash
python -B run.py --mode all --preset p2small --ep 32 --build /tmp/mx-p2 --build-only
python -B run.py --mode all --preset p2small --ep 32 --build /tmp/mx-p2 --devices 1 --output p2-main
python -B run.py --mode all --preset p2small --ep 32 --build /tmp/mx-p2 --devices 1 --output p2-rev --reverse
python -B -m replay.report --mode pipeline p2-main/pipeline p2-rev/pipeline --json > p2-summary.json
```

第一次运行可省略 `--build-only` 这一步，程序会先编译。省略 `--build` 时产物放在新输出目录的 `build/` 下。复用需指定原来的 `--build`，核对生成配置、源码和产物摘要。切换 SDK、CATLASS 或设备工具链时另选构建目录。每轮使用全新的 `--output`，各层生成 `rank_*.json` 与 `summary.json`。只有完成采样并通过精度检查才生成汇总。不要用 `python -O` 禁用校验。

| 预设与模拟 EP | M / H / F / TopK | 全局路由专家 | 本地路由专家 × 每专家行 | 共享行 | 前向首尾 / 稳态组数 |
| --- | --- | ---: | ---: | ---: | ---: |
| `p2small --ep 32` | 4096 / 3584 / 1792 / 8 | 256 | 8 × 4096 | 4096 | 8 / 16 |
| `p1 --ep 64` | 4096 / 7168 / 2304 / 6 | 384 | 6 × 4096 | 4096 | 4 / 8 |
| `p1 --ep 128` | 4096 / 7168 / 2304 / 6 | 384 | 3 × 8192 | 4096 | 4 / 8 |

可覆盖 `--tokens --hidden --ffn --topk --global-experts --ep --ranks-per-node --clamp`。默认每机 8 卡，clamp=10，Gate/Up 均保存 BF16，dW 均为原始 FP32。每来源给每专家的行数为 `M × TopK / 全局专家数`，每专家总行数再乘 EP。共享专家始终只处理本卡 M 行。此回放要求专家和来源均可整分，路由每专家行数、M、H、F 均为 256 的倍数，1024 ≤ H ≤ 8192、F ≤ 8192、TopK ≤ 8。仅模拟同宽单共享专家和已到达本卡的均衡负载。回放使用无副本布局，沿用 dHp 的 FIX 发布、分列梯度消费和稠密专家的 dW2 尾拆。各专家的 dZ 全部就绪后计算 dW2、dX，最后计算 dW1，不模拟等待中借用任务、来宾优先或归主调度。Random、热点、副本归主及通信争用需另行测试。

### 计算与统计边界

- [形状推导](replay/plan.py) 按训练的密集工作区和 UDMA Schedule 开启时的 Wave 规则生成，CPU 测试与训练的 `ConfigureW8A8Dispatch`、`StagedBackwardWavePlan` 对照。前向跨波延续两个矩阵的独立游标，允许一波跨多个专家。反向按来源首行和节点行量推导 dHp 起点与分段。
- [矩阵代码](replay/matrix.cpp) 使用训练 MX 主块、分核、FP32 写回与 dW2 尾拆。前向和反向混合核直接包含训练激活、共享、量化等头文件。[构建时提取逻辑](replay/isolate.py) 从其余通算混合函数取计算片段，替换为已到达本卡的输入和本地就绪条件。升级训练调度时请复查生成的 `fwd_down.hpp`、`bwd_train.hpp` 和计数器语义。
- 预置版使用实时版已产生的下游输入。实时版还执行 BF16 保存、clamp、SwiGLU、梯度、量化和相应的核间等待。反向包含 dP 乘积，排除 dP 汇总、输入量化、Dispatch、Combine、X 重传与重量化、Unpermute、跨卡同步及主机准备。两版的差值包括等待和搬运，无法单独归因于激活指令。
- 每卡默认预热 5 轮，`gemm` 采 24 轮，另两层采 32 轮。可改 `--warmup` 和 `--loops`。矩阵和 Wave 的 Event 每次含 `--batch 4` 次发射，除以发射次数。混合流水每次单独计时，在 Event 外重置标记。各卡和各轮交替测试顺序。
- 矩阵两层在计时前后与逐专家 `npu_quant_matmul` 逐 bit 比较。混合流水检查 11 项输出摘要、BF16 保存及就绪计数，并在逻辑卡 0 对共享六项矩阵做独立逐 bit 复核。激活预置和实时的一致性不能代替对 SwiGLU 数学公式的高精度校验。
- 按 `--peak 864` TFLOP/s 每卡、矩阵有效 FLOPs 计算。合流前向为 `6 × M × H × F × (TopK + 1)`，反向加倍。每卡取中位数再取各卡中位数。dHp 分起点取中位数后在卡内汇总。流水 `sum` 先将同卡同轮前、反向 Event 相加，矩阵层的 `sum_of_isolated_p50` 仅为六项中位数之和。两者均不代表真实 EP 的逐轮最慢卡。
- JSON 中 `base_us` 和 `p50_us` 为对照和候选耗时，`delta_us` 为两列之差，`paired_delta_us` 为逐轮先相减再统计，正值表示候选更慢。合流预置/实时为模式 1/2，共享预置/实时为 0/3。每个结果都有逐卡中位数。按相同配置、库摘要和精度参考汇总，可合并正反序与不同长度的采样。

### 离线复算历史数据

以下数据来自 `train-w8a8@48c38da9` 的独立实验探针，四卡独立回放 P2 Small EP32 均衡工作量。此处列出旧报告的离线复算值。本次 FlexBal 适配另做了单卡冒烟，预热 2 轮、采样 4 轮，实时合流前向 1767.52 µs、反向 3523.08 µs、配对 5299.41 µs。采样量和设备不同，两批数据只用于核对量级。若需分析实际副本权重、FP32 梯度归主和通信重叠，使用 [FlexBench](../flexbench/README.md)。

| 测量 | 前向 µs / MFU | 反向 µs / MFU | 前反向 µs / MFU |
| --- | ---: | ---: | ---: |
| 共享单跑，预置 | 200.34 / 91.19% | 399.82 / 91.38% | 600.19 / 91.31% |
| 共享单跑，实时 | 286.07 / 63.86% | 410.61 / 88.98% | 696.90 / 78.64% |
| 路由和共享合流，预置 | 1748.65 / 94.02% | 3384.50 / 97.16% | 5134.06 / 96.07% |
| 路由和共享合流，实时 | 1768.30 / 92.98% | 3535.95 / 93.00% | 5329.32 / 92.55% |

路由六项独立基准首轮求和为 4493.276 µs、97.58%，按 Wave 切分的正反序合并值为 4493.605 µs、97.57%。仅在持有该批原始归档时加 `--legacy-p2`，分别在解压后的根目录下保留 `reports.sha256`、`results.sha256`、`act_results.sha256` 与对应的原始子目录。归档不随仓库分发。

```bash
python -B -m replay.report --legacy-p2 --mode gemm "$GEMM/main"
python -B -m replay.report --legacy-p2 --mode wave "$WAVE/main" "$WAVE/reverse"
python -B -m replay.report --legacy-p2 --mode pipeline "$ACT/main" "$ACT/reverse" "$ACT/more"
python -B -m pytest --confcutdir=. -q test_matmulbench.py test_replay.py
```

## 原有前向分块入口

未传 `--mode` 时沿用原来的前向测试和 `summarize.py`。它支持单专家、分核游标重置和手工分段。

用同一份输入比较 GMM1 和 GMM2 的分块。每张 Ascend 950DT 独立发射 32 个 AIC，单机 8 卡可并行采样。基准不创建 EP 通信组，不需要 SHMEM 或训练 wheel。它只运行矩阵乘，输入与权重在开始计时前均已就绪。

## 构建

使用训练仓库锁定的 CATLASS、CANN 9.2 和包含 torch_npu 的 Python 环境。在仓库根目录执行。若 CATLASS 未放在 `third-party/catlass`，可设置 `CATLASS_ROOT` 指向对应源码目录。先加载 CANN 环境，使 `ASCEND_HOME_PATH` 和运行库路径生效。

```bash
cd experiments/megamoe/tests/matmulbench
bash build.sh build-mx
lib=$PWD/build-mx/libmatmulbench.so
```

构建目录必须是新目录。构建产物和源码摘要见 `build-mx/SHA256SUMS`。这些模板只编入独立测试库，不改变训练算子或正式包的编译时间。

## 复测 P2 Small

每个路由专家 4096 行，分给同一张卡的 8 个专家使用不同的 X 和权重。每个阶段一次发射，32 个 AIC 在整个阶段连续取任务。第一和最后一个专家分别等分成两波，得到 `8,8,16,16,16,16,16,16,8,8` 个 M256 组。每种分块沿用这组逻辑边界。第二轮带 `--reverse` 可复查顺序影响。

```bash
python -B run.py --lib "$lib" --output p2 --devices 8 \
  --shape 3584x1792 --rows 4096 --experts 8 --split-edges --packed-x \
  --tiles 256x256 128x256 256x128 128x128 128x128k512 \
  --warmup 5 --loops 24 --batch 4
python -B summarize.py p2 --devices 8 > p2.csv
```

以下场景用于分解收益。每轮使用新输出目录。单卡运行时去掉 `--devices 8`，汇总命令改用 `--devices 1`。

| 目的 | 运行参数 |
| --- | --- |
| 单专家或孤立波 | `--shape 3584x1792 --rows 4096 2048 --packed-x` |
| 看末轮是否被相邻波抵消 | 同上面 P2 多专家命令，额外加 `--reset-cursor`，让每波从 0 核开始。生产路径会继续轮转。该对照不插入同步 |
| 区分 X 行距的影响 | 取消 `--packed-x`，使用两个连续平面 |
| 固定 4 组的均衡输入 | `--shape 3840x1920 --shape 4096x2048 --rows 4096 --experts 8 --wave-rows 1024 --packed-x` |
| 扫小 shape | 重复传入 `--shape HxF`，H 和 F 均要求按 128 对齐。每专家行数由 `--rows` 指定 |

`--split-edges` 只将首尾专家各平分两段，要求至少 2 个专家，单专家行数为 512 的倍数。`--wave-rows` 要求每段为 256 的倍数且能整分单专家行数。这两个选项互斥，不指定则每个专家一段。按实际调度选择边界，不能把 P2 的分段直接当作 P1 的分段。

## 计算与验证口径

- 复用训练的 [MegaMoeBlockMmadMx](../../csrc/kernels/mega_moe/catlass_gmm/block_mmad_mx.hpp) 及 [TunedMxPolicy](../../csrc/kernels/mega_moe/catlass_gmm/w8a8_tuning.hpp)。A 沿 K 每 32 个值量化，B 采用 32×32 块量化。数据为 E4M3，scale 为 E8M0。GMM1 由同一核连续执行 Gate 和 Up 两个投影，分别写入 GM。GMM2 只做 Down。GMM2 的输入独立生成。
- `--packed-x` 复用训练的行距布局，按 TopK 8 预留权重区。H3584 的 X 占 3584 B，scale 112 B 补齐到 128 B，再留 32 B，3744 B 行包在接收端对齐到 3840 B。只测从 GM 消费的代价。GMM2 始终读取紧凑平面。
- 所有候选复用训练的编译期流水策略，按分块、L1 容量和事件预算选参。当前五种分块都使用三级数据缓冲和两级 Scale 缓冲。常规四个 M×N 候选使用 L1 K256、L0 K128，按实际完整列宽给 N128 和 N256 相同的预取机会。`128x128k512` 使用 L1 K512、L0 K256，每级 Scale 覆盖 8 个 K512 块，与常规候选的 16 个 K256 块同样覆盖 4096 个 K 元素。
- 每张卡每个分块计时前先填充 NaN，再对每个专家的 `torch_npu.npu_quant_matmul` 参考做全量 BF16 字节比较。任一项失败中止该卡。JSON 保留参考 SHA-256、各次时间及配置。不同卡和分块的同一算例必须使用同一参考摘要。
- 关闭主机任务队列，在同一流上用 NPU Event 包围一批发射，除以 `batch`。每轮反转分块顺序。预热、量化、打包、校验均不计时。先对各卡取样本中位数，再取各卡中位数，另列最慢卡中位数。卡间没有同步，不能把不同卡的第 i 次样本配成集体算子的同一轮。
- GMM1 有效计算量为 `4 × experts × M × F × H`，GMM2 为 `2 × experts × M × H × F`。默认每卡按 864 TFLOP/s 计算 MFU，汇总可用 `--peak` 覆盖。`reduction_pct` 为相对 256×256 的耗时降低百分比，正值代表更快。`faster_cards` 为在本卡上快于对照的卡数。
- 计时包含 GM 读取、scale 搬运、MMAD、FIX、分核和发射。不含 Dispatch、SwiGLU、共享专家、Combine、生产者 ready 等待或训练中 GMM1/GMM2 交错。重复发射会复用输入，缓存命中率也可能不同。选择训练分块前需另测完整前向。
