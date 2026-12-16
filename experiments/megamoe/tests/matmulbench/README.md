# W8A8 训练前向矩阵乘分块基准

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
- 常规四个 M×N 候选使用 L1 K256、L0 K128，按实际完整列宽给 N128 和 N256 相同的预取机会。额外候选 `128x128k512` 同时将 L1 K 改为 512、L0 K 改为 256、scale 覆盖块数从 16 改为 8，按联合改动解读。
- 每张卡每个分块计时前先填充 NaN，再对每个专家的 `torch_npu.npu_quant_matmul` 参考做全量 BF16 字节比较。任一项失败中止该卡。JSON 保留参考 SHA-256、各次时间及配置。不同卡和分块的同一算例必须使用同一参考摘要。
- 关闭主机任务队列，在同一流上用 NPU Event 包围一批发射，除以 `batch`。每轮反转分块顺序。预热、量化、打包、校验均不计时。先对各卡取样本中位数，再取各卡中位数，另列最慢卡中位数。卡间没有同步，不能把不同卡的第 i 次样本配成集体算子的同一轮。
- GMM1 有效计算量为 `4 × experts × M × F × H`，GMM2 为 `2 × experts × M × H × F`。默认每卡按 864 TFLOP/s 计算 MFU，汇总可用 `--peak` 覆盖。`reduction_pct` 为相对 256×256 的耗时降低百分比，正值代表更快。`faster_cards` 为在本卡上快于对照的卡数。
- 计时包含 GM 读取、scale 搬运、MMAD、FIX、分核和发射。不含 Dispatch、SwiGLU、共享专家、Combine、生产者 ready 等待或训练中 GMM1/GMM2 交错。重复发射会复用输入，缓存命中率也可能不同。选择训练分块前需另测完整前向。
