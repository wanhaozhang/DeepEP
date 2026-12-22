# MegaMoE FlexBal EP32 反向 sharedHomes 分工扫描复现

直接检出 `perf/ep32-shared-homes` 即可构建实测 S4。生产源码基于 `4bec69bb30094673767497249a4347f83485bfae`，头文件与 2026-12-21 的实测内核一致。新版上游 `fc1a049d` 使用另一套快照和精度逻辑。下列数据仅适用于此分支的固定负载。

|版本|配对主核 P50 / P95 (ms)|MFU|完整 Event P50 / P95 (ms)|
|---|---|---|---|
|A4|7.231754 / 7.303440|68.2062%|7.737353 / 7.954468|
|S4|7.111933 / 7.187135|69.3553%|7.577929 / 7.700030|

S4 主核 P50 减少 119.821 µs，反向单项 P50 减少 118.808 µs。完整 Event P50、P95 分别减少 159.424、254.438 µs。四批均通过 32 卡 × 8 项逐 bit 对比。离 80% 的 6.16562688 ms 上限还差 946.306 µs。尚未做正式 A/B/B/A 和独立复测。三次被 SIGTERM 中断的 Event 运行均已排除。

## 机制与适用范围

原实现中每卡 96 条通道各读 32 × 8 个 guest 映射。S4 让 32 个 AIV0 各读一排 8 个 guest，写入本卡 owner GET 暂存区的前 2 KiB，每个生产者独占 64 B。AIV1 继续重置 ready。保留 DSB 和原始两次混合同步，第一次之后各通道读取 32 个部分掩码并执行 OR，第二次之后才允许 GET 复用。映射读取和掩码读取合计由 24,576 降至 3,328，另有 32 次写。动态 Active、epoch、tile ready 和归约顺序保持不变。形状、FP32、GET、地址对齐和 block 数等条件见 [反向调度](../../csrc/kernels/mega_moe/stage/mega_moe_w8a8_schedule_backward.hpp)和[静态掩码](../../csrc/kernels/mega_moe/common/mega_moe_gradient_tiles.hpp)，不满足时走原路径。

## 离线复核

在本目录运行 `python score.py`。它读取 [rounds.json](rounds.json) 中两种独立批次各 30 个已归约样本。该文件只支持分位数和 MFU 复算。逐卡摘要、实际加载和正确性检查需要下述运行生成的原始报告。

## 直接检出并编译 S4

四机均用 Linux AArch64、Ascend 950DT 32 核、CANN 9.2.0、Python 3.12、torch 2.10.0+cpu 和 torch_npu 2.10.0.post7。按[构建指南](../../../../docs/build.md)准备编译工具和 URMA 依赖。选择可供四机读取的目录放置代码和构建产物。只需在一台构建机上编译一次。

```bash
git clone --branch perf/ep32-shared-homes --single-branch --recurse-submodules https://github.com/meng-jia/DeepEP.git DeepEP-S4
cd DeepEP-S4
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export KIT="$PWD/experiments/megamoe/results/ep32-shared-homes"
export WORK="$PWD/../ep32-build-$(date +%s)"
export CATLASS_ROOT="$PWD/third-party/catlass"
python -m pip install -r requirements-build.txt
python scripts/build_shmem.py
export SHMEM_ROOT="$PWD/third-party/shmem/install/shmem"
bash "$KIT/build.sh"
```

子模块锁定双 QP HCOM UDMA SHMEM `89b76a211a5229c55f14b86c3f90499c56d98885` 和 CATLASS `2b4bd7cbf7e67ebab23d7d5a99d472c83f90d9a1`。若已有同版本 SHMEM SDK，跳过构建 SHMEM 的命令并将 SHMEM_ROOT 设为含 deepep-sdk.json 的 SDK 目录。[build.sh](build.sh) 校验两份内核源码的 SHA-256，使用 TIMER=OFF 的 w8a8_train 配置，在 WORK 下生成 wheel-S4 和 pkg-S4。每次重编用新的 WORK。构建与评分均无需切换版本或应用补丁。

## 四机运行

使用同一组 4 × 8 卡，固定节点顺序。准备有权使用的 P50-corr 路由文件 `dev_p50_corr.npy`，SHA-256 为 `6f80711cf8074b2adf8fdda56ec79b68b2e8196e14bfd50ec0fbac214208e1a8`。输入数据和机器配置需自行提供。四机须能用相同绝对路径访问完整 checkout、KIT 和 WORK/pkg-S4。每批指定新的共享输出目录 JOB 和两个空闲端口。检查四机健康、独占和拓扑，使用干净环境，不覆盖自动流水策略。

每台分别导出 INDEX（0 至 3）、本机 HCCL_IF_IP 和 GLOO_SOCKET_IFNAME，四台导出相同的 MASTER_ADDR（节点 0 地址）、MASTER_PORT、SHMEM_PORT、ROUTE（绝对路径）、KIT、WORK 和共享结果根目录 OUT。一次只执行一批，四台同时运行同一条命令。先运行 S4 kernel，再将 mode 改为 event 运行 S4 event。每批结束核查所有进程和日志，再换端口及批次。

```bash
name=S4
mode=kernel
export PKG="$WORK/pkg-$name" JOB="$OUT/$name-$mode"
bash "$KIT/run.sh" "$mode"
```

[run.sh](run.sh) 固定 M4096、H3584、F1792、Top8、256 路由专家和一个共享专家、2D MXFP8、BF16 TopK 权重、FP32 dW、X 重传、设备比例规划。预热 5 轮，采样 30 轮。主核批用 device 对齐，Event 批不强制额外启动同步。逐机检查驱动、实际加载库摘要、掩码 [31,15]、14839、2494980 和运行日志。中断、外部混跑、报错、加载漂移和缺样均排除，即使包装脚本返回 0。原始报告含本地路径，分享前脱敏。

## 复算与主机测试

在有权读取报告的机器执行。只测 S4 时可验证 MFU、完整 Event 数值及逐 bit 正确性。判定 Event 退化还需同机基线。

```bash
cd "$WORK"
python "$KIT/score.py" "$OUT"/{S4-kernel,S4-event}/result/report.json
SRC=$(cd "$KIT/../../../.." && pwd)
mkdir -p stub/mc2_common stub/timer
touch stub/kernel_operator.h stub/mc2_common/mc2_kernel_utils.hpp stub/timer/ascend_timer_device.hpp
g++ -std=c++17 -O2 -UNDEBUG -Istub -I"$SRC"/experiments/megamoe/csrc \
  "$SRC"/experiments/megamoe/tests/w8a8/owner_sum_test.cpp -o owner_sum
./owner_sum
```

[score.py](score.py) 先逐轮计算 max_rank(F_rank + B_rank)，独立 Event 取 max_rank(complete_rank)。P50 为排序第 15、16 项平均，P95 取第 29 项，MFU 为 100 × 4.932501504 ms / 配对 P50。两个 Event 分位数分别用未舍入值比较。脚本还会从实测副本表生成并校验主机测试输入 placement-i32.bin。主机模拟检查 16,512 个掩码及 1,585,152 次读取，跨核可见性仍需设备验证。回退时选择 A4 的 pkg。

## 可选的独立 A4 基线

仅在需要同机比较时额外构建原始 A4。保留当前 checkout 的 KIT、WORK、CATLASS_ROOT、SHMEM_ROOT。在仓库根目录运行以下命令。A4 和 S4 共用本分支的采证驱动，区别仅为运行包。

```bash
git worktree add --detach "$WORK/A4" 4bec69bb30094673767497249a4347f83485bfae
(
  cd "$WORK/A4"
  export DEEPEP_NPU_ARCH=Ascend950 DEEPEP_BUILD_MEGAMOE=ON DEEPEP_MEGAMOE_UDMA=ON
  export DEEPEP_MEGAMOE_BUILD_MODE=w8a8_train DEEPEP_MEGAMOE_TIMER=OFF DEEPEP_MEGAMOE_TIMER_DETAIL=OFF
  export MAX_JOBS=3 CMAKE_BUILD_PARALLEL_LEVEL=3 DEEPEP_MEGAMOE_OBJECT_CACHE="$WORK/cache-A4"
  python -m pip wheel --no-build-isolation --no-deps . -w "$WORK/wheel-A4"
  python -m zipfile -e "$WORK/wheel-A4/"*.whl "$WORK/pkg-A4"
)
```

四机运行步骤中将 name 设为 A4，分别运行 kernel 和 event，使用独立输出目录。四份报告齐全后执行以下命令。

```bash
cd "$WORK"
python "$KIT/score.py" "$OUT"/{A4-kernel,A4-event,S4-kernel,S4-event}/result/report.json
```
