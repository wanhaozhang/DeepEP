# MegaMoE FlexBal EP32 反向 sharedHomes 分工扫描复现

本目录保存 2026-12-21 的一次同机筛选。基线 A4 为 `4bec69bb30094673767497249a4347f83485bfae`。S4 只改反向静态掩码的生成和读取。上游 `fc1a049d` 已使用另一套 HomeMask 快照、索引和精度逻辑。本实验只在下述基线上重放，保留当前分支的默认实现。没有在新版上测得这些数字。

|版本|配对主核 P50 / P95 (ms)|MFU|完整 Event P50 / P95 (ms)|
|---|---|---|---|
|A4|7.231754 / 7.303440|68.2062%|7.737353 / 7.954468|
|S4|7.111933 / 7.187135|69.3553%|7.577929 / 7.700030|

S4 主核 P50 减少 119.821 µs，反向单项 P50 减少 118.808 µs。完整 Event P50、P95 分别减少 159.424、254.438 µs。四批均通过 32 卡 × 8 项逐 bit 对比。离 80% 的 6.16562688 ms 上限还差 946.306 µs。尚未做正式 A/B/B/A 和独立复测。三次被 SIGTERM 中断的 Event 运行均已排除。

## 机制与适用范围

原实现中每卡 96 条通道各读 32 × 8 个 guest 映射。S4 让 32 个 AIV0 各读一排 8 个 guest，写入本卡 owner GET 暂存区的前 2 KiB，每个生产者独占 64 B。AIV1 继续重置 ready。保留 DSB 和原始两次混合同步，第一次之后各通道读取 32 个部分掩码并执行 OR，第二次之后才允许 GET 复用。映射读取和掩码读取合计由 24,576 降至 3,328，另有 32 次写。动态 Active、epoch、tile ready 和归约顺序保持不变。形状、FP32、GET、地址对齐和 block 数等条件见 [s4.patch](s4.patch)，不满足时走原路径。

## 离线复核

在本目录运行 `python score.py`。它读取 [rounds.json](rounds.json) 中两种独立批次各 30 个已归约样本。该文件只支持分位数和 MFU 复算。逐卡摘要、实际加载和正确性检查需要下述运行生成的原始报告。

## 准备三个独立目录

在完整 Linux checkout 的仓库根目录执行。需要能解析基线提交。保留三个目录的分工，避免测试代码进入计时包。

```bash
set -euo pipefail
export KIT="$PWD/experiments/megamoe/results/ep32-shared-homes"
export WORK=$(mktemp -d)
BASE=4bec69bb30094673767497249a4347f83485bfae
for name in A4 S4 driver; do
  git worktree add --detach "$WORK/$name" "$BASE"
done
git -C "$WORK/S4" apply --index "$KIT/s4.patch"
test "$(git -C "$WORK/S4" write-tree)" = e97d3fe59b4c01df61f8ca6767fe6a80a2ebcc4d
git -C "$WORK/driver" apply "$KIT/evidence.patch"
export DRIVER="$WORK/driver"
echo "2c3b404b4b43340e4e7eb3d545719af495f82864ee0ad52cc3136373202c91bc  $DRIVER/experiments/megamoe/tests/w8a8/run_flexbal_training.py" | sha256sum -c -
```

## 编译

使用相同的 Ascend 950DT 32 核环境、CANN 9.2.0、Python 3.12、torch 2.10.0+cpu、torch_npu 2.10.0.post7。按基线仓库安装构建依赖，指定双 QP HCOM UDMA SHMEM `89b76a211a5229c55f14b86c3f90499c56d98885` 的安装目录 SHMEM_ROOT 和 CATLASS `2b4bd7cbf7e67ebab23d7d5a99d472c83f90d9a1` 的源码目录 CATLASS_ROOT。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export DEEPEP_NPU_ARCH=Ascend950 DEEPEP_BUILD_MEGAMOE=ON DEEPEP_MEGAMOE_UDMA=ON
export DEEPEP_MEGAMOE_BUILD_MODE=w8a8_train DEEPEP_MEGAMOE_TIMER=OFF DEEPEP_MEGAMOE_TIMER_DETAIL=OFF
export MAX_JOBS=3 CMAKE_BUILD_PARALLEL_LEVEL=3
for name in A4 S4; do
  (cd "$WORK/$name"
   export DEEPEP_MEGAMOE_OBJECT_CACHE="$WORK/cache-$name"
   python -m pip wheel --no-build-isolation --no-deps . -w "$WORK/wheel-$name"
   python -m zipfile -e "$WORK/wheel-$name/"*.whl "$WORK/pkg-$name")
done
```

## 四机运行

使用同一组 4 × 8 卡，固定节点顺序。准备有权使用的 P50-corr 路由文件 `dev_p50_corr.npy`，SHA-256 为 `6f80711cf8074b2adf8fdda56ec79b68b2e8196e14bfd50ec0fbac214208e1a8`。输入数据和机器配置需自行提供。将 KIT、DRIVER 和两个 pkg 目录放到各节点可读的相同绝对路径。每批指定新的共享输出目录 JOB 和两个空闲端口。检查四机健康、独占和拓扑，使用干净环境，不覆盖自动流水策略。

每台分别导出 INDEX（0 至 3）、本机 HCCL_IF_IP 和 GLOO_SOCKET_IFNAME，四台导出相同的 MASTER_ADDR（节点 0 地址）、MASTER_PORT、SHMEM_PORT、ROUTE（绝对路径）、KIT、DRIVER、WORK 和共享结果根目录 OUT。一次只执行一批，四台同时运行同一条命令。依次使用 A4 kernel、A4 event、S4 kernel、S4 event。每批结束核查所有进程和日志，再换端口及批次。

```bash
name=A4
mode=kernel
export PKG="$WORK/pkg-$name" JOB="$OUT/$name-$mode"
bash "$KIT/run.sh" "$mode"
```

[run.sh](run.sh) 固定 M4096、H3584、F1792、Top8、256 路由专家和一个共享专家、2D MXFP8、BF16 TopK 权重、FP32 dW、X 重传、设备比例规划。预热 5 轮，采样 30 轮。主核批用 device 对齐，Event 批不强制额外启动同步。逐机检查驱动、实际加载库摘要、掩码 [31,15]、14839、2494980 和运行日志。中断、外部混跑、报错、加载漂移和缺样均排除，即使包装脚本返回 0。原始报告含本地路径，分享前脱敏。

## 复算与主机测试

```bash
cd "$WORK"
python "$KIT/score.py" "$OUT"/{A4-kernel,A4-event,S4-kernel,S4-event}/result/report.json
git -C "$WORK/S4" apply "$KIT/host-test.patch"
mkdir -p stub/mc2_common stub/timer
touch stub/kernel_operator.h stub/mc2_common/mc2_kernel_utils.hpp stub/timer/ascend_timer_device.hpp
g++ -std=c++17 -O2 -UNDEBUG -Istub -IS4/experiments/megamoe/csrc \
  S4/experiments/megamoe/tests/w8a8/owner_sum_test.cpp -o owner_sum
./owner_sum
```

[score.py](score.py) 先逐轮计算 max_rank(F_rank + B_rank)，独立 Event 取 max_rank(complete_rank)。P50 为排序第 15、16 项平均，P95 取第 29 项，MFU 为 100 × 4.932501504 ms / 配对 P50。两个 Event 分位数分别用未舍入值比较。脚本还会从实测副本表生成并校验主机测试输入 placement-i32.bin。主机模拟检查 16,512 个掩码及 1,585,152 次读取，跨核可见性仍需设备验证。回退时选择 A4 的 pkg。
