# MegaMoE 训练包与整网兼容性

同一个源码树按构建模式选择设备入口。框架通过 `deep_ep_experimental.megamoe` 导入公开接口。只有需要诊断时才读取扩展属性。不要通过复制不同 wheel 中的动态库来组合能力。

| 构建模式 | 主扩展 `_C` | 独立扩展 | 适用路径 |
|---|---|---|---|
| `flexbal_train` | FlexBal，协议 16 | 无 | 整网 W8A8，MoonEP、单槽复用、FP32 dW、重算 |
| `flexbal_dev` | FlexBal，协议 16 | 无 | 保留窄配置限制的算子迭代。需完整注册权重，不用于验证单槽 provider |
| `w8a8_train` | FlexBal，协议 16 | `_native_C` | 同一环境使用普通 W8A8 和 FlexBal |
| `bf16_train` / `bf16_dev` | BF16，协议 6 | 无 | BF16 训练 |
| `train` / `full` | BF16，协议 6 | `_native_C`、`_flexbal_C` | 两种精度共存，`full` 还含推理 |

## 快速编译

先按仓库的依赖锁准备 CANN、Torch、CATLASS 和 SHMEM。使用同一 checkout 的 SDK、头文件、设备库与运行库。构建和打包时校验 `dependencies.lock.json`，跨分支切换时先核对锁定版本。下面的命令在仓库根目录执行。

```bash
export DEEPEP_NPU_ARCH=Ascend950 DEEPEP_BUILD_MEGAMOE=ON
export DEEPEP_MEGAMOE_BUILD_MODE=flexbal_train
export DEEPEP_MEGAMOE_UDMA=ON DEEPEP_MEGAMOE_TIMER=OFF
export DEEPEP_MEGAMOE_OBJECT_CACHE="$HOME/.cache/megamoe/$DEEPEP_MEGAMOE_BUILD_MODE"
mkdir -p -m 700 "$DEEPEP_MEGAMOE_OBJECT_CACHE"
export CMAKE_BUILD_PARALLEL_LEVEL=8
python -m pip wheel --no-deps --no-build-isolation -v . -w "dist/$DEEPEP_MEGAMOE_BUILD_MODE"
```

切换模式后重新设置缓存目录和输出目录。相同模式复用构建目录，重新执行最后一行。首次从原先同时生成 BF16 与 FlexBal 扩展的旧包升级时使用独立构建目录和干净的安装环境，避免同名旧库残留。

`flexbal_train` 和 `flexbal_dev` 各自只编译 W8A8 前向、反向与 `moonep_rank` 三个 MegaMoE 设备对象。副本准备位于 `moonep_rank`。两个模式沿用 `_C` 和 `libmegamoe_kernel.so`，并传递真实构建模式。全量训练保留独立扩展与传统放置入口。前后向共用对应的 W8A8 源码，涉及条件编译的改动仍需分别回归。

## 整网接入

- 直接管理训练缓冲时，使用 `SymmBuffer(..., mma_type="fp8xfp8", need_grad=True, flexbal=True)`。使用单槽时指定 `symmetric_weight_layers=1`。不传 `flexbal=True` 会选择普通 W8A8，需使用含普通入口的包。
- 通过 `prepare_w8a8_weights(w1, w2, shared_weights=(sw1, sw2), phase="both")` 可在没有缓冲区时生成本地快照。独立准备不等于注册对称槽。注册时传同一 `sym_buffer` 与 `symmetric_layer=0`，也可通过 `prepare_quantized_w8a8_weights` 和 `register_w8a8_weights` 使用框架已量化权重。
- 单槽跨层复用时，前向准备 `phase="forward"`。反向由 `backward_weights_provider` 恢复**相同参数版本**，使用 `phase="backward"`。不保存 Gate/Up 时用 `phase="backward_recompute"` 提供重算所需的 W1。不得在仍有读者使用时覆盖槽位。
- 单层适配器 `FlexBalTrain` 适用于 `flexbal_train` 和 `flexbal_dev`。所有 rank 一起调用 `prepare(x, w1, w2, sw1, sw2)`，完成该版本的反向后再更新权重和重新准备，最终一起调用 `close()`。多层单槽复用使用上一项的显式入口。
- 设备计划的 `snapshot` 与公共 `FixedOwnerPlan` 共享类型和配额实现，可直接传给 `balancing_plan.remap_physical_ids`。无需转换对象或关闭类型检查。

## 本次验收

运行时代码为 `d88610b9`，基于 BF16 分支 `f5067486`。后续提交仅涉及包校验脚本、测试和文档。独立 W8A8 参考来自 `269b1357`，按隔离后的包路径调整私有导入。首次 EP16 测试发现设备计划和公共重映射函数使用了两个同名 Python 类型。现共用公共实现，仍执行原有类型检查。

### 构建与回归

- Ascend 950，CANN 9.2.1，Torch 2.10.0，torch_npu 2.10.0.post7，SHMEM `5dd4c371`。保留锁定 SDK，按 wheel 校验头文件和运行库哈希，校验脚本指定源码目录时还检查分支锁定版本。
- 对 `c888c92d` 使用空构建目录与空设备对象缓存，已有 SDK 不计入。到安装和导入通过，`flexbal_train` 用时 464 秒，`bf16_train` 用时 596 秒。修复 Python 计划类型后，两个包分别用时 51 和 49 秒，重打包前后各自三份原生库 SHA256 一致。这组数据不代表修改设备内核后的编译耗时。
- `flexbal_train` 设备目标无改动重建用时 0.215 秒。通过 Make 的 `-n -W` 检查前向 unpermute 和反向主头文件，每次只计划重建对应的一个设备对象。七种模式全部通过 CMake 配置检查。按 flexbal_train、flexbal_dev、bf16_train、bf16_dev、w8a8_train、train、full 顺序，MegaMoE 设备对象数量为 3、3、4、4、6、10、11。只有前述两个 train 包实际编译并运行。
- 主机回归共 228 个不同用例。Windows 通过 225 项，余下的 CMake 源码暂存与两个 Linux 缓存权限用例在 Linux 通过。包含从 W8A8 分支 cf8e628f 原样保留的 11 项已量化权重契约测试，覆盖共享 W1 原始列布局、重算、别名和非法输入。

### 200B 单层，P50-corr 派生路由

每卡 4096 token，H3584、F1792、E256、Top8、一个共享专家，接收容量 78080，clamp 10。EP16 将相邻两个源的前半和后半拼成一个源。EP8 将连续四个源各自对应的四分之一拼接，保留专家编号。不同 EP 的结果不能当作同一工作负载下的精度间加速比。

Timer OFF，5 次预热、30 次采样，前后向间隔至少 2 ms。先在每个 rank 内配对，再取各轮最慢 rank，表中为 P50。BF16 和 W8A8 分别使用 432 和 864 TFLOP/s/卡的名义峰值，包含共享专家的有效计算。重算行也按同一有效计算量统计。

| 包与路径 | EP | 校验 | 主核 F / B / F+B，ms | 主核 MFU，% | Event F / B / F+B，ms | Event MFU，% |
|---|---:|---|---|---|---|---|
| BF16 保存 X | 16 | 112 项容差通过 | 3.8294 / 8.1394 / 11.9689 | 85.87 / 80.80 / 82.42 | 5.6195 / 8.3595 / 13.7663 | 58.52 / 78.67 / 71.66 |
| W8A8 单槽 provider | 8 | 64 项逐位通过 | 2.8024 / 7.8959 / 10.7057 | 58.67 / 41.65 / 46.07 | 7.2329 / 12.6029 / 19.8452 | 22.73 / 26.09 / 24.85 |
| W8A8 Megatron + 行主序 + 重算 | 8 | 64 项逐位通过 | 2.7588 / 14.1499 / 16.9125 | 59.60 / 23.24 / 29.16 | 3.5060 / 14.5264 / 18.0407 | 46.90 / 22.64 / 27.34 |

- BF16 保存 X EP16，普通 BF16 与均衡入口对照，最大相对 RMS 误差 0.0017221。最小主核间隔 2.421 ms。
- W8A8 单槽 provider EP8，未拆分 dW 最大相对 L2 为 1.01e-06，物理分配与 CPU 一致。最小主核间隔 8.679 ms。
- W8A8 Megatron + 行主序 + 重算 EP8，未拆分 dW 最大相对 L2 为 1.01e-06，物理分配与 CPU 一致。最小主核间隔 2.820 ms。

W8A8 单槽路径额外核对了离线共享权重准备和 `FlexBalTrain` 与框架单槽调用的输出、dX、路由梯度及四份 FP32 dW。行主序与重算组合使用独立注册路径。测试结果只覆盖表中列出的组合。单节点无法验证跨机 QP。未进行整网训练、跨分支合并或 EP32 同机性能回归。
