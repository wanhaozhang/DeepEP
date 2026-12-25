# MegaMoE BF16 框架接入指南

均衡路由可用 Native 直接执行。需要 MoonEP 在线分配副本时用 FlexBal。两条训练路径均能在主核内融合一个本地共享专家，并在反向从源端重新派发输入。路由和共享专家的 Gate/Up 均保存 BF16。路由专家使用同一份连续权重完成前向和反向，无需预先转置。

## 初始化与通信

先在每个进程选择本地 NPU，并建立 EP 组。构造和销毁 Buffer、前向及反向都要由组内各 rank 按一致的顺序执行。一个进程同一时刻只持有一个活动的通信会话。

| 条件 | 通信启动方式 |
|---|---|
| 传入 `ProcessGroup` 或 `StoreGroup`，环境中没有 `DEEPEP_SHMEM_ENDPOINT` | 组内 rank 0 生成一次唯一标识，经组广播后使用 `ACLSHMEMX_INIT_WITH_UNIQUEID` |
| 显式设置有效的 `DEEPEP_SHMEM_ENDPOINT` | 保持 `ACLSHMEMX_INIT_WITH_DEFAULT`，沿用原有地址校验 |

以上规则同时适用于 BF16 和 W8A8 的训练与推理。所有进程的配置必须一致。要使用自动初始化，请移除该环境变量。空字符串仍会进入显式配置校验。`ProcessGroup` 支持 Gloo 和 HCCL。

训练使用 UDMA 时，端口加权依赖支持 `ACLSHMEM_HAS_UDMA_PORT_WEIGHTED_QPS` 的 SHMEM。旧 SDK 可编译通用路径，显式请求加权会报错。自动初始化与端口加权相互独立。

## 张量与容量

| 参数 | 形状与要求 |
|---|---|
| `x`、`y`、`dy` | 连续 BF16 `[M, H]`。`y` 写入前应为不要求梯度的独立缓冲区 |
| `ids`、`p` | 连续 `[M, K]`。逻辑专家 ID 使用 int32，路由权重使用 FP32 或 BF16 |
| `w1`、`w2` | 连续 BF16 `[home, 2*F, H]`、`[home, H, F]`，`home = num_experts // world_size` |
| `sw1`、`sw2` | 共享专家的连续 BF16 权重，形状为 `[1, 2*Fs, H]` 和 `[1, H, Fs]`。共享宽度 `Fs` 为正且按 64 对齐 |

同一次调用的所有张量放在 Buffer 对应的设备上。`num_max_tokens_per_rank` 是本地输入行数上限，`max_recv_tokens` 限制每个执行 rank 的接收行数。分配容量时考虑最坏路由偏载和规划后各 rank 的实际行数。平均值 `M*K` 不能保证容纳所有分布。

## 构造训练 Buffer

下面两段代码共用同一套形参。`group` 是已经建立的 EP 组，`ranks_per_node` 是每个节点在组内的实际 rank 数。`capacity` 与 `layers` 分别表示接收容量和要常驻的路由权重层数。使用带 UDMA 的训练构建。

```python
import torch
from deep_ep_experimental import megamoe as mm


def make_buffer(group, num_experts, max_tokens, k, h, f, capacity,
                ranks_per_node, *, flexbal, shared, layers=1):
    args = (group, num_experts, max_tokens, k, h, f)
    common = dict(max_recv_tokens=capacity, ranks_per_node=ranks_per_node)
    if flexbal:
        return mm.BalancedBF16Buffer.fast(
            *args, **common,
            symmetric_weight_layers=layers,
            fuse_shared_and_redispatch=shared,
            redispatch_x=shared,
        )
    return mm.SymmBuffer(
        *args, **common,
        mma_type="bf16xbf16", need_grad=True,
        num_shared_experts=int(shared),
        gmm1_save_type="bf16", shared_gmm1_save_type="bf16",
        save_dispatched_x=not shared, redispatch_x=shared,
        udma_stages=31,
    )
```

- **Native** 通过 `num_shared_experts=1` 融合共享专家。`redispatch_x=True` 让反向重新取得输入，省去前向保存的派发行。无共享专家时上例保留派发行。
- **FlexBal** 通过 `BalancedBF16Buffer.fast` 默认启用对称权重区、异步派发、分块归主和核内恢复。默认副本槽数等于 `home`。此时 EP8、16、32、64、128 选择 `moonep_rank_proportional`，其余支持的配置回退到 `tile`。`fast` 的 `redispatch_x` 默认值为 `False`。上例在融合共享专家时明确打开源重派发，此时底层不会再保存派发行。
- 异步路径可能将规划状态检查后移。需要在调用中同步检查时，可给 `fast` 传入 `async_dispatch=False`。已有 `BalancedBF16Buffer` 和 `balanced_bf16_mega_moe` 调用可以继续使用。

## 注册参数与训练

Native 可直接使用框架持有的路由权重。FlexBal 的快速入口要求路由权重位于当前 Buffer 的 `SymmetricWeightArena` 中。每个活跃层分配独立槽位。以下两种方式任选一种。

- **直接注册**。调用 `w1, w2 = buf.allocate_symmetric_weights(slot=i)`，在 `torch.no_grad()` 下初始化，再作为框架参数注册。优化器应原地更新并保留底层存储。
- **从已有权重复制**。调用 `w1, w2 = buf.stage_symmetric_weights(src1, src2, slot=i)`。复制发生在调用流上，不建立与源参数的梯度连接。训练时对返回张量设置 `requires_grad_(True)`，并将返回的梯度交给对应的源参数。槽位复用前确保依赖旧权重的前反向和异步读写都已完成。

示例以显式梯度缓冲区接入框架。`shared_weights` 可传 `(sw1, sw2)` 或 `None`，须与构造时选择的模式一致。`dy` 是上游传入的输出梯度。训练使用的输入与权重应按需开启梯度。

```python
def train_step(buf, x, ids, p, w1, w2, dy, *, flexbal, shared_weights=None):
    weights = (w1, w2) + (shared_weights or ())
    grads = tuple(torch.empty_like(w, requires_grad=False) for w in weights)
    options = dict(weight_grad_out=grads)
    if shared_weights is not None:
        options.update(shared_l1_weights=shared_weights[0],
                       shared_l2_weights=shared_weights[1])

    y = torch.empty_like(x, requires_grad=False)
    if flexbal:
        y = mm.fast_bf16_mega_moe(x, ids, p, w1, w2, buf, out=y, **options)
    else:
        buf.x, buf.topk_idx, buf.topk_weights = x, ids, p
        mm.bf16_mega_moe(y, w1, w2, buf, **options)
    y.backward(dy)
    return y, grads
```

`bf16_mega_moe` 原地写入 `y`，返回 `None`。`fast_bf16_mega_moe` 返回输出张量。两者都支持 `weight_grad_out`。

| 参数值 | 反向结果 |
|---|---|
| `None` | 需要梯度的权重走常规 autograd 路径 |
| `(dw1, dw2)` | 路由权重的梯度直接写入缓冲区，若有共享权重，其梯度仍由 autograd 接收 |
| `(dw1, dw2, dsw1, dsw2)` | 共享融合模式下四份权重梯度全部原地写回 |

写回的梯度按对应权重的形状、设备、BF16 类型和连续布局分配，不得与其他输入或输出重叠。已指定缓冲区的权重梯度在 autograd 中返回 `None`。框架应在覆盖缓冲区前消费结果，多微批累加和跨卡同步由框架负责。`x` 和 `p` 的梯度仍经 autograd 传递。

## 生命周期与验证

- 将 Buffer 和权重注册留在迭代循环之外。同一 Buffer 复用工作区，避免并发覆盖同一工作区或权重槽。结束时等待调用流完成，所有 rank 按同一顺序调用 `buf.destroy()`，然后释放进程组。
- 回归时固定路由、权重、输入和输出梯度，逐字节比较 `y`、`dX`、`dP`、`dW1` 和 `dW2`，融合模式再比较两份共享权重梯度。保持 SwiGLU 舍入位置、GEMM 的 K 维顺序、TopK 和副本求和顺序。
- 正式测速关闭编译打点。分别记录前反向主核、规划核与公开接口耗时，按同一 rank 配对后再对 rank 取最大值。计算 MFU 时包含共享专家的有效计算量。

## 历史 EP8 接口测量

下表保留早期单机 EP8 的公开接口数据，使用 BF16 保存、关闭打点。该轮测量采用保存派发行的快速路径，不能用于估算融合源重派发或跨节点主核的耗时。

| 版本 / 配置 | `pub_fwd` | `bwd_pub` | `pub_bwd` | `pub_pair` (per-step) | `pub_pair` (steady-state) |
|---|---:|---:|---:|---:|---:|
| 旧默认基线 (`29154bf`, 无 Arena, `redispatch=True`) | `5.981 ms (54.98%)` | `0.445 ms` | `10.105 ms (65.08%)` | `16.032 ms (61.53%)` | `14.885 ms (66.27%)` |
| `599367b` (`SymArena + UDMA + redispatch=False`, 旧同步壳子) | `5.444 ms (60.41%)` | `0.000 ms` | `8.765 ms (75.03%)` | `14.126 ms (69.84%)` | `13.762 ms (71.68%)` |
| **当时的快速接口 (`BalancedBF16Buffer.fast` + `fast_bf16_mega_moe` + `weight_grad_out`)** | **`5.472 ms (60.09%)`** (`fwd_native 5.228 ms`) | **`0.000 ms`** | **`8.571 ms (76.73%)`** (`bwd_native 8.541 ms`) | **`13.875 ms (71.10%)`** | **`13.463 ms (73.27%)`** |
