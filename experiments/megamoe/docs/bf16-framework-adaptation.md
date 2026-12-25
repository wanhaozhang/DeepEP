# MegaMoE BF16 高性能接口与框架侧适配指南

本文档面向训练框架（Megatron-LM / MindSpeed / 自定义 MoE 层）接入方，说明 `feature/megamoe-flexbal` 分支上 **性能优先的 BF16 MegaMoE 接口** 与旧接口的差异、迁移方式以及与 W8A8 FlexBal 统一对齐的接入约定。

---

## 一、核心原则

1. **精度红线**：默认且唯一推荐保存格式为 `gmm1_save_type="bf16"`（与原 BF16 基准逐 bit 一致，不降低保存精度、不改变 GEMM K 维累加或 TopK/dP 顺序）。
2. **权重布局无需转置**：与 W8A8 需要预先量化并拆分为前向/反向两套权重不同，BF16 前向与反向直接复用同一份 canonical 布局权重 `W1: [E_home, 2F, H]`、`W2: [E_home, H, F]`（`bfloat16`，contiguous）。
3. **与 W8A8 底层对齐**：共享 `SymmetricWeightArena` 零拷贝权重注册、在线设备侧 MoonEP 负载均衡规划（`moonep_rank_proportional`）、`weight_grad_out` 原地梯度写回，以及持久化 `ready` / FlexBal 反向工作区复用（核内清零）。
4. **旧接口保留兼容**：原有 `BalancedBF16Buffer(...)` 与 `balanced_bf16_mega_moe(...)` 仍保持可用；新接入或追求极限 MFU 请直接使用下述高性能入口。

---

## 二、为什么推荐迁移到性能优先接口

旧接口默认路径存在三类显著开销（以 EP8、200B 规模、`seq=4096, H=3584, F=1792, K=8`、`P50-corr` 偏斜路由为例）：

| 旧接口约束 | 典型开销 | 新性能优先方案 |
|---|---|---|
| `symmetric_weight_layers=0`（默认关闭） | 前向关闭 UDMA 权重拉取（`+0.87 ms`），反向每步执行 `bwd_pub` SHMEM 拷贝（`+0.27 ms`） | `BalancedBF16Buffer.fast(..., symmetric_weight_layers=N)` + `allocate_symmetric_weights()` / `stage_symmetric_weights()`，零拷贝直连 UDMA |
| `redispatch_x=True`（默认开启） | 反向重复执行 `FetchReplay`（`+0.64 ms`） | `save_dispatched_x=True, redispatch_x=False`（配合核内 `2×64 KiB` `CopyContiguousPingPong`，前向额外开销几乎归零） |
| 每步 Host-Device 同步（前向 `planner_readback_->finish()` + 反向 `rank_control().item()`）+ `AccumulateGrad` 克隆 | 前反向壳子与同步开销（`+0.48 ms`） | `async_dispatch=True`（纯异步 NPU 流发射）+ `weight_grad_out=(dw1, dw2[, sdw1, sdw2])`（原地写回并返回 `None`，与 W8A8 `_w8a8_flexbal.py` 语义完全一致） |

---

## 三、框架侧四步适配清单

### 步骤 1：创建高性能 Buffer（推荐全模型共享 1 个 Buffer）

```python
from deep_ep_experimental.megamoe import BalancedBF16Buffer, fast_bf16_mega_moe

# 一次性创建，所有 MoE 层共享同一 Buffer 与对称权重 Arena
buf = BalancedBF16Buffer.fast(
    ep_group,                              # torch.distributed ProcessGroup 或 StoreGroup
    num_experts=world_size * home_experts, # 全局逻辑专家总数（支持 EP2/4/8/16/32/64/128）
    num_max_tokens_per_rank=max_seq_len,   # 单卡最大 token 数
    num_topk=topk,
    hidden=hidden_size,
    intermediate_hidden=ffn_hidden_size,
    max_recv_tokens=max_recv_tokens,       # 接收容量上限（建议 >= 1.5 * seq * topk）
    replica_slots=home_experts,            # 副本槽位数（默认等于 home_experts）
    symmetric_weight_layers=num_moe_layers,# 注册槽位数（见步骤 2）
    ranks_per_node=8,
    fuse_shared_and_redispatch=True,       # 融合本地共享专家（无共享专家时设 False）
)
```

`BalancedBF16Buffer.fast(...)` 自动开启的完整配置：
- `planner="moonep_rank_proportional"`（EP8/16/32/64/128；EP2/4 自动回退 `"tile"`）
- `gmm1_save_type="bf16"`（逐 bit 精度基准）
- `save_dispatched_x=True, redispatch_x=False`
- `gradient_return="tile"`, `in_kernel_backward_restore=True`
- `symmetric_weight_layers >= 1`, `replica_weight_udma=True, udma_stages=31`
- `async_dispatch=True`（取消前反向每步 Host-Device 同步等待）

---

### 步骤 2：将路由专家权重接入 `SymmetricWeightArena`（零拷贝）

框架侧有两种接入方式（按显存预算与参数管理方式二选一）：

#### 方式 A：参数直接落盘在 Arena 中（推荐，零拷贝、零额外步内开销）

在模型初始化或构建 `nn.Parameter` 时，直接把每一层的 `(w1, w2)` 绑定到 Arena 槽位 `slot=layer_idx`：

```python
# 每层只需初始化一次（symmetric_weight_layers = num_moe_layers）
w1_view, w2_view = buf.allocate_symmetric_weights(slot=layer_idx, requires_grad=True)
with torch.no_grad():
    w1_view.copy_(init_w1)   # canonical [E_home, 2F, H] BF16
    w2_view.copy_(init_w2)   # canonical [E_home, H, F] BF16

# 直接作为模型参数参与优化器更新（注意：优化器需原地更新参数张量，勿替换底层 storage）
layer.w1 = torch.nn.Parameter(w1_view)
layer.w2 = torch.nn.Parameter(w2_view)
```

> **重要约束**：如果使用分布式优化器（Distributed Optimizer / ZeRO），优化器 step 回写 BF16 权重时必须采用 **原地 `copy_()`** 写入 `layer.w1.data` / `layer.w2.data`，不要用新分配的 Tensor 替换 `.data`，以确保地址始终位于 `SymmetricWeightArena` 内。

#### 方式 B：少量滚动槽位（适合超多层数或外部参数托管）

如果无法让全部层常驻 Arena，可设 `symmetric_weight_layers=2`（或 `1`），在进入该层前向/反向前把权重异步拷贝到空闲槽位：

```python
sym_w1, sym_w2 = buf.stage_symmetric_weights(layer.w1, layer.w2, slot=layer_idx % 2)
```

---

### 步骤 3：前向调用与 `weight_grad_out` 梯度原地写回

使用函数式入口 `fast_bf16_mega_moe(...)`，不再需要手动给 `buf.x / buf.topk_idx / buf.topk_weights` 赋值：

```python
# 可选：若框架已预分配主梯度缓冲（如 Megatron main_grad / BF16 grad bucket），直接传入 weight_grad_out
# - 无共享专家或共享专家单独管理梯度：传 2-tuple (dw1_buf, dw2_buf)
# - 融合共享专家且一起原地写回：传 4-tuple (dw1_buf, dw2_buf, sdw1_buf, sdw2_buf)
y = fast_bf16_mega_moe(
    x,                                    # [B, H] contiguous BF16
    topk_idx,                             # [B, K] contiguous int32（逻辑专家 ID）
    topk_weights,                         # [B, K] contiguous fp32 或 bf16
    layer.w1,                             # [E_home, 2F, H] BF16（位于 Arena）
    layer.w2,                             # [E_home, H, F] BF16（位于 Arena）
    buf,
    shared_l1_weights=layer.shared_w1,    # 可选：[1, 2*F_shared, H] BF16
    shared_l2_weights=layer.shared_w2,    # 可选：[1, H, F_shared] BF16
    activation_clamp=swiglu_limit,        # 可选：float 或 None
    weight_grad_out=(dw1_buf, dw2_buf, sdw1_buf, sdw2_buf),  # 可选，对齐 W8A8
)
```

#### `weight_grad_out` 语义（与 W8A8 `_w8a8_flexbal.py` 完全一致）

1. **直接覆写（非累加）**：单次反向会直接覆写 `dw1_buf / dw2_buf`（以及可选的 `sdw1_buf / sdw2_buf`）。若框架存在梯度累加（Gradient Accumulation > 1 microbatch），应在每次 microbatch 反向完成后将 `dw_buf` 累加到 `main_grad`（例如 `main_grad.add_(dw_buf)`）。
2. **跳过 PyTorch `AccumulateGrad`**：传入 `weight_grad_out` 后，`autograd.Function.backward` 会递增目标 tensor 的 version 并对对应权重参数返回 `None`（避免 PyTorch 因 `refcount >= 2` 触发额外 `600 MiB` 级 `clone()` 拷贝）。
3. **如不需要预分配梯度缓冲**：直接省略 `weight_grad_out=None`，反向仍正常通过 PyTorch `w1.grad / w2.grad` 返回（并由 PyTorch 零拷贝接管，适合普通训练脚本）。
4. **复用 `out` 输出缓冲注意**：如果向 `fast_bf16_mega_moe(..., out=y_buf)` 传入复用输出缓冲，每次调用需传 `out=y_buf.detach()`，避免上一步 `mark_dirty(out)` 留下的 `requires_grad=True` 状态触发校验报错；或直接省略 `out=None`（NPU 缓存分配器命中成本 < 1 us）。

---

### 步骤 4：训练流程中的集合顺序与生命周期要求

1. **全 EP 同步顺序**：开启 `async_dispatch=True` 后，前向与反向不再在 Host 侧做阻塞式 `rank_control` 签名校验。框架必须保证同一 EP 组内所有 rank 以完全一致的顺序发起前向、反向与 `buf.destroy()`（包含 1F1B 流水线中的每个 microbatch）。
2. **调试排错开关**：如需排查多 rank 路由非法（越界 / TopK 重复 / NaN 权重）或 microbatch 顺序错位，只需在构造时临时传 `async_dispatch=False`，即恢复完整的同步准入与签名校验。
3. **首次预热与销毁**：
   - 建议在正式计时前对目标 `seq` 调用一次 `buf.prepare(seq)` 并执行 2~5 步 warmup；
   - 退出训练或释放进程组前，确保所有挂起的反向上下文执行完毕后集体调用 `buf.destroy()`。
4. **与 W8A8 框架接入的统一对照**：

| 框架接入点 | W8A8 FlexBal (`feature/megamoe-flexbal-w8a8`) | BF16 Fast (`feature/megamoe-flexbal`) |
|---|---|---|
| Buffer 创建 | `SymmBuffer(..., mma_type="fp8xfp8", flexbal=True, symmetric_weight_layers=N)` | `BalancedBF16Buffer.fast(..., symmetric_weight_layers=N)` |
| 权重注册 | `prepare_w8a8_weights(...)`（含 2D/1D 量化与转置） | `buf.allocate_symmetric_weights(slot=i)`（直接 BF16 原地零拷贝，无需量化/转置） |
| 算子调用 | `mega_moe(x, ids, p, w1, w2, buf, ..., weight_grad_out=...)` | `fast_bf16_mega_moe(x, ids, p, w1, w2, buf, ..., weight_grad_out=...)` |
| `weight_grad_out` 语义 | 原地写入，autograd 返回 `None` | 完全一致：原地写入，autograd 返回 `None` |
| 控制区与工作区复用 | `_mx_replica_ready` + `flexbal_scratch_`（核内清零） | `_replica_ready_buf` + `backward_workspace_`（核内清零） |

---

## 四、实测验收基准（EP8, 200B 4K `P50-corr`, `save=bf16`, `TIMER=OFF`）

> 以下数据在 8 卡 Ascend950（`432 TFLOPS/card`）干净 `TIMER=OFF` 环境下采集，全部 7 个输出/梯度张量（`y, dx, dp, dw1, dw2, sdw1, sdw2`）相对旧基线 `max_rrmse=0.000000`（逐 bit 一致），并同步通过通用 shape（`H=4096, F=2048, K=6, clamp=7.0`）精度验收。

| 版本 / 配置 | `pub_fwd` | `bwd_pub` | `pub_bwd` | `pub_pair` (per-step) | `pub_pair` (steady-state) |
|---|---:|---:|---:|---:|---:|
| 旧默认基线 (`29154bf`, 无 Arena, `redispatch=True`) | `5.981 ms (54.98%)` | `0.445 ms` | `10.105 ms (65.08%)` | `16.032 ms (61.53%)` | `14.885 ms (66.27%)` *(同环境 C1)* |
| `599367b` (`SymArena + UDMA + redispatch=False`, 旧同步壳子) | `5.444 ms (60.41%)` | `0.000 ms` | `8.765 ms (75.03%)` | `14.126 ms (69.84%)` | `13.762 ms (71.68%)` |
| **当前性能优先版 (`BalancedBF16Buffer.fast` + `fast_bf16_mega_moe` + `weight_grad_out`)** | **`5.472 ms (60.09%)`** (`fwd_native 5.228 ms`) | **`0.000 ms`** | **`8.571 ms (76.73%)`** (`bwd_native 8.541 ms`) | **`13.875 ms (71.10%)`** | **`13.463 ms (73.27%)`** |

> 稳态壳子开销实测：`pub_fwd - fwd_native = 0.002 ms`（`2 us`），`pub_bwd - bwd_native = 0.030 ms`（`30 us`），相比旧同步接口与 PyTorch `AccumulateGrad` 克隆路径端到端缩减超 `0.45 ms`（稳态 `pub_pair` 从 `13.762 ms / 71.68%` 提升至 `13.463 ms / 73.27%`）。
