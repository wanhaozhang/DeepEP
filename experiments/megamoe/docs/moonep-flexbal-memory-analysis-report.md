# MegaMoE 开启 MoonEP（FlexBal）显存设计方案、增量测算与 OOM 修复报告

> **适用版本**：`fix/flexbal-weight-slot-reuse` 分支
>
> **测算基准规格（单卡视角）**：
> 总层数 = **41**（其中 **MoE 层数 = 37**），`M (BS) = 4096`，`H = 3584`，`F = 1792`，`EP = 32`，`E = 256`（`local_expert = 8`，`replicas = 8`），`topK = 8`，`shared_expert = 1`，`shared_ffn = 1792`，默认 `gmm1_save_type = "mxfp8"`，`save_dispatched_x = False`，`symmetric_weight_layers = 1`。

---

## 一、核心结论

1. **修复前为什么容易 OOM**
   - 原版 MoonEP（FlexBal）拒绝 `backward_weights_provider`，每层前向写入 SHMEM **`weights buffer`** 的权重视图必须一直保存在 `autograd.Function` 的 `ctx` 中直到该层反向结束，导致多 MoE 层模型被迫按层数静态开 $N$ 个对称权重槽位。
   - 在上述规格下，37 层 MoE 仅 SHMEM `weights buffer` 就需要常驻 **$37 \times 303.19\text{ MiB} \approx 10.96\text{ GiB}$**（更大隐藏层 $H=7168, F=2560$ 下可达 **30–50+ GiB**），极易导致整网 OOM。
2. **修复后在 SHMEM 上省了多少？开启 MoonEP 比不开多多少 SHMEM？**
   - **SHMEM 单槽复用直接省下 ~10.66 GiB（降幅 97.3%）**：通过支持 `backward_weights_provider` + 单槽安全复用，37 层 MoE 的 SHMEM `weights buffer` 从 **10.96 GiB** 压成全模型共用 **1 个槽位（304.0 MiB）**。
   - **修复后开启 MoonEP 相比不开 MoonEP，SHMEM 仅多 +898.0 MiB（+0.88 GiB）**：
     - **`weights buffer`**（1 槽）：**+304.0 MiB**
     - **`grad reduce buffer`**（Balance 副本梯度区 + Planner 窗）：**+590.0 MiB**
     - **前向路由索引表翻倍 + ready 位**：**+4.0 MiB**（Dispatch 与 Combine 数据区均 **+0**）
     - 全模型所有 MoE 层共享这 1 份，**不随层数线性增长**。
   - **普通 HBM 与整网综合对比**：除了上述 +0.88 GiB SHMEM 外，开启 MoonEP 后已支持省略 `max_recv_tokens`（自动按 `1.15×` 向上 256 对齐推导为 `37888`），加上副本执行区与反向 Scratch 常驻化，**37 层 MoE 整网固定 + 激活总增量为 +3.03 GiB**，完整测算见 **第三节**。

---

## 二、开 MoonEP（FlexBal）算子的显存设计方案

### 2.1 核心设计原则：SHMEM 与普通 NPU HBM 严格镜像分离

为了把最紧缺的跨卡对称内存（SHMEM）压到最小，MoonEP（FlexBal）采用统一的资源拆分原则：**只有“需要让远端卡跨卡来拉取”的那一半才放 SHMEM；本卡自己本地读写的那一半全部放普通 NPU HBM**。

路由专家权重与权重梯度在两类显存池中呈完全镜像分布：

| 数据类别 | 放 **SHMEM**（暴露给远端卡跨卡拉取） | 放 **普通 NPU HBM**（仅本卡自己读写） |
| --- | --- | --- |
| **专家权重 `W1/W2`**（MXFP8） | **`weights buffer`**（`_SymmetricWeightArena`，[api.py#L477-L483](../python/deep_ep_experimental/megamoe/api.py#L477-L483)）<br>只放 **本地主专家（`home=8` 个）** → 供远端帮手卡跨卡拉去做副本计算 | **远端副本权重执行区**（`_replica_execution_arena`，[_w8a8_flexbal.py#L204-L243](../python/deep_ep_experimental/megamoe/_w8a8_flexbal.py#L204-L243)）<br>只放 **远程副本专家（`home=8` 个）** → 帮手卡拉回来后自己做 GEMM |
| **权重梯度 `dW1/dW2`**（FP32） | **`grad reduce buffer`**（Balance 窗 `grad1+grad2`，[mega_moe_balance_layout.hpp#L73-L76](../csrc/kernels/mega_moe/common/mega_moe_balance_layout.hpp#L73-L76)）<br>只放 **远程副本梯度（`replicas=8` 个）** → 帮手卡算完写这里，供原主卡（Owner）拉走归约 | **本地主专家梯度**（`dw1/dw2` 或框架 `weight_grad_out`）<br>只放 **本地主专家（`home=8` 个）** → 原主卡原地累加本地与拉回的副本梯度 |

### 2.2 各 Buffer 在哪里申请、何时释放、是否复用？

下面按 **“申请时机与代码入口”** 完整拆解算子涉及的每一块显存：

| 申请时机与代码入口 | 所在池 | Buffer 名称与用途 | 生命周期与是否跨层/跨步复用 |
| --- | --- | --- | --- |
| **创建 `SymmBuffer(...)` 时申请**<br>（`SymmBuffer.__init__`，[api.py#L389-L518](../python/deep_ep_experimental/megamoe/api.py#L389-L518)） | **SHMEM** | **主通信堆**（顺序拼接 4 段）：<br>① 前向通信窗 `forward_bytes`（Dispatch/Combine）<br>② 反向通信窗 `backward_bytes`（dY/dX/replayX）<br>③ **`grad reduce buffer`**（`grad1+grad2` + 控制位）<br>④ Rank Planner 窗口 | **全局常驻，全模型 100% 跨层跨 step 复用**（直到 `destroy()`）。由前/反向核内跨卡屏障保证前后层串行互不踩踏。 |
| **创建 `SymmBuffer(...)` 时申请**<br>（`SymmBuffer.__init__` → `_SymmetricWeightArena`，[session.cpp#L34-L89](../../../csrc/runtime/session.cpp#L34-L89)） | **SHMEM**（1G/2M 物理大页单独注册） | **`weights buffer`**（本地主专家 MXFP8 权重） | **全局常驻**：<br>· **修复前**：按 MoE 层数开 $N$ 槽，层间**不复用**（37 层 MoE 占 10.96 GiB）；<br>· **修复后**：只开 **1 槽**，全模型跨层/跨 microbatch **按槽轮流覆写复用**（通过按槽 `ready/used` 事件 + `epoch` 校验防踩踏）。 |
| **创建 `SymmBuffer(...)` 时申请**<br>（`allocate_inputs`，[api.py#L698-L723](../python/deep_ep_experimental/megamoe/api.py#L698-L723)） | **普通 HBM** | 输入占位（`self.x / topk_idx / topk_weights`，~28 MiB） | **全局常驻，全模型复用**。 |
| **首次前向时按 `BS` 惰性申请**<br>（`SymmBuffer._prepare_w8a8_training` → `Plan::Plan`，[api.py#L776-L808](../python/deep_ep_experimental/megamoe/api.py#L776-L808) / [plan_quantized.cpp#L359-L367](../csrc/plan_quantized.cpp#L359-L367)） | **普通 HBM** | ① **前向工作区 `Plan::workspace_`**（含本地接收 Dispatch Token/Scale `dispatchRev`、`gmm1Res`、`gmm2Res`、50 MiB 预留）<br>② **前向 UDMA 中转 `Plan::forward_staging_`**（[forward.cpp#L459-L463](../csrc/forward.cpp#L459-L463)） | **缓存在 `SymmBuffer._plan` 上常驻，同 `BS` 全模型跨层复用**（切新 `BS` 时先释放旧 `Plan` 再重建）。 |
| **首次前/反向执行时惰性申请**<br>（`_physical_weight_planes`，[_w8a8_flexbal.py#L216-L242](../python/deep_ep_experimental/megamoe/_w8a8_flexbal.py#L216-L242)） | **普通 HBM** | **远端副本权重执行区 `_replica_execution_arena`**（存放从远端拉来的副本权重） | **缓存在 `SymmBuffer` 上常驻，全模型前向与反向共用复用**（每次调用覆盖写入）。 |
| **首次反向时惰性申请**<br>（`SymmBuffer._prepare_w8a8_backward` 初始化 Plan；首次 `W8A8BackwardPlan::backward` 分配缓冲，[backward.cpp#L595-L603](../csrc/backward.cpp#L595-L603)） | **普通 HBM** | **反向工作区 `W8A8BackwardPlan::flexbal_scratch_`**（存反向 `xq/sx`、`db/hp`、`packedY`、token 向 `xt/dt/zt/bt` 等） | **⚠️ 重要差异**：<br>· **不开 MoonEP**：每次反向定义为 `transient` 局部变量，**反向完立刻释放归还缓存池**；<br>· **开启 MoonEP**：缓存在 `W8A8BackwardPlan` 上**常驻复用，全程不释放**（因此跑第 2 步前向峰值时也背着它）。 |
| **每次前向/反向瞬时申请**<br>（`SharedBF16Launch`，[shared_bf16.hpp#L69-L113](../csrc/shared_bf16.hpp#L69-L113)） | **普通 HBM** | 融合共享专家临时 Scratch（前向 ~55 MiB / 反向 ~110 MiB） | **不常驻，不复用**：kernel 启动前分配，算完立刻归还 PyTorch 缓存池。 |
| **每次前向按层独立申请**<br>（`Plan::training_forward` + `W8A8Function.forward` + `rank_outputs`，[forward.cpp#L392-L403](../csrc/forward.cpp#L392-L403)） | **普通 HBM** | 路由 `gate_up`、`routes + offsets`、共享 `shared_z`（28 MiB/层）、FlexBal `rank_outputs`（~0.31 MiB/层） | **不复用（存进 autograd `ctx`）**：每层每个未反向的 microbatch 各自保活 1 份，随层数线性累积，直到该层反向结束才释放。 |

### 2.3 端到端数据流：为什么 Dispatch / Combine 与帮手 Token 均无需翻倍？

当某张卡（帮手卡）帮热卡分摊热点专家计算时，Token 与权重的跨卡流向如下：

```text
[1. 调度改道] Device/Host Planner 在 Dispatch 前统计全网路由直方图，
              直接把源卡路由表重写为物理槽位（主专家槽 0..7 / 帮手副本槽 8..15）。
      │
      ▼
[2. 前向拉取] 帮手卡直接从【原始源卡】SHMEM Dispatch 区（quantTokenScale）拉取分摊给自己的 token
              → 落入帮手卡本地普通 HBM 的 Plan::workspace_（本就按 max_recv_tokens 开好的接收区）
              同时从【热卡（Owner）】SHMEM weights buffer 拉取热点副本权重
              → 落入帮手卡本地普通 HBM 的远端副本权重执行区（_replica_execution_arena）
      │
      ▼
[3. 前向回传] 帮手卡算完 GMM1 → SwiGLU → GMM2，直接按元数据 (toRankId, tokenIdx, topkIdx)
              把 BF16 输出通过 Combine 写回【原始源卡】SHMEM combineSend 对应槽位（不经热卡转手）
      │
      ▼
[4. 反向归约] 反向 dY 与重传 X 同样直接从源卡拉取，dX / dP 直接 Combine 还给源卡；
              仅副本权重梯度 dW1/dW2 写入帮手卡 SHMEM 的 grad reduce buffer，由热卡（Owner）拉回归约
```

由此得出三个关键显存结论：
1. **SHMEM Dispatch 发送区不翻倍（1×）**：源卡采用“源端量化 1 份，各专家卡按需拉取（GET）”；无论某个 token 被原主卡还是帮手卡拉走，源卡 SHMEM 里永远只放 `BS × 1` 份。
2. **SHMEM Combine 接收区不翻倍（1×）**：源卡总共发出 `BS × topK` 个路由请求，无论某个 `(tokenIdx, topkIdx)` 由原主卡还是帮手卡算完，写回的都是源卡 `combineSend` 里的同一个槽位，总数严格等于 `BS × topK`。
3. **帮手卡接收 Token 的普通 HBM 为什么不因副本而翻倍？—— 是的，本来就是用 `max_recv_tokens` 开的**：
   - 无论开不开 MoonEP，本地普通 HBM 里用来接 Dispatch Token 的 `Plan::workspace_`（以及反向 `flexbal_scratch_`、每层保存的 `gate_up`）**本来就是按 `max_recv_tokens` 满容量一次性开出来的**（开启融合共享专家 `num_shared_experts=1` 时，`Plan::workspace_` 关闭 wave 滚动复写，行数恒等于 `max_recv_tokens`）。
   - 因此，帮手卡从源卡拉来的副本 token 只是填进了自己按 `max_recv_tokens` 开好的 `Plan::workspace_` 闲置配额里，**不会因为多了副本槽而再开第二份 token 缓冲**。
   - **真正让本地普通 HBM 变多的，是 `max_recv_tokens` 相对均衡值的倍率**（自动推导时为 `1.156×`）以及 `flexbal_scratch_` 的常驻化，具体见第三节测算。

---

## 三、给定规格下的精确显存增量测算（含 `max_recv_tokens` 自动推导）

> **测算规格**：**总层数 = 41（MoE 层数 = 37）**，`M=4096, H=3584, F=1792, EP=32, E=256 (local_expert=8, replicas=8), topK=8, shared_expert=1, shared_ffn=1792`，单卡平均路由行数 $M \times \text{topK} = 32768$。
>
> **对照方案**：
> - **基线**：不开 MoonEP（`flexbal=False`），假设 `max_recv_tokens` 用均衡值 **`1.00× = 32768`**；
> - **开 MoonEP（默认自动推导 `max_recv_tokens`）**：创建 `SymmBuffer(..., flexbal=True)` 时省略 `max_recv_tokens`，算子自动按 Planner `1.15×` Home Bypass 向上 256 对齐推导为 **`37888`（`1.156×`）**。

### 3.1 SHMEM 精确对比（不计入 PyTorch `allocated`，与 `max_recv_tokens` 无关）

| SHMEM 模块 | 代码锚点 | 不开 MoonEP (`1.00×`) | 开 MoonEP (`1.156×`) | **增量** |
| --- | --- | --- | --- | --- |
| 前向通信窗（`forward_bytes`） | [api.py#L390-L391](../python/deep_ep_experimental/megamoe/api.py#L390-L391) | 244.0 MiB | 248.0 MiB | **+4.0 MiB**（仅路由索引翻倍 + ready 位） |
| 反向通信窗（`backward_bytes`） | [mega_moe_w8a8_backward_params.hpp#L43-L65](../csrc/kernels/mega_moe/common/mega_moe_w8a8_backward_params.hpp#L43-L65) | 282.0 MiB | 282.0 MiB | **+0** |
| **`grad reduce buffer`**（Balance 窗） | [mega_moe_balance_layout.hpp#L56-L78](../csrc/kernels/mega_moe/common/mega_moe_balance_layout.hpp#L56-L78) | 0 | 590.0 MiB（`grad1` 392 + `grad2` 196 + 控制 0.84 + Planner 5 KiB，2M 对齐） | **+590.0 MiB** |
| **`weights buffer`**（1 槽） | [api.py#L477-L483](../python/deep_ep_experimental/megamoe/api.py#L477-L483) | 0 | 304.0 MiB（raw 303.19 MiB，2M 对齐） | **+304.0 MiB** |
| **SHMEM 合计** | — | **526.0 MiB (0.51 GiB)** | **1424.0 MiB (1.39 GiB)** | **+898.0 MiB (+0.88 GiB)** |

*(注：若为了异步流零开销预取把 `weights buffer` 开成双槽 Ping-Pong `symmetric_weight_layers=2`，`weights buffer` 翻倍至 608.0 MiB，SHMEM 增量为 **+1.17 GiB**；另外 FlexBal 将 UDMA QP 从 32 升到 56，驱动侧约多几十 MiB。)*

### 3.2 端到端全量显存对比：基线 `1.00×` vs 开 MoonEP 默认自动推导 `1.156×`

| 显存分类 & 模块 | 基线：不开 MoonEP<br>(`r = 32768 = 1.00×`) | 开 MoonEP（默认省略 `max_recv_tokens`）<br>(自动推导 `r = 37888 = 1.156×`) | **相对基线增量** |
| --- | --- | --- | --- |
| **SHMEM 固定常驻合计** | 526.0 MiB (0.51G) | 1424.0 MiB (1.39G) | **+898.0 MiB (+0.88 GiB)** |
| 普通 HBM 常驻：`Plan::workspace_` `(∝ r)` *(注)* | 672.8 MiB (0.66G) | 770.8 MiB (0.75G) | **+98.0 MiB (+0.10 GiB)** |
| 普通 HBM 常驻：`_replica_execution_arena`（快路径） | 0 | 151.6 MiB (0.15G) | **+151.6 MiB (+0.15 GiB)** |
| 普通 HBM 常驻：`flexbal_scratch_` `(∝ r)` | 0 *(反向瞬时 1090.0 MiB)* | 1266.2 MiB (1.24G) | **+1266.2 MiB (+1.24 GiB)**<br>*(反向峰值仅差 +176.2 MiB)* |
| **一、固定常驻总计（SHMEM + 常驻 HBM）** | **1198.8 MiB (1.17G)** | **3612.6 MiB (3.53G)** | **+2413.7 MiB (+2.36 GiB)** |
| 每层激活：`gate_up` `(∝ r)` | 115.5 MiB | 133.5 MiB | +18.0 MiB / 层 |
| 每层激活：`routes + offsets` `(∝ r)` | 1.00 MiB | 1.16 MiB | +0.16 MiB / 层 |
| 每层激活：共享 `shared_z` | 28.0 MiB | 28.0 MiB | +0 |
| 每层激活：`rank_outputs` 映射 | 0 | 0.31 MiB | +0.31 MiB / 层 |
| **二、每层激活小计** | **144.50 MiB / 层** | **163.02 MiB / 层** | **+18.52 MiB / 层** |
| **三、整网总增量（37 层 MoE / 41 层总层数）** | — | — | **+3.03 GiB** *(固定 2.36G + 37 层激活 0.67G)* |

*(注：`Plan::workspace_` 含 50 MiB fixed reserve；两方案同规格相减后 `reserve` 与 `system_workspace` 相互抵消，不影响增量。)*

### 3.3 `max_recv_tokens` 自动推导机制说明

在创建 `SymmBuffer(..., flexbal=True)` 时，现已支持**省略 `max_recv_tokens`**（默认 `None`），算子会在 [api.py](../python/deep_ep_experimental/megamoe/api.py) 中自动按如下规则推导（`_default_flexbal_max_recv_tokens`）：

$$\text{max\_recv\_tokens} = \min\!\Big(\text{align}_{256}\big(\max(\lceil 1.15 \times M \cdot \text{topK} \rceil,\; M \cdot \text{topK} + 256)\big),\;\text{worst\_rows}\Big)$$

1. **为什么默认推导 `1.15×` 向上 256 对齐（本规格 `37888`），而不是固定死卡 `1.00×`（`32768`）？**
   - Device Planner 内置了 **`1.15×` Home Bypass 阈值**（[moonep_rank.cpp#L1555](../csrc/kernels/mega_moe/moonep_rank.cpp#L1555)）：当全网最热卡 `peak <= capacity && peak <= 1.15 * N` 时直接原地执行、零副本搬运；若硬设 `1.00×` 会导致 Bypass 永远失效，几乎每层强制搬运。
   - 本规格同时启用了 **256 行 `HomeRowBudget`**（[moonep_small_replicas.hpp#L21-L28](../csrc/kernels/mega_moe/common/moonep_small_replicas.hpp#L21-L28)），要求 `capacity >= 32768 + 256`。因此默认自动推导 **`37888`（`1.156×`）** 可同时完整放行两项优化，且总增量仅比 `1.00×` 多 ~0.9 GiB。
2. **何时仍需显式传 `max_recv_tokens`？**
   - 开启 `flexbal_fixed_owner=True`（关闭负载均衡）时必须显式传 `max_recv_tokens`；
   - 训练极早期路由严重坍塌、副本槽（`replicas=8`）不足以将热点压进 `1.15×` 时，可显式传入更大的容限值（如 `40960`）；同时切忌手工沿用非均衡场景的过大冗余值（如 `65536` 会让 37 层模型额外多吃 **+4.96 GiB**）。

---

## 四、本次修复解决的问题（`fix/flexbal-weight-slot-reuse`）

### 4.1 修复前的问题

1. **不支持 `backward_weights_provider`，无法跨层共用单槽**：前向把 SHMEM 槽内的反向权重一直保活在 `ctx` 直到该层反向结束，37 层 MoE 被迫静态开 37 槽（仅 `weights buffer` 常驻 **10.96 GiB**，大规格 30–50+ GiB），直接 OOM。
2. **不认框架自量化的普通显存权重**：原版只认 SHMEM 槽内地址，框架在普通 NPU 显存已量化好的 `prepared_weights` 传进去直接报错拒收。
3. **无法按阶段单槽复用、无法异步预取、覆写无保护**：`prepare_w8a8_weights` 强制双向一起量化（`phase="both"`）、内部全局流串行（`use_caller_stream()`）阻塞异步预取流，且单槽被他层误覆盖时不报错，会静默读错权重。
4. **重算模式顺带钉死无用 `W2` 显存**：开启 `gmm1_save_type="none"` 时，`W1` 和 `W2` 切自同一块底层缓冲，前向保存 `W1` 导致整块含 `W2` 的大内存一起被钉死无法释放。

### 4.2 修复方案与效果（路线 B 为主，兼顾路线 A）

单槽复用后，围绕“槽 `0` 里的权重从哪来”，提供两条互补路线：
- **路线 B（推荐，框架自量化场景）**：框架在普通 NPU 显存自行量化好 MXFP8 权重，DeepEP **不重复量化**，仅在每层前/反向按需把单向权重纯 D2D `copy_` 进 SHMEM 槽 `0`（或用 `register_w8a8_weights` 在异步流提前搬运隐藏 ~0.1 ms 耗时）；
- **路线 A（由 DeepEP 现场量化场景）**：框架传原始 BF16/FP32 权重，每层按阶段调 `prepare_w8a8_weights(..., phase="forward"/"backward", sym_buffer=buf, symmetric_layer=0)` 现算现写进槽 `0`。

本次全部改动均为 Python 层修改（`api_protocol == 15` 不变，基于 `3dc9d78` 编译的 `.so` 无需重编）：

1. **FlexBal 支持 `backward_weights_provider` + 单槽安全复用（`symmetric_weight_layers=1`）**
   - 前向跑完后不在 `ctx` 中保存任何路由/共享权重，槽 `0` 立即让出给后续层覆写（借助前/反向末尾全集群跨卡同步栅栏与按槽 `ready`/`used` 事件保证零竞态）；
   - 反向在**持有 `buf._lock` 之前**回调 `backward_weights_provider()`，避免回调内部操作同一 `buf` 产生死锁；
   - 本规格 37 层 MoE 的 SHMEM `weights buffer` 从 **10.96 GiB → 304.0 MiB（省 ~10.66 GiB，降幅 97.3%）**。
2. **打通路线 B：普通显存预量化权重零重算量化、自动单向 D2D 搬运**
   - 框架直接将普通 NPU 显存里的 `PreparedW8A8Weight` 传入 `fp8_fp4_mega_moe` 与 `backward_weights_provider`；
   - 算子内部按阶段**自动只做单向纯 D2D `copy_`**（前向仅搬 `forward_pair`、反向仅搬 `dgrad_pair`，单向仅 **151.6 MiB**，约 0.05–0.1 ms，零 `_block_quant` 调用），与非 FlexBal W8A8 框架路径完全一致。
3. **新增公共 API `register_w8a8_weights` 并解除全局流串行**
   - 去掉 `prepare_w8a8_weights` 的全局 `use_caller_stream()` 阻塞，改为按目标槽位等待 `_wait_symmetric_slot_free(slot, stream)`；
   - 暴露 `register_w8a8_weights(prepared_weights, sym_buffer=buf, symmetric_layer=slot)`（[api.py#L1594-L1632](../python/deep_ep_experimental/megamoe/api.py#L1594-L1632)），支持框架在异步预取流上趁相邻 Attention 计算完成单槽/双槽（Ping-Pong）零关键路径延迟预取。
4. **防呆校验、自动容量推导、泄漏修复与验证资产**
   - **默认自动推导 `max_recv_tokens`**：开启 `flexbal=True` 时支持省略 `max_recv_tokens`，算子自动按 Planner `1.15×` Home Bypass 向上 256 对齐推导（如 `4096×8 → 37888`），防止框架侧误沿用非均衡场景的过大冗余值（仅 `flexbal_fixed_owner=True` 仍要求显式传值）；
   - 新增 `_RegisteredW8A8Weight` 与单调 `epoch` 校验：训练态省略 `backward_weights_provider` 传普通显存权重，或槽位在反向前被他层覆写，均立即抛出 `ValueError`；
   - 修复 `_physical_weight_planes` 在 `gmm1_save_type="none"` 下保留物理 `W1/S1` 时不再连带钉住 `W2/S2`；
   - 新增 7 项宿主单元测试（[test_flexbal_slot_reuse.py](../tests/test_flexbal_slot_reuse.py)）及真实 Torch Autograd 测试（[test_backward_weights_provider.py](../tests/w8a8/test_backward_weights_provider.py)），配套框架适配文档见 [flexbal-weight-slot-reuse-framework-guide.md](./flexbal-weight-slot-reuse-framework-guide.md)。

---

## 五、接入避坑清单与后续压缩空间

### 5.1 框架接入必须避开的 3 个显存/行为陷阱（本规格精确代价）

1. **保持默认省略 `max_recv_tokens`（自动推导 `1.156× = 37888`）**：避免手工传入过大冗余值（例如误传 2× `65536` 会让 37 层 MoE 模型额外多吃 **+4.96 GiB**）；
2. **不要在 FlexBal 下开启 `gmm1_save_type="none"`**：重算路由 GMM1 会在每层 `ctx` 中保存 `2*home` 物理 `W1/S1`（**+202.1 MiB/层**，37 层 MoE 倒多 **+7.30 GiB**，远大于存 `gate_up` 的 133.5 MiB/层）；
3. **布局、共享回调与碎片配置**：
   - 若使用 Megatron 权重布局（`[E, H, 2F]`），反向核内无法原地写出转置，会瞬时多开 **+588.0 MiB** FP32 `dW1/dW2` 临时缓冲；
   - 若开启融合共享专家却未走 `prepared_shared_weights` + `backward_weights_provider`，每层 `ctx` 会额外滞留 **+18.95 MiB** 共享 `dgrad`（37 层 MoE **+0.68 GiB**）；
   - 训练环境建议配置 `export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True` 以减少 PyTorch NPU 缓存池碎片（通常可省 2–5 GiB）。

### 5.2 后续若仍需进一步压缩显存的 3 个工程抓手（本规格）

1. **消除反向 `flexbal_scratch_` 常驻**（改为反向结束归还或与前向 `Plan::workspace_` 共用缓冲区）→ 立省 **~1.24 GiB**；
2. **`weights buffer` 单槽改单向容量**（路线 B 下槽 `0` 同一时刻只放前向或反向单向，目前仍按双向 `6×` 分配，一半空间闲置）→ 再省 **152 MiB**；
3. **`grad reduce buffer` 支持 `replicas < home`**（例如 `replicas = 4` 替代 `8`）→ 再省 **294 MiB**。
