// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026
// Modified by guofanfeng 2026
// Modified by xixing 2026

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>
#include <memory>
#include <string>
#include <tuple>
#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUEvent.h>
#include "host_utils.hpp"
#include "mega_moe_quantized_tiling.hpp"
#include "mega_moe_bf16_tiling.hpp"

namespace MegaMoeBF16Impl {
struct TrainingSavedStateLayout;
}

namespace deepep::megamoe {

uint32_t InferenceMaxRecvTokens(uint32_t max_tokens, uint32_t world, uint32_t topk, uint32_t local_experts);

// 一个 BS 对应一个准备好的计划；Python owner 保证同流串行复用及销毁顺序。
class Plan {
public:
    Plan(torch::Tensor example, int64_t intermediate, int64_t topk, int64_t experts, int64_t world, int64_t max_tokens,
         bool is_a8w4, int64_t shared_experts, int64_t ranks_per_node, uint64_t ffts, uint64_t symmetric_address,
         int64_t symmetric_bytes);

    std::tuple<torch::Tensor, torch::Tensor> forward(
        torch::Tensor x, c10::optional<torch::Tensor> x_scales, torch::Tensor topk_ids, torch::Tensor topk_weights,
        torch::Tensor weight1, torch::Tensor weight2, torch::Tensor weight_scales1, torch::Tensor weight_scales2,
        c10::optional<torch::Tensor> timer, c10::optional<torch::Tensor> shared_weight1,
        c10::optional<torch::Tensor> shared_weight2, c10::optional<torch::Tensor> shared_weight_scales1,
        c10::optional<torch::Tensor> shared_weight_scales2, c10::optional<torch::Tensor> out);

    int64_t workspace_bytes() const
    {
        return workspace_.numel();
    }

private:
    PlatformInfo platform_;
    MegaMoeTilingData tiling_;
    torch::Tensor workspace_;
    torch::Tensor context_;
    uint64_t ffts_;
};

int64_t buffer_size(int64_t world, int64_t experts, int64_t tokens, int64_t topk, int64_t hidden);

}  // namespace deepep::megamoe

namespace deepep::megamoe::bf16 {

struct ForwardResult {
    torch::Tensor y;
    torch::Tensor counts;
    torch::Tensor saved_state;
    torch::Tensor dispatch_output;
    torch::Tensor timer;
    c10::optional<int32_t> planner_min_status;
    bool planner_has_replicas = false;
};

struct BackwardResult {
    torch::Tensor dx;
    torch::Tensor dtopk_weights;
    torch::Tensor dw1;
    torch::Tensor dw2;
    torch::Tensor timer;
};

// Borrows the root Session window; Python controls its collective lifetime.
class BalancePlan;
class PlannerStatusReadback;

// Only the buffer owns the lifetime of this borrowed SHMEM address table.
// Python can pass the handle between plans but cannot mutate the tensor.
class BF16SessionContext {
public:
    BF16SessionContext(const torch::Tensor& like, uintptr_t address, int64_t bytes, int rank, int world);
    uintptr_t data_ptr() const;
    void release() { table_ = torch::Tensor(); }

private:
    friend class BF16Plan;
    torch::Tensor table_;
    const uintptr_t address_;
    const int64_t bytes_;
    const int rank_;
    const int world_;
    const c10::Stream origin_;
    c10_npu::NPUEvent ready_;
};

class BF16Plan {
public:
    BF16Plan(uintptr_t address, int64_t bytes, int rank, int world_size, torch::Tensor like, bool weight_before_gmm2,
             int ranks_per_node = 0, uint32_t udma_stages = 0, uint32_t udma_qps = 0,
             c10::optional<std::shared_ptr<BF16SessionContext>> context = c10::nullopt);
    ~BF16Plan();
    std::shared_ptr<BF16SessionContext> session_context() const { return context_; }

    void UseKimiSiTU()
    {
        TORCH_CHECK(weight_before_gmm2_ && !workspace_.defined(), "K3 SiTU requires a new BF16 training plan");
        kimi_situ_ = true;
    }

    void close();
    void prepare(int64_t m, int64_t h, int64_t f, int64_t topk, int64_t local_experts, int64_t max_recv, double limit,
                 const std::string& save_type, bool fp32_p);
    int64_t workspace_bytes() const
    {
        return workspace_.defined() ? workspace_.numel() : 0;
    }

    ForwardResult forward(torch::Tensor out, torch::Tensor x, torch::Tensor topk_ids, torch::Tensor topk_weights,
                          torch::Tensor weight1, torch::Tensor weight2, int64_t max_recv_tokens, double swiglu_limit,
                          const std::string& save_gmm1_output, bool capture_timer, bool save_dispatched_x = true,
                          c10::optional<torch::Tensor> replica_descriptor = c10::nullopt,
                          const std::vector<torch::Tensor>& shared = {}, const std::vector<torch::Tensor>& home_weights = {},
                          c10::optional<torch::Tensor> planner_status = c10::nullopt,
                          bool compact_replica_weights = false, BalancePlan* rank_planner = nullptr,
                          const std::vector<torch::Tensor>& planner_inputs = {}, uint64_t planner_signature = 0,
                          bool rank_proportional = false, bool rank_prefix = false, bool async_planner = false);

    BackwardResult backward(torch::Tensor grad_y, torch::Tensor topk_weights, torch::Tensor weight1,
                            torch::Tensor weight2, torch::Tensor counts, torch::Tensor saved_state,
                            torch::Tensor dispatch_output, int64_t max_recv_tokens, double swiglu_limit,
                            const std::string& save_gmm1_output, bool capture_timer,
                            c10::optional<torch::Tensor> physical_map = c10::nullopt,
                            int64_t balance_offset = 0, int64_t home_experts = 0,
                            const std::vector<torch::Tensor>& shared = {}, bool recompute_shared = false,
                            bool source_replay = false, const std::vector<torch::Tensor>& home_weights = {},
                            bool compact_replica_weights = false, bool restore_replicas_in_kernel = false,
                            c10::optional<torch::Tensor> peer_home_weights = c10::nullopt,
                            c10::optional<std::vector<torch::Tensor>> weight_grad_out = c10::nullopt,
                            bool fp32_weight_grad = false);

private:
    struct WeightLayout {
        int64_t n;
        bool transW;
    };
    static uint32_t TopkWeightType(torch::ScalarType dtype);
    static MegaMoeBF16Impl::TrainingSavedStateLayout MakeSavedStateLayout(const MegaMoeBf16TilingData& tiling,
                                                                          int64_t k, int64_t n,
                                                                          int64_t max_recv_tokens);
    static WeightLayout ResolveWeightLayout(const torch::Tensor& w1, const torch::Tensor& w2, int64_t k);
    void ClearWindowControl() const;
    torch::Tensor AllocateTimer(const torch::Tensor& like, const torch::Tensor& weights, const torch::Tensor& w1,
                                const torch::Tensor& w2, int64_t max_recv, int phase, const std::string& mode,
                                bool replicaStripes = false);
    MegaMoeBf16TilingData TilingForCall(int64_t m, int64_t k, int64_t n, int64_t topk, int64_t experts,
                                        int64_t max_recv, double limit, const std::string& mode, uint32_t weight_type,
                                        bool trans_w);
    // Weak ownership lets autograd discard or replace saved tensors between calls.
    struct Allocation {
        c10::weak_intrusive_ptr<c10::StorageImpl> storage;
        const void* data;
        const void* context;
        size_t bytes;
        c10::Stream stream;
    };
    std::vector<Allocation> allocations_;
    void RememberAllocation(const torch::Tensor& tensor);
    void RecordIfForeign(const torch::Tensor& tensor) const;

    PlatformInfo platform_;
    MegaMoeBf16TilingData tiling_{};
    torch::Tensor Context(const torch::Tensor& like, const c10_npu::NPUStream& stream);

    void* SymmetricBuffer() const;
    std::size_t SymmetricBufferBytes() const;
    std::size_t peer_bytes_ = 0;
    uintptr_t address_;
    int64_t bytes_;
    int rank_;
    int world_size_;
    uint64_t ffts_addr_;
    std::shared_ptr<BF16SessionContext> context_;
    torch::Tensor workspace_;
    torch::Tensor backward_workspace_;
    c10::optional<c10::Stream> context_ready_stream_;
    c10::optional<c10::Stream> workspace_stream_;
    c10::optional<c10::Stream> backward_workspace_stream_;
    bool weight_before_gmm2_;
    bool kimi_situ_{false};
    int ranks_per_node_;
    uint32_t udma_stages_;
    uint32_t udma_qps_;

    std::unique_ptr<PlannerStatusReadback> planner_readback_;
};

int64_t buffer_size(int64_t max_tokens, int64_t hidden, int64_t intermediate, int64_t topk, int64_t world,
                    int64_t local_experts, int64_t max_recv, bool need_grad);
}  // namespace deepep::megamoe::bf16
