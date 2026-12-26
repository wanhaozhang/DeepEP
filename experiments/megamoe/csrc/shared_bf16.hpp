// Copyright (c) 2026, Lu Lu
#pragma once
#include "host_utils.hpp"
#include "kernels/mega_moe/common/mega_moe_constants.hpp"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "kernels/mega_moe/common/mega_moe_shared_bf16_args.hpp"

namespace deepep::megamoe {
// Kept alive until the launch is enqueued on the stream that allocated the workspace.
struct SharedBF16Launch {
    MegaMoeImpl::SharedBF16Args args{};
    std::vector<torch::Tensor> scratch;

    SharedBF16Launch(const std::vector<torch::Tensor>& tensors, const torch::Tensor& like, float limit,
                     bool backward, bool recompute = false, uint32_t blocks = 0, bool clearInKernel = false)
    {
        if (tensors.empty()) return;
        scratch.reserve(backward ? 4 : 3);
        const bool separate = tensors.size() == (backward ? 8U : 5U);
        const size_t suffix = separate ? (backward ? 2U : 1U) : 0U;
        TORCH_CHECK(tensors.size() >= 4U + suffix, "Missing shared tensors");
        const size_t size = tensors.size() - suffix;
        args.separateOutput = separate;
        TORCH_CHECK(size == (backward ? 6U : 4U), "Incomplete BF16 shared expert state");
        CheckTensor(tensors[0], 2, "shared X");
        const int64_t m = like.size(0), h = separate ? tensors[0].size(1) : like.size(1);
        TORCH_CHECK(h > 0 && h % 64 == 0 && h <= INT32_MAX, "Invalid shared hidden width");
        const auto& w2 = tensors[2];
        CheckTensor(w2, 3, "shared_l2_weights");
        // Infer from the pair. W1 can be square at H=2F and W2 at H=F.
        CheckTensor(tensors[1], 3, "shared_l1_weights");
        const bool canonical = w2.size(1) == h && tensors[1].size(2) == h &&
                               tensors[1].size(1) == 2 * w2.size(2);
        const int64_t f = canonical ? w2.size(2) : w2.size(1);
        args.megatron = !canonical;
        TORCH_CHECK(f > 0 && f % 64 == 0 && f <= INT32_MAX / 2 &&
                        m * f <= UINT32_MAX / 2 && h * f <= UINT32_MAX / 2 && m * h <= UINT32_MAX, "shared expert width must be a multiple of 64");
        auto input = [&](size_t idx, at::IntArrayRef shape, const char* name) {
            const auto& tensor = tensors[idx];
            CheckTensor(tensor, shape.size(), name);
            TORCH_CHECK(
                tensor.device() == like.device() && tensor.scalar_type() == torch::kBFloat16 && tensor.sizes() == shape,
                name, " must match the local BF16 shared expert");
            c10_npu::NPUCachingAllocator::recordStream(tensor.storage().data_ptr(), c10_npu::getCurrentNPUStream());
            return reinterpret_cast<uint64_t>(tensor.data_ptr());
        };
        auto temp = [&](at::IntArrayRef shape) {
            return reinterpret_cast<uint64_t>(scratch.emplace_back(torch::empty(shape, like.options())).data_ptr());
        };
        args.m = m;
        args.h = h;
        args.f = f;
        args.limit = limit;
        args.recompute = recompute;
        args.x = input(0, {m, h}, "shared X");
        const int64_t w1Shape[] = {1, canonical ? 2 * f : h, canonical ? h : 2 * f};
        const int64_t w2Shape[] = {1, canonical ? h : f, canonical ? f : h};
        args.w1 = input(1, w1Shape, "shared_l1_weights");
        args.w2 = input(2, w2Shape, "shared_l2_weights");
        args.gateUp = input(3, {2, m, f}, "shared Gate/Up");
        args.activation = temp({m, f});
        if (backward) {
            args.dy = separate ? input(size, {m, h}, "shared dY") : reinterpret_cast<uint64_t>(like.data_ptr());
            args.dh = temp({m, f});
            args.dz = temp({m, 2 * f});
            args.dx = separate ? input(size + 1, {m, h}, "shared dX") : temp({m, h});
            args.dw1 = input(4, w1Shape, "shared dW1");
            args.dw2 = input(5, w2Shape, "shared dW2");
        } else {
            args.output = separate ? input(size, {m, h}, "shared Y") : temp({m, h});
            TORCH_CHECK(blocks > 0, "Missing BF16 shared forward block count");
            const int64_t lines = (2 + MegaMoeImpl::SharedActivationChunks(m)) * blocks +
                                  MegaMoeImpl::SharedDownRowGroups(m);
            const auto options = like.options().dtype(torch::kInt32);
            const int64_t shape[] = {lines, MegaMoeImpl::INT_CACHELINE};
            scratch.emplace_back(clearInKernel ? torch::empty(shape, options) : torch::zeros(shape, options));
            args.forwardFlags = reinterpret_cast<uint64_t>(scratch.back().data_ptr());
        }
    }
};
}  // namespace deepep::megamoe
