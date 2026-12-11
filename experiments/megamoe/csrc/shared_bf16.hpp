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
        TORCH_CHECK(backward ? tensors.size() == 6 : tensors.size() == 4, "Incomplete BF16 shared expert state");
        const int64_t m = like.size(0), h = like.size(1);
        const auto& w2 = tensors[2];
        CheckTensor(w2, 3, "shared_l2_weights");
        const int64_t f = w2.size(2);
        TORCH_CHECK(f > 0 && f % 64 == 0 && f <= INT32_MAX / 2, "shared expert width must be a multiple of 64");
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
        args.w1 = input(1, {1, 2 * f, h}, "shared_l1_weights");
        args.w2 = input(2, {1, h, f}, "shared_l2_weights");
        args.gateUp = input(3, {2, m, f}, "shared Gate/Up");
        args.activation = temp({m, f});
        if (backward) {
            args.dy = reinterpret_cast<uint64_t>(like.data_ptr());
            args.dh = temp({m, f});
            args.dz = temp({m, 2 * f});
            args.dx = temp({m, h});
            args.dw1 = input(4, {1, 2 * f, h}, "shared dW1");
            args.dw2 = input(5, {1, h, f}, "shared dW2");
        } else {
            args.output = temp({m, h});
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
