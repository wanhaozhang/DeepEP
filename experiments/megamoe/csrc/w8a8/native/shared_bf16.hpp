// Copyright (c) 2026, Lu Lu
#pragma once
#include "host_utils.hpp"
#include "kernels/mega_moe/common/mega_moe_constants.hpp"
#include "kernels/mega_moe/common/mega_moe_shared_bf16_args.hpp"

namespace deepep::megamoe_native {
// Kept alive until the launch is enqueued on the stream that allocated the workspace.
struct SharedBF16Launch {
    MegaMoeImpl::SharedBF16Args args{};
    std::vector<torch::Tensor> scratch;

    void AllocateBf16ForwardFlags(const torch::Tensor& like, int64_t blocks)
    {
        if (!args.w1) return;
        const int64_t rows = MegaMoeImpl::kBf16SharedDownRows;
        const int64_t groups = (args.m + rows - 1) / rows;
        const int64_t coreFlags = static_cast<int64_t>(MegaMoeImpl::Bf16SharedForwardFlag::Count) * blocks;
        args.waveFlags = reinterpret_cast<uint64_t>(
            scratch.emplace_back(torch::zeros({coreFlags + groups, MegaMoeImpl::INT_CACHELINE},
                                              like.options().dtype(torch::kInt32))).data_ptr());
    }

    SharedBF16Launch(const std::vector<torch::Tensor>& tensors, const torch::Tensor& like, float limit,
                     const StreamAllocations& inputs, bool backward, bool recompute = false, int64_t blocks = 0,
                     bool fp32_weight_grad = false, bool allowTokenQuant = false,
                     bool allowRoutedDy = false, uint64_t replaySourceX = 0)
    {
        if (tensors.empty()) return;
        const size_t base = backward ? 6 : 4;
        const bool separate = (tensors.size() % 2) != 0;
        const size_t suffix = separate ? (backward ? 3U : 1U) : 0U;
        TORCH_CHECK(tensors.size() >= 4U + suffix, "Missing shared tensors");
        const size_t size = tensors.size() - suffix;
        args.separateOutput = separate;
        const bool mx = size != base;
        const bool useRoutedQuantizedX = !backward && size == base + 4;
        const bool tokenQuant = backward && allowTokenQuant && size == base + (recompute ? 6 : 4);
        const bool routedDy = tokenQuant && allowRoutedDy && !separate;
        TORCH_CHECK(!mx || (!separate && useRoutedQuantizedX) || tokenQuant ||
                        size == base + (backward ? (recompute ? 14 : 10) : 6),
                    "Incomplete shared MXFP8 expert state");
        CheckTensor(tensors[0], 2, "shared X");
        const int64_t m = like.size(0), h = separate ? tensors[0].size(1) : like.size(1);
        TORCH_CHECK(h > 0 && h % 64 == 0 && h <= INT32_MAX, "Invalid shared hidden width");
        const auto& w2 = tensors[2];
        TORCH_CHECK(w2.defined() && w2.dim() == 3, "shared_l2_weights must be 3D");
        const auto& w1 = tensors[1];
        const bool transpose = mx && w1.defined() && w1.dim() == 3 && w1.size(1) == h && w2.size(2) == h &&
                               w1.size(2) / 2 == w2.size(1);
        const int64_t f = w2.size(transpose ? 1 : 2);
        TORCH_CHECK(f > 0 && f % 64 == 0 && f <= INT32_MAX / 2 &&
                        m * f <= UINT32_MAX / 2 && h * f <= UINT32_MAX / 2 && m * h <= UINT32_MAX, "shared expert width must be a multiple of 64");
        if (mx) {
            TORCH_CHECK(w1.defined() && w1.sizes() == at::IntArrayRef({1, transpose ? h : 2 * f, transpose ? 2 * f : h})
                            && w2.sizes() == at::IntArrayRef({1, transpose ? f : h, transpose ? h : f}),
                        "Inconsistent shared MXFP8 master layouts");
        }
        auto input = [&](size_t idx, at::IntArrayRef shape, const char* name,
                         torch::ScalarType dtype = torch::kBFloat16) {
            const auto& tensor = tensors[idx];
            CheckTensor(like.device(), tensor, shape, dtype, name);
            inputs.RecordIfForeign(tensor);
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
        // The weight slots carry shape metadata in MXFP8 mode. The GEMMs consume the MX pairs below.
        if (!mx) {
            args.w1 = input(1, {1, 2 * f, h}, "shared_l1_weights");
            args.w2 = input(2, {1, h, f}, "shared_l2_weights");
        }
        const auto& saved = tensors[3];
        if (saved.defined() && saved.scalar_type() == torch::kUInt8) {
            CheckTensor(saved, 1, "shared MXFP8 Gate/Up");
            const int64_t elements = m * f;
            const int64_t bytes = 2 * elements + 2 * (elements / 32) + (limit > 0 ? 3 * (elements / 8) : 0);
            TORCH_CHECK(!recompute && saved.device() == like.device() && saved.numel() == bytes,
                        "Invalid shared MXFP8 Gate/Up state for the current shape, clamp or recompute mode");
            inputs.RecordIfForeign(saved);
            args.savedGateUp = reinterpret_cast<uint64_t>(saved.data_ptr());
            // The forward projections and activation still consume BF16. Backward decodes straight into UB.
            if (!backward) args.gateUp = temp({2, m, f});
        } else {
            args.gateUp = input(3, {2, m, f}, "shared Gate/Up");
        }
        if (!mx || backward) args.activation = temp({m, f});
        if (backward) {
            args.dy = separate ? input(size, {m, h}, "shared dY") : reinterpret_cast<uint64_t>(like.data_ptr());
            args.dh = temp({m, f});
            args.dz = temp({2, m, f});
            args.dxGate = separate ? input(size + 1, {m, h}, "shared dX") : temp({m, h});
            // Shared MX accumulates both input-gradient terms into dxGate in L0C.
            if (!mx) args.dxUp = separate ? input(size + 2, {m, h}, "shared dX Up") : temp({m, h});
            const auto dtype = fp32_weight_grad ? torch::kFloat32 : torch::kBFloat16;
            args.dw1 = input(4, w1.sizes(), "shared dW1", dtype);
            args.dw2 = input(5, w2.sizes(), "shared dW2", dtype);
            args.transposeWeightGrad = transpose;
            args.fp32WeightGrad = fp32_weight_grad;
        } else {
            args.output = separate ? input(size, {m, h}, "shared Y") : temp({m, h});
        }
        if (mx) {
            size_t index = base;
            auto operand = [&](int64_t rows, int64_t k) -> MegaMoeImpl::SharedMXPair {
                const auto data = input(index++, {rows, k}, "shared MXFP8 operand", at::kFloat8_e4m3fn);
                return {data, input(index++, {rows, k / 32}, "shared MXFP8 scale", at::kByte)};
            };
            auto quantBuffer = [&](int64_t elements) -> MegaMoeImpl::SharedMXPair {
                auto bytes = [&](int64_t n) {
                    return reinterpret_cast<uint64_t>(
                        scratch.emplace_back(torch::empty({n}, like.options().dtype(torch::kUInt8))).data_ptr());
                };
                return {bytes(elements), bytes(elements / 32)};
            };
            if (!backward || recompute) {
                const bool reuseX = tokenQuant && routedDy && args.x == replaySourceX;
                args.useRoutedQuantizedX = useRoutedQuantizedX || reuseX;
                if (!reuseX) args.mxX = (useRoutedQuantizedX || tokenQuant) ? quantBuffer(m * h) : operand(m, h);
                args.mxW1 = operand(2 * f, h);
            }
            if (backward) {
                int64_t pad = (m + 63) / 64 * 64;
                args.useRoutedQuantizedDy = routedDy;
                args.quantizeBackwardTokens = tokenQuant;
                // Full groups stream to dHp. Tails, local dY and recompute use
                // a single release after both feature-axis operands are ready.
                args.waitSharedFeatures = tokenQuant && (!routedDy || recompute || m % 256 || h % 256);
                if (!routedDy) args.mxDy = tokenQuant ? quantBuffer(m * h) : operand(m, h);
                args.mxW1T = operand(2 * h, f);
                args.mxW2T = operand(f, h);
                args.mxXToken = tokenQuant ? quantBuffer(h * pad) : operand(h, pad);
                args.mxDyToken = tokenQuant ? quantBuffer(h * pad) : operand(h, pad);
                args.mxDz = quantBuffer(2 * m * f);
                args.mxDzToken = quantBuffer(2 * f * pad);
                args.mxActivationToken = quantBuffer(f * pad);
            } else {
                args.mxW2 = operand(h, f);
                args.mxActivation = quantBuffer(m * f);
            }
        }
        if (!backward && blocks > 0) {
            const int64_t rows = mx ? 256U : MegaMoeImpl::kBf16SharedDownRows;
            const int64_t flags = static_cast<int64_t>(MegaMoeImpl::SharedWaveFlag::Count) * blocks;
            args.waveFlags = reinterpret_cast<uint64_t>(
                scratch.emplace_back(torch::empty({flags + (m + rows - 1) / rows, MegaMoeImpl::INT_CACHELINE},
                                                  like.options().dtype(torch::kInt32))).data_ptr());
        } else if (backward && blocks > 0) {
            const int64_t rows = mx ? 256U : MegaMoeImpl::kBf16SharedDownRows;
            const int64_t groups = (m + rows - 1) / rows;
            args.waveFlags = reinterpret_cast<uint64_t>(
                scratch.emplace_back(torch::zeros({(tokenQuant ? 3 : 2) * groups, MegaMoeImpl::INT_CACHELINE},
                                                  like.options().dtype(torch::kInt32))).data_ptr());
        }
    }
};
}  // namespace deepep::megamoe_native
