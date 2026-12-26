// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// BF16-style two input/two output DMA slots; preserve FP32 TopK accumulation.
#pragma once

// One lane per hidden column. Keep the reference FP32 left fold (including
// +0 on the first route). Merged MX has already rounded the shared sum once.
template <bool Merged>
__simd_vf__ inline void ReduceSharedDxToken(__ubuf__ bfloat16_t* dst, __ubuf__ bfloat16_t* src,
                                           uint32_t hidden, uint32_t topk)
{
    static constexpr Reg::CastTrait toFloat = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                               Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait toBf16 = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT,
                                              Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    uint32_t remaining = hidden;
    for (uint16_t i = 0; i < hidden / 64U; ++i) {
        const uint32_t col = i * 64U;
        auto mask = Reg::UpdateMask<float>(remaining);
        Reg::RegTensor<bfloat16_t> raw, routedBf, gateBf, upBf, sharedBf, outBf;
        Reg::RegTensor<float> acc, next, routed, gate, up, combined, shared, result;
        Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(raw, src + col);
        Reg::Cast<float, bfloat16_t, toFloat>(acc, raw, mask);
        Reg::Adds(acc, acc, 0.0F, mask);
        for (uint16_t k = 1; k < topk; ++k) {
            Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(raw, src + k * hidden + col);
            Reg::Cast<float, bfloat16_t, toFloat>(next, raw, mask);
            Reg::Add(acc, acc, next, mask);
        }
        Reg::Cast<bfloat16_t, float, toBf16>(routedBf, acc, mask);
        Reg::Cast<float, bfloat16_t, toFloat>(routed, routedBf, mask);
        Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(gateBf, src + topk * hidden + col);
        if constexpr (Merged) {
            Reg::Cast<float, bfloat16_t, toFloat>(shared, gateBf, mask);
        } else {
            Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(upBf, src + (topk + 1U) * hidden + col);
            Reg::Cast<float, bfloat16_t, toFloat>(gate, gateBf, mask);
            Reg::Cast<float, bfloat16_t, toFloat>(up, upBf, mask);
            Reg::Add(combined, gate, up, mask);
            Reg::Cast<bfloat16_t, float, toBf16>(sharedBf, combined, mask);
            Reg::Cast<float, bfloat16_t, toFloat>(shared, sharedBf, mask);
        }
        Reg::Add(result, routed, shared, mask);
        Reg::Cast<bfloat16_t, float, toBf16>(outBf, result, mask);
        Reg::DataCopy<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(dst + col, outBf, mask);
    }
}

__aicore__ inline void FusedTrain::CombinePipelined()
{
    // Fit two complete tokens in the original 240 KiB UB. Each slot holds
    // [K routed rows][shared dX or Gate + Up][output], all contiguous BF16.
    const bool addShared = a.shared.f && !a.shared.separateOutput;
    const bool merged = addShared && a.shared.mxDy.data;
    const uint32_t sharedRows = merged ? 1U : 2U;
    constexpr uint32_t kTokenBytes = kDxSlotBytes;
    const uint32_t h = a.hidden;
    const uint32_t k = a.topk;
    if (addShared && (uint64_t(k) + sharedRows + 1U) * h * sizeof(bfloat16_t) <= kTokenBytes) {
        GlobalTensor<bfloat16_t> source, gate, up, dst;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(Peer(a.rank, peer.result)));
        gate.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a.shared.dxGate));
        if (!merged) {
            up.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a.shared.dxUp));
            up.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a.output));
        source.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        gate.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        const uint32_t routed = k * h;
        const uint32_t inputs = routed + sharedRows * h;
        const bool paceReads = PaceDxReads(routed);
        auto issue = [&](uint32_t slot, uint64_t token) __aicore__ {
            const auto id = slot ? EVENT_ID1 : EVENT_ID0;
            LocalTensor<bfloat16_t> input{TPosition::VECIN, slot * kTokenBytes, inputs};
            WaitFlag<HardEvent::V_MTE2>(id);
            if (paceReads) {
                // Limit outstanding GM reads while the paired AIC is doing dW1.
                const uint32_t part = routed / 2U;
                for (uint32_t p = 0; p < 2U; ++p) {
                    DataCopy(input[p * part], source[token * routed + p * part], part);
                    SetFlag<HardEvent::MTE2_S>(EVENT_ID6);
                    WaitFlag<HardEvent::MTE2_S>(EVENT_ID6);
                }
            } else {
                DataCopy(input, source[token * routed], routed);
            }
            DataCopy(input[routed], gate[token * h], h);
            if (!merged) DataCopy(input[routed + h], up[token * h], h);
            SetFlag<HardEvent::MTE2_V>(id);
        };
        // Use one AIV per pair for local dX to reduce contention with dW1.
        // Both lanes still drain their events and copy their share of dP.
        const uint32_t stride = GetBlockNum();
        const uint32_t first = (VCore() & 1U) ? a.tokens : VCore() / 2U;
        uint32_t slot = 0;
        if (first < a.tokens) issue(0U, first);
        for (uint64_t token = first; token < a.tokens; token += stride, slot ^= 1U) {
            if (token + stride < a.tokens) issue(slot ^ 1U, token + stride);
            const auto id = slot ? EVENT_ID1 : EVENT_ID0;
            const uint32_t base = slot * kTokenBytes;
            LocalTensor<bfloat16_t> input{TPosition::VECIN, base, inputs};
            LocalTensor<bfloat16_t> out{TPosition::VECOUT, base + inputs * 2U, h};
            WaitFlag<HardEvent::MTE2_V>(id);
            WaitFlag<HardEvent::MTE3_V>(id);
            auto* inPtr = reinterpret_cast<__ubuf__ bfloat16_t*>(input.GetPhyAddr());
            auto* outPtr = reinterpret_cast<__ubuf__ bfloat16_t*>(out.GetPhyAddr());
            if (merged) {
                __VEC_SCOPE__ { ReduceSharedDxToken<true>(outPtr, inPtr, h, k); }
            } else {
                __VEC_SCOPE__ { ReduceSharedDxToken<false>(outPtr, inPtr, h, k); }
            }
            SetFlag<HardEvent::V_MTE2>(id);
            SetFlag<HardEvent::V_MTE3>(id);
            WaitFlag<HardEvent::V_MTE3>(id);
            DataCopy(dst[token * h], out, h);
            SetFlag<HardEvent::MTE3_V>(id);
        }
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        PipeBarrier<PIPE_ALL>();
        CopyTopkGradient();
        return;
    }
    // H is a single 64-aligned tile of at most 8192 columns. Split only along TopK.
    constexpr uint32_t kInSlotBytes = 57344U;
    const uint32_t maxBurst = kInSlotBytes / (h * sizeof(bfloat16_t));
    const uint32_t burst = Min(maxBurst, (k + 1U) / 2U);
    const uint32_t chunks = (k + burst - 1U) / burst;
    LocalTensor<float> temp{TPosition::VECCALC, 114688U, 8192};
    LocalTensor<float> sum{TPosition::VECCALC, 147456U, 8192};
    LocalTensor<bfloat16_t> sharedGateBuf{TPosition::VECIN, 212992U, 8192};
    LocalTensor<bfloat16_t> sharedUpBuf{TPosition::VECIN, 229376U, 8192};
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    uint32_t outputSlot = 0;
    const uint64_t peerResultBase = reinterpret_cast<uint64_t>(Peer(a.rank, peer.result));
    for (uint64_t token = VCore(); token < a.tokens; token += VCores(), outputSlot ^= 1) {
        LocalTensor<bfloat16_t> result{TPosition::VECOUT, 180224U + outputSlot * 16384U, 8192};
        const auto outId = outputSlot ? EVENT_ID1 : EVENT_ID0;
        if (addShared) {
            const uint64_t offset = token * h * sizeof(bfloat16_t);
            GlobalTensor<bfloat16_t> gGate, gUp;
            gGate.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a.shared.dxGate + offset));
            gGate.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
            DataCopyPad(sharedGateBuf, gGate, DataCopyExtParams{1, h * 2, 0, 0, 0},
                        DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
            if (!merged) {
                gUp.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a.shared.dxUp + offset));
                gUp.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                DataCopyPad(sharedUpBuf, gUp, DataCopyExtParams{1, h * 2, 0, 0, 0},
                            DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        }
        auto loadChunk = [&](uint32_t cIdx) __aicore__ {
            const uint32_t slot = cIdx & 1U;
            const auto id = slot ? EVENT_ID1 : EVENT_ID0;
            const uint32_t kStart = cIdx * burst;
            const uint32_t kTake = Min(k - kStart, burst);
            LocalTensor<bfloat16_t> input{TPosition::VECIN, slot * kInSlotBytes, kInSlotBytes / sizeof(bfloat16_t)};
            GlobalTensor<bfloat16_t> source;
            source.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(peerResultBase) + (token * k + kStart) * h);
            source.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            WaitFlag<HardEvent::V_MTE2>(id);
            DataCopyPad(input, source, DataCopyExtParams{1, kTake * h * 2U, 0, 0, 0},
                        DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_V>(id);
        };
        for (uint32_t c = 0; c < (chunks < 2U ? chunks : 2U); ++c) loadChunk(c);
        WaitFlag<HardEvent::MTE3_V>(outId);
        for (uint32_t c = 0; c < chunks; ++c) {
            const uint32_t slot = c & 1U;
            const auto id = slot ? EVENT_ID1 : EVENT_ID0;
            const uint32_t kStart = c * burst;
            const uint32_t kTake = Min(k - kStart, burst);
            LocalTensor<bfloat16_t> input{TPosition::VECIN, slot * kInSlotBytes, kInSlotBytes / sizeof(bfloat16_t)};
            WaitFlag<HardEvent::MTE2_V>(id);
            for (uint32_t j = 0; j < kTake; ++j) {
                const bool first = (kStart + j) == 0U;
                MegaMoeBF16Routing::AccumulateUnpermuteRoute(sum, temp, input[j * h], h, first);
                if (first) {
                    Adds(sum, sum, 0.0f, h);
                    PipeBarrier<PIPE_V>();
                }
            }
            SetFlag<HardEvent::V_MTE2>(id);
            if (c + 2U < chunks) loadChunk(c + 2U);
        }
        if (addShared) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            PipeBarrier<PIPE_V>();
            if (merged) {
                Cast(result, sum, RoundMode::CAST_RINT, h);
                PipeBarrier<PIPE_V>();
                Cast(sum, result, RoundMode::CAST_NONE, h);
                Cast(temp, sharedGateBuf, RoundMode::CAST_NONE, h);
                PipeBarrier<PIPE_V>();
                Add(sum, sum, temp, h);
                PipeBarrier<PIPE_V>();
                Cast(result, sum, RoundMode::CAST_RINT, h);
            } else {
                __VEC_SCOPE__
                {
                    static constexpr AscendC::Reg::CastTrait toFloat = {
                        AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
                        AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
                    static constexpr AscendC::Reg::CastTrait toBf16 = {
                        AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT,
                        AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
                    auto* sPtr = reinterpret_cast<__ubuf__ float*>(sum.GetPhyAddr());
                    auto* gPtr = reinterpret_cast<__ubuf__ bfloat16_t*>(sharedGateBuf.GetPhyAddr());
                    auto* uPtr = reinterpret_cast<__ubuf__ bfloat16_t*>(sharedUpBuf.GetPhyAddr());
                    auto* dstPtr = reinterpret_cast<__ubuf__ bfloat16_t*>(result.GetPhyAddr());
                    uint32_t remaining = h;
                    for (uint16_t i = 0; i < h / 64U; ++i) {
                        auto mask = AscendC::Reg::UpdateMask<float>(remaining);
                        AscendC::Reg::RegTensor<float> s, rf, gf, uf, shF, shRf, outF;
                        AscendC::Reg::RegTensor<bfloat16_t> rBf, gBf, uBf, shBf, outBf;
                        AscendC::Reg::DataCopy(s, sPtr + i * 64U);
                        AscendC::Reg::Cast<bfloat16_t, float, toBf16>(rBf, s, mask);
                        AscendC::Reg::Cast<float, bfloat16_t, toFloat>(rf, rBf, mask);
                        AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(gBf, gPtr + i * 64U);
                        AscendC::Reg::Cast<float, bfloat16_t, toFloat>(gf, gBf, mask);
                        AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(uBf, uPtr + i * 64U);
                        AscendC::Reg::Cast<float, bfloat16_t, toFloat>(uf, uBf, mask);
                        AscendC::Reg::Add(shF, gf, uf, mask);
                        AscendC::Reg::Cast<bfloat16_t, float, toBf16>(shBf, shF, mask);
                        AscendC::Reg::Cast<float, bfloat16_t, toFloat>(shRf, shBf, mask);
                        AscendC::Reg::Add(outF, rf, shRf, mask);
                        AscendC::Reg::Cast<bfloat16_t, float, toBf16>(outBf, outF, mask);
                        AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::StoreDist::DIST_PACK_B32>(dstPtr + i * 64U, outBf,
                                                                                                   mask);
                    }
                }
            }
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
        } else {
            Cast(result, sum, RoundMode::CAST_RINT, h);
        }
        SetFlag<HardEvent::V_MTE3>(outId);
        WaitFlag<HardEvent::V_MTE3>(outId);
        GlobalTensor<bfloat16_t> output;
        output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a.output) + token * h);
        DataCopyPad(output, result, DataCopyExtParams{1, h * 2, 0, 0, 0});
        SetFlag<HardEvent::MTE3_V>(outId);
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    PipeBarrier<PIPE_ALL>();
    CopyTopkGradient();
}

__aicore__ inline void FusedTrain::CopyTopkGradient()
{
    const uint64_t bytes = uint64_t(a.tokens) * a.topk * WeightBytes();
    const uint64_t stripe = ((bytes + VCores() * 32 - 1) / (VCores() * 32)) * 32;
    const uint64_t offset = uint64_t(VCore()) * stripe;
    if (offset >= bytes) return;
    Copy(a.dpOutput + offset, reinterpret_cast<uint64_t>(Peer(a.rank, peer.dp)) + offset,
         bytes - offset < stripe ? bytes - offset : stripe);
}
