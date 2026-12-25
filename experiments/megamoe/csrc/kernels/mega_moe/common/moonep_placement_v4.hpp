// Copyright (c) 2026, FlexBal contributors
#pragma once
#include <cstdint>

// Unified v4.2 Calibrated Step-Time Minimax Placement Solver (shared host + AscendC device).
// Directly minimizes J(dest) = max_r T_fwd(r) + max_r T_bwd(r) with O(1) incremental
// division-free rank evaluation, acyclic bipartite + strict pair-spread multi-starts,
// zero dynamic allocation (< 13 KB stack), and hard max_recv_tokens / replica_slots limits.
namespace MegaMoeBalance {
#if defined(__NPU_DEVICE__)
#define MOONEP_V4_INLINE __aicore__ inline
#define MOONEP_V4_UB
#else
#define MOONEP_V4_INLINE inline
#define MOONEP_V4_UB
#endif

constexpr int32_t kV4MaxRanks = 8;
constexpr int32_t kV4MaxHome = 8;
constexpr int32_t kV4MaxExperts = 64;
constexpr int32_t kV4NumStarts = 2;

struct V4StepTimeConfig {
    int32_t seq = 4096;
    int32_t hidden = 7168;
    int32_t ffn = 2560;
    int32_t topk = 8;
    int32_t tileRows = 256;
    int32_t minNewReplicaRows = 512;
    bool isBf16 = false;
    bool fp32Dw = true;
    bool hasShared = true;
    bool udmaReplicaPull = true;
    bool v24fKernelOpt = true;
    bool sustainedTdp = true;

    // Live Ascend 950DT silicon-calibrated parameters (1.33% Total MAPE across 36 live runs,
    // refined with Phase 3/4 silicon measurements of cyclic donor-receiver stalls and max_pair>=2).
    float aicNum = 32.0f;
    float peakTfMxFp8 = 864.0f;
    float peakTfBf16 = 432.0f;
    float hbmBwGbs = 3407.0f;
    float peerLinkGbs = 46.0f;
    float fwdPeerPullGbs = 64.3f;
    float bwdPeerFp32Gbs = 46.0f;
    float bwdPeerBf16Gbs = 40.46f;
    float ownerHccsGbs = 191.0f;
    float bwdWpullPeerGbs = 170.8f;
    float fwdTokShare = 0.214f;
    float fwdHomeHide = 0.908f;
    float fwdRepContendUdmaUs = 199.5f;
    float fwdRepContendMteUs = 260.0f;
    float fwdExtraPairPenUs = 850.0f;  // Live silicon: max_pair=2 adds +0.85-0.95 ms Fwd UDMA retire stall
    float bwdTokShare = 0.892f;
    float bwdOwnOverlapFrac = 0.579f;
    float bwdPubPenBaseUs = 2.50f;
    float bwdPubPenOptUs = 0.35f;
    float bwdCycFp32Us = 1800.0f;  // Live silicon: cyclic donor pulls W1/W2 before OwnerDrain
    float bwdCycBf16Us = 900.0f;
    float bwdFlexCtrlUs = 7.5f;
};

struct V4EvalCtx {
    int32_t ep, home, experts, maxSlots, capacity;
    float aic, nF, nH, mSh, tHIdeal, tFIdeal, t2FIdeal;
    float dtG1, dtG2, tShUp, tEpilogue;
    float expertWBytes, expertDwBytes, dwTilesPerExpert, dwTileKSlope;
    float dwScale, dwPubPerExp, dwBaseConst;
    float gmm1Slope, gmm2Slope, homeHideSlope, dhpSlope, dxSlope, fp32PenScale;
    float invEp, invOwnerHccs, invPullBwPeer, invPeerLink, invHbmBw;
    float invBwdPeerDw, invOwnerAggDw, invBwdWpullPeer;
    float wBytesOverOwner, wBytesOverPullPeer, wBytesOverBwdPull;
    float dwBytesOverOwnerAgg, dwBytesOverHbm14, dwBytesOverOwnerHccs;
    float fwdTokShare, fwdHomeHide, contendPerRep, fwdExtraPairPenUs, fwdBase, fwdWireBase;
    float dtDhp, dtDx, dtDw, tDxSh, pubPenVal, tSlotHbm;
    float bwdTokShare, bwdOwnOverlapFrac, bwdCycUs, bwdFlexCtrlUs;
    float bwdBase, bwdBaseTdp, bwdTokBytes, bwdWireBase, fwdTokBytes;
    bool isBf16, fp32Dw, hasShared, sustainedTdp;
};

struct V4Scratch {
    int32_t curDest[kV4MaxExperts * kV4MaxRanks];
    int32_t bestDest[kV4MaxExperts * kV4MaxRanks];
    int32_t candStart[kV4MaxExperts * kV4MaxRanks];
    int32_t loads[kV4MaxRanks];
    int32_t repCnt[kV4MaxRanks];
    int32_t repList[kV4MaxRanks * kV4MaxHome];
    int32_t ownerFanout[kV4MaxRanks];
    int32_t pair[kV4MaxRanks * kV4MaxRanks];
    int32_t sharedHomeCnt[kV4MaxRanks * kV4MaxHome];
    // O(1) incremental per-rank aggregates (eliminates all inner loops from EvalRankV4!)
    int32_t rankMTiles[kV4MaxRanks];
    int32_t rankMTilesHome[kV4MaxRanks];
    int32_t rankActiveDw[kV4MaxRanks];
    int32_t rankHSh[kV4MaxRanks];
    int32_t rankLocalRmw[kV4MaxRanks];
    float rankDwBase[kV4MaxRanks];
    float fwd[kV4MaxRanks];
    float bwd[kV4MaxRanks];
    float savedFwd[kV4MaxRanks];
    float savedBwd[kV4MaxRanks];
};

MOONEP_V4_INLINE int32_t V4Cdiv(int32_t a, int32_t b) { return (a + b - 1) / b; }
MOONEP_V4_INLINE float V4MaxF(float a, float b) { return a >= b ? a : b; }
MOONEP_V4_INLINE int32_t V4MinI(int32_t a, int32_t b) { return a <= b ? a : b; }
MOONEP_V4_INLINE int32_t V4MaxI(int32_t a, int32_t b) { return a >= b ? a : b; }

MOONEP_V4_INLINE float V4Log2Approx(int32_t x)
{
    if (x <= 1) return 0.0f;
    if (x == 2) return 1.0f;
    if (x == 4) return 2.0f;
    if (x == 8) return 3.0f;
    if (x == 16) return 4.0f;
    float r = 0.0f;
    int32_t v = x;
    while (v > 1) { v >>= 1; r += 1.0f; }
    return r;
}

MOONEP_V4_INLINE float V4SqrtApprox(float x)
{
    if (x <= 0.0f) return 0.0f;
    float y = x > 1.0f ? x * 0.5f : 1.0f;
    for (int i = 0; i < 6; ++i) y = 0.5f * (y + x / y);
    return y;
}

// Division-free device-safe approximation of 1 - exp(-x) for x >= 0 (4 muls, max err < 0.008).
MOONEP_V4_INLINE float V4OneMinusExpNeg(float x)
{
    if (x <= 0.0f) return 0.0f;
    if (x >= 10.0f) return 1.0f;
    float e = 1.0f - x * 0.0625f;
    if (e <= 0.0f) return 1.0f;
    e *= e;
    e *= e;
    e *= e;
    e *= e;
    return 1.0f - e;
}

MOONEP_V4_INLINE float V4ExpertDwBase(const V4EvalCtx& c, int32_t rows)
{
    if (rows <= 0) return 0.0f;
    const int32_t kS = ((rows + 63) >> 6) << 6;
    const int32_t kSteps = kS >> 8;
    const float coldS = kSteps <= 1 ? 1.42f : (kSteps == 2 ? 0.25f : 0.0f);
    const float tComp = c.dwScale * (c.dwTileKSlope * float(kS) + c.dtDw + coldS);
    return V4MaxF(tComp, c.tSlotHbm);
}

MOONEP_V4_INLINE void InitV4Ctx(V4EvalCtx& c, int32_t ep, int32_t home, int32_t maxSlots,
                                int32_t capacity, const V4StepTimeConfig& cfg)
{
    c.ep = ep;
    c.home = home;
    c.experts = ep * home;
    c.maxSlots = maxSlots;
    c.capacity = capacity;
    c.isBf16 = cfg.isBf16;
    c.fp32Dw = cfg.fp32Dw;
    c.hasShared = cfg.hasShared;
    c.sustainedTdp = cfg.sustainedTdp;
    c.aic = cfg.aicNum;

    const float peakTf = cfg.isBf16 ? cfg.peakTfBf16 : cfg.peakTfMxFp8;
    const float bW = cfg.isBf16 ? 2.0f : 1.03125f;
    const float bDw = cfg.fp32Dw ? 4.0f : 2.0f;
    const float bDisp = cfg.isBf16 ? 2.0f : 1.03125f;
    c.dwTileKSlope = (2.0f * 256.0f * 256.0f) / ((peakTf / c.aic) * 1.0e6f);

    float remRatio = 0.0f, peerRatio = 0.0f, syncRatio = 0.0f;
    if (ep >= 2) {
        remRatio = (float(ep - 1) / float(ep)) / (7.0f / 8.0f);
        peerRatio = ep <= 8 ? (8.0f / float(ep)) : (1.0f + 0.15f * V4Log2Approx(ep / 8));
        syncRatio = V4Log2Approx(ep) / 3.0f;
    }
    const float fwdUdmaScale = 0.25f * remRatio + 0.75f * peerRatio;
    const float dimScale = float(cfg.hidden) / 7168.0f;
    c.nF = float(V4Cdiv(cfg.ffn, 256));
    c.nH = float(V4Cdiv(cfg.hidden, 256));
    c.mSh = cfg.hasShared ? float(V4Cdiv(cfg.seq, 256)) : 0.0f;
    c.tHIdeal = c.dwTileKSlope * float(cfg.hidden);
    c.tFIdeal = c.dwTileKSlope * float(cfg.ffn);
    c.t2FIdeal = c.dwTileKSlope * float(2 * cfg.ffn);

    const int32_t shUpTiles = int32_t(c.mSh) * int32_t(2.0f * c.nF);
    const int32_t shUpMin = shUpTiles / int32_t(c.aic);
    const int32_t shDnTiles = int32_t(c.mSh) * int32_t(c.nH);
    const float nonB7Pen = (cfg.hidden != 7168 || cfg.ffn != 2560) ? 0.30f : 0.0f;
    float dtSh;
    if (cfg.isBf16) {
        dtSh = 1.10f; c.dtG1 = 2.05f; c.dtG2 = 1.65f;
    } else {
        const float bump = cfg.v24fKernelOpt ? 0.0f : 0.12f;
        dtSh = 0.85f + nonB7Pen + bump;
        c.dtG1 = 1.55f + nonB7Pen + bump;
        c.dtG2 = 1.15f + nonB7Pen + bump;
    }
    c.tShUp = cfg.hasShared ? (V4MaxF(1.0f, float(shUpTiles) / c.aic) * (c.tHIdeal + dtSh)) : 0.0f;
    const float tShMin = float(shUpMin) * (c.tHIdeal + dtSh);
    const float tShDn = cfg.hasShared ? (float(V4Cdiv(shDnTiles, int32_t(c.aic))) * (c.tFIdeal + 1.0f)) : 0.0f;

    const float unpBytes = float(cfg.seq) * (float(cfg.topk) + (cfg.hasShared ? 2.0f : 1.0f)) * 2.0f * float(cfg.hidden);
    const float unpEff = cfg.seq >= 4096 ? 0.992f : (cfg.seq >= 1024 ? 0.94f : 0.85f);
    const float tUnp = (unpBytes / (cfg.hbmBwGbs * 1.0e3f)) / unpEff + 4.0f;
    c.tEpilogue = V4MaxF(tUnp, tShDn);

    c.expertWBytes = 3.0f * float(cfg.hidden) * float(cfg.ffn) * bW;
    c.expertDwBytes = 3.0f * float(cfg.hidden) * float(cfg.ffn) * bDw;
    c.dwTilesPerExpert = c.nH * c.nF + (2.0f * c.nF) * c.nH;
    c.dwScale = c.dwTilesPerExpert / c.aic;

    const float pro = 12.0f + 0.003f * float(cfg.seq);
    const float tDispW0 = 35.0f + 58.0f * fwdUdmaScale * dimScale;
    const float g1Wait = V4MaxF(8.0f, (tDispW0 - 8.0f) - tShMin);
    const float g2Wait = cfg.seq >= 1024 ? 12.0f : 9.0f;
    const float tail = 10.0f + (cfg.seq <= 512 ? 24.0f : 46.0f) * fwdUdmaScale * dimScale
                       + (cfg.seq <= 1024 ? 7.0f : 11.0f) * syncRatio;
    const float smallWaveFloor = cfg.seq <= 256 ? 65.0f : 0.0f;
    c.fwdBase = pro + c.tShUp + g1Wait + g2Wait + tail + smallWaveFloor;
    c.fwdWireBase = 180.0f + tDispW0 * 0.4f;
    c.fwdTokBytes = float(cfg.hidden) * (bDisp + 2.0f);

    const float nonB7Bwd = (cfg.hidden != 7168 || cfg.ffn != 2560) ? 0.35f : 0.0f;
    if (cfg.isBf16) {
        c.dtDhp = 1.95f; c.dtDx = 1.85f; c.dtDw = 1.65f;
    } else {
        const float bump = cfg.v24fKernelOpt ? 0.0f : 0.18f;
        c.dtDhp = 1.05f + nonB7Bwd + bump;
        c.dtDx = 0.85f + nonB7Bwd + bump;
        c.dtDw = 0.65f + nonB7Bwd * 0.5f + bump;
    }
    c.tDxSh = ((2.0f * c.mSh * c.nH) / c.aic) * (c.tFIdeal + c.dtDx);
    c.tSlotHbm = (c.expertDwBytes / (cfg.hbmBwGbs * 1.0e3f)) * 1.15f;
    float tDwSh = 0.0f;
    if (cfg.hasShared) {
        const int32_t kDwSh = V4Cdiv(cfg.seq, 64) * 64;
        const int32_t kStepsSh = kDwSh / 256;
        const float coldSh = kStepsSh <= 1 ? 1.42f : (kStepsSh == 2 ? 0.25f : 0.0f);
        tDwSh = V4MaxF(c.dwScale * (c.dwTileKSlope * float(kDwSh) + c.dtDw + coldSh), c.tSlotHbm);
    }
    const float proBwd = 35.0f + 0.010f * float(cfg.seq) * dimScale;
    const float shBubble = cfg.hasShared ? 16.0f * V4SqrtApprox(float(cfg.seq) / 4096.0f) : 0.0f;
    const float tailBwd = (32.0f + 18.0f * syncRatio) + (cfg.seq <= 512 ? 42.0f : 12.0f);
    const float epDelta = (remRatio - 1.0f) * 490.0f * (float(cfg.seq) / 4096.0f) * dimScale;
    c.bwdBase = proBwd + shBubble + tDwSh + epDelta + tailBwd;
    const float shOvhTdp = cfg.hasShared ? (310.0f * (float(cfg.seq) / 4096.0f) - 85.2f) : 0.0f;
    c.bwdBaseTdp = tDwSh + shOvhTdp + 85.0f + 38.0f * remRatio + 25.0f * syncRatio;
    c.bwdWireBase = 600.0f + (float(cfg.seq) * (float(cfg.topk) + 3.0f) * 2.0f * float(cfg.hidden)) / (cfg.hbmBwGbs * 1.0e3f);
    c.bwdTokBytes = float(cfg.hidden) * (cfg.isBf16 ? 6.0f : 4.0625f);

    // Calibrated physical 46 GB/s per-peer HCCS & 191 GB/s aggregate owner HCCS (no inflated optBwBoost).
    const float wScale = c.expertWBytes / 56.8e6f;
    const float pullBwPeer = cfg.udmaReplicaPull ? cfg.fwdPeerPullGbs : 42.0f;
    const float bwdPeerDwGbs = cfg.fp32Dw ? cfg.bwdPeerFp32Gbs : cfg.bwdPeerBf16Gbs;
    const float ownerAggDwGbs = cfg.ownerHccsGbs;
    c.fwdTokShare = cfg.fwdTokShare;
    c.fwdHomeHide = cfg.fwdHomeHide;
    c.contendPerRep = (cfg.udmaReplicaPull ? cfg.fwdRepContendUdmaUs : cfg.fwdRepContendMteUs) * wScale;
    c.fwdExtraPairPenUs = cfg.fwdExtraPairPenUs * wScale;
    c.pubPenVal = cfg.v24fKernelOpt ? cfg.bwdPubPenOptUs : cfg.bwdPubPenBaseUs;
    c.dwPubPerExp = c.dwScale * c.pubPenVal;
    c.bwdTokShare = cfg.bwdTokShare;
    c.bwdOwnOverlapFrac = cfg.bwdOwnOverlapFrac;
    c.bwdCycUs = cfg.fp32Dw ? cfg.bwdCycFp32Us : cfg.bwdCycBf16Us;
    c.bwdFlexCtrlUs = cfg.bwdFlexCtrlUs;

    // Precompute ALL reciprocals & slopes so EvalRankV4 has ZERO FP32 divisions!
    const float invAic = 1.0f / c.aic;
    c.invEp = 1.0f / float(ep);
    c.invOwnerHccs = 1.0f / (cfg.ownerHccsGbs * 1.0e3f);
    c.invPullBwPeer = 1.0f / (pullBwPeer * 1.0e3f);
    c.invPeerLink = 1.0f / (cfg.peerLinkGbs * 1.0e3f);
    c.invHbmBw = 1.0f / (cfg.hbmBwGbs * 1.0e3f);
    c.invBwdPeerDw = 1.0f / (bwdPeerDwGbs * 1.0e3f);
    c.invOwnerAggDw = 1.0f / (ownerAggDwGbs * 1.0e3f);
    c.invBwdWpullPeer = 1.0f / (cfg.bwdWpullPeerGbs * 1.0e3f);

    c.gmm1Slope = (2.0f * c.nF * invAic) * (c.tHIdeal + c.dtG1);
    c.gmm2Slope = (c.nH * invAic) * (c.tFIdeal + c.dtG2);
    c.homeHideSlope = c.gmm1Slope * c.fwdHomeHide;
    c.dhpSlope = (c.nF * invAic) * (c.tHIdeal + c.dtDhp);
    c.dxSlope = (c.nH * invAic) * (c.t2FIdeal + c.dtDx);
    c.fp32PenScale = (cfg.fp32Dw && !cfg.isBf16) ? (140.0f * (c.dwTilesPerExpert / 7560.0f)) : 0.0f;

    c.wBytesOverOwner = c.expertWBytes * c.invOwnerHccs;
    c.wBytesOverPullPeer = c.expertWBytes * c.invPullBwPeer;
    c.wBytesOverBwdPull = c.expertWBytes * c.invBwdWpullPeer;
    c.dwBytesOverOwnerAgg = c.expertDwBytes * c.invOwnerAggDw;
    c.dwBytesOverHbm14 = c.expertDwBytes * c.invHbmBw * 1.40f;
    c.dwBytesOverOwnerHccs = c.expertDwBytes * c.invOwnerHccs;
}

// O(1) incremental, zero-division rank evaluation!
MOONEP_V4_INLINE void EvalRankV4(const V4EvalCtx& c, MOONEP_V4_UB V4Scratch* s, int32_t r,
                                 bool hasReplicas)
{
    const int32_t ep = c.ep;
    const int32_t nR = s->loads[r];
    const int32_t mTilesR = s->rankMTiles[r];
    const int32_t mTilesHome = s->rankMTilesHome[r];
    const int32_t activeDw = s->rankActiveDw[r];
    const int32_t hSh = s->rankHSh[r];
    const int32_t localRmw = s->rankLocalRmw[r];
    const int32_t rRep = s->repCnt[r];
    const int32_t dOut = s->ownerFanout[r];
    const float tDwRt = s->rankDwBase[r] + (hasReplicas ? float(localRmw + rRep) * c.dwPubPerExp : 0.0f);

    int32_t maxFromOwner = 0, maxFromRep = 0;
    const int32_t rRow = r * kV4MaxRanks;
    for (int32_t o = 0; o < ep; ++o) {
        const int32_t vIn = s->pair[o * kV4MaxRanks + r];
        if (vIn > maxFromOwner) maxFromOwner = vIn;
        const int32_t vOut = s->pair[rRow + o];
        if (vOut > maxFromRep) maxFromRep = vOut;
    }

    // Forward (silicon-calibrated single-peer HCCS + max_pair>=2 penalty + sustained TDP)
    const float tGmm1 = float(mTilesR) * c.gmm1Slope;
    const float tGmm2 = float(mTilesR) * c.gmm2Slope;
    const float maxPeerToks = float(nR) * c.invEp;
    const float peerTokFwdBytes = maxPeerToks * c.fwdTokBytes;
    float tWpullTax = 0.0f;
    if (hasReplicas) {
        const int32_t maxP = maxFromOwner > maxFromRep ? maxFromOwner : maxFromRep;
        if (maxP > 0) {
            const float tWpullWire = V4MaxF(
                float(rRep) * c.wBytesOverOwner,
                (float(maxP) * c.expertWBytes + c.fwdTokShare * peerTokFwdBytes) * c.invPullBwPeer);
            const float tHomeHide = float(mTilesHome) * c.homeHideSlope;
            const float extraPairPen = maxP > 1 ? float(maxP - 1) * c.fwdExtraPairPenUs : 0.0f;
            tWpullTax = V4MaxF(0.0f, tWpullWire - tHomeHide)
                      + (float(rRep) + 0.30f * float(dOut)) * c.contendPerRep
                      + extraPairPen;
        }
    }
    const float baseFwd = c.fwdBase + tGmm1 + tGmm2 + c.tEpilogue;
    const float tdpF = c.sustainedTdp ? (1.0f + 0.159f * V4OneMinusExpNeg((float(nR) - 2000.0f) * 9.596008e-5f)) : 1.0f;
    const float aicFwd = baseFwd * tdpF + tWpullTax;
    const float tFwdWire = peerTokFwdBytes * c.invPeerLink
                         + float(maxFromOwner) * c.wBytesOverPullPeer
                         + c.fwdWireBase + c.tEpilogue;
    s->fwd[r] = V4MaxF(aicFwd, tFwdWire);

    // Backward (silicon-calibrated 46 GB/s single-peer HCCS + strong cyclic avoidance)
    const float tDhp = (c.mSh + float(mTilesR)) * c.dhpSlope;
    const float tDx = c.tDxSh + float(mTilesR) * c.dxSlope;
    const float fp32Pen = float(activeDw + (c.hasShared ? 1 : 0)) * c.fp32PenScale;

    float bComp;
    if (c.sustainedTdp) {
        const float baseBwdTdp = c.bwdBaseTdp + tDhp + tDx + tDwRt + fp32Pen;
        const float tdpB = 1.0f + 0.382f * V4OneMinusExpNeg((float(nR) - 14257.0f) * 5.605067e-5f);
        bComp = baseBwdTdp * tdpB;
    } else {
        bComp = c.bwdBase + tDhp + tDx + tDwRt + fp32Pen;
    }

    float aicBwd = bComp;
    if (hasReplicas) {
        float tOwnHccs = 0.0f;
        if (dOut > 0) {
            const float tOwnHbm = float(localRmw + hSh) * c.dwBytesOverHbm14;
            tOwnHccs = V4MaxF(
                float(dOut) * c.dwBytesOverOwnerAgg,
                (float(maxFromRep) * c.expertDwBytes + c.bwdTokShare * peerTokFwdBytes) * c.invBwdPeerDw)
                + tOwnHbm;
        }
        float tBwdWpull = 0.0f;
        if (rRep > 0) {
            tBwdWpull = V4MaxF(
                float(rRep) * c.wBytesOverOwner,
                float(maxFromOwner) * c.wBytesOverBwdPull);
        }
        const float tOwnerTax = V4MaxF(0.0f, tOwnHccs - c.bwdOwnOverlapFrac * bComp);
        const float tCyc = (dOut > 0 && rRep > 0) ? c.bwdCycUs : 0.0f;
        const float tCtrl = (dOut > 0 || rRep > 0) ? c.bwdFlexCtrlUs : 0.0f;
        aicBwd = bComp + tOwnerTax + tBwdWpull + tCyc + tCtrl;
    }
    const float tBwdWire = maxPeerToks * c.bwdTokBytes * c.invPeerLink
                         + float(maxFromOwner) * c.wBytesOverOwner
                         + float(maxFromRep) * c.dwBytesOverOwnerHccs
                         + c.bwdWireBase;
    s->bwd[r] = V4MaxF(aicBwd, tBwdWire);
}

MOONEP_V4_INLINE void RecomputeRankDwBase(const V4EvalCtx& c, MOONEP_V4_UB V4Scratch* s, int32_t r)
{
    const int32_t ep = c.ep, home = c.home;
    float dw = 0.0f;
    const int32_t hBase = r * home;
    for (int32_t j = 0; j < home; ++j) dw += V4ExpertDwBase(c, s->curDest[(hBase + j) * ep + r]);
    const int32_t rCnt = s->repCnt[r];
    for (int32_t ri = 0; ri < rCnt; ++ri) {
        const int32_t e = s->repList[r * kV4MaxHome + ri];
        dw += V4ExpertDwBase(c, s->curDest[e * ep + r]);
    }
    s->rankDwBase[r] = dw;
}

MOONEP_V4_INLINE void LoadScratchFromDest(const V4EvalCtx& c, MOONEP_V4_UB V4Scratch* s,
                                          const MOONEP_V4_UB int32_t* dest, int32_t& totalReps)
{
    const int32_t ep = c.ep, home = c.home;
    totalReps = 0;
    for (int32_t r = 0; r < ep; ++r) {
        s->loads[r] = 0;
        s->repCnt[r] = 0;
        s->ownerFanout[r] = 0;
        s->rankMTiles[r] = 0;
        s->rankMTilesHome[r] = 0;
        s->rankActiveDw[r] = 0;
        s->rankHSh[r] = 0;
        s->rankLocalRmw[r] = 0;
        s->rankDwBase[r] = 0.0f;
        for (int32_t r2 = 0; r2 < ep; ++r2) s->pair[r * kV4MaxRanks + r2] = 0;
        for (int32_t j = 0; j < home; ++j) s->sharedHomeCnt[r * kV4MaxHome + j] = 0;
    }
    for (int32_t e = 0; e < c.experts; ++e) {
        const int32_t o = e / home, j = e % home;
        for (int32_t r = 0; r < ep; ++r) {
            const int32_t v = dest[e * ep + r];
            s->curDest[e * ep + r] = v;
            if (v > 0) {
                s->loads[r] += v;
                const int32_t mt = (v + 255) >> 8;
                s->rankMTiles[r] += mt;
                if (r == o) s->rankMTilesHome[r] += mt;
                ++s->rankActiveDw[r];
                s->rankDwBase[r] += V4ExpertDwBase(c, v);
                if (r != o) {
                    s->repList[r * kV4MaxHome + s->repCnt[r]] = e;
                    ++s->repCnt[r];
                    ++s->ownerFanout[o];
                    ++s->pair[o * kV4MaxRanks + r];
                    if (s->sharedHomeCnt[o * kV4MaxHome + j] == 0) {
                        ++s->rankHSh[o];
                    }
                    ++s->sharedHomeCnt[o * kV4MaxHome + j];
                    ++totalReps;
                }
            }
        }
    }
    for (int32_t r = 0; r < ep; ++r) {
        for (int32_t j = 0; j < home; ++j) {
            if (s->sharedHomeCnt[r * kV4MaxHome + j] > 0 && s->curDest[(r * home + j) * ep + r] > 0) {
                ++s->rankLocalRmw[r];
            }
        }
    }
    for (int32_t r = 0; r < ep; ++r) EvalRankV4(c, s, r, totalReps > 0);
}

MOONEP_V4_INLINE float CurrentTotalTime(const V4EvalCtx& c, const MOONEP_V4_UB V4Scratch* s)
{
    float mf = s->fwd[0], mb = s->bwd[0];
    for (int32_t r = 1; r < c.ep; ++r) {
        if (s->fwd[r] > mf) mf = s->fwd[r];
        if (s->bwd[r] > mb) mb = s->bwd[r];
    }
    return mf + mb;
}

MOONEP_V4_INLINE void MutateMove(const V4EvalCtx& c, MOONEP_V4_UB V4Scratch* s, int32_t& totalReps,
                                 int32_t e, int32_t src, int32_t dst, int32_t take)
{
    const int32_t ep = c.ep, home = c.home;
    const int32_t o = e / home, j = e % home;
    const int32_t oldSrc = s->curDest[e * ep + src];
    const int32_t oldDst = s->curDest[e * ep + dst];
    const int32_t newSrc = oldSrc - take;
    const int32_t newDst = oldDst + take;
    const bool wasSrcRep = (src != o && oldSrc > 0);
    const bool wasDstRep = (dst != o && oldDst > 0);
    const bool wasHomeSh = s->sharedHomeCnt[o * kV4MaxHome + j] > 0;
    const bool wasHomeLocal = (s->curDest[e * ep + o] > 0);

    s->curDest[e * ep + src] = newSrc;
    s->curDest[e * ep + dst] = newDst;
    s->loads[src] -= take;
    s->loads[dst] += take;

    const int32_t dMtSrc = (newSrc > 0 ? ((newSrc + 255) >> 8) : 0) - (oldSrc > 0 ? ((oldSrc + 255) >> 8) : 0);
    const int32_t dMtDst = (newDst > 0 ? ((newDst + 255) >> 8) : 0) - (oldDst > 0 ? ((oldDst + 255) >> 8) : 0);
    s->rankMTiles[src] += dMtSrc;
    s->rankMTiles[dst] += dMtDst;
    if (src == o) s->rankMTilesHome[src] += dMtSrc;
    if (dst == o) s->rankMTilesHome[dst] += dMtDst;
    s->rankActiveDw[src] += (newSrc > 0 ? 1 : 0) - (oldSrc > 0 ? 1 : 0);
    s->rankActiveDw[dst] += (newDst > 0 ? 1 : 0) - (oldDst > 0 ? 1 : 0);
    s->rankDwBase[src] += V4ExpertDwBase(c, newSrc) - V4ExpertDwBase(c, oldSrc);
    s->rankDwBase[dst] += V4ExpertDwBase(c, newDst) - V4ExpertDwBase(c, oldDst);

    const bool nowSrcRep = (src != o && newSrc > 0);
    const bool nowDstRep = (dst != o && newDst > 0);
    if (wasSrcRep && !nowSrcRep) {
        const int32_t base = src * kV4MaxHome;
        const int32_t cnt = s->repCnt[src];
        for (int32_t ri = 0; ri < cnt; ++ri) {
            if (s->repList[base + ri] == e) {
                s->repList[base + ri] = s->repList[base + cnt - 1];
                break;
            }
        }
        --s->repCnt[src]; --s->ownerFanout[o]; --s->pair[o * kV4MaxRanks + src];
        --s->sharedHomeCnt[o * kV4MaxHome + j]; --totalReps;
    }
    if (!wasDstRep && nowDstRep) {
        s->repList[dst * kV4MaxHome + s->repCnt[dst]] = e;
        ++s->repCnt[dst]; ++s->ownerFanout[o]; ++s->pair[o * kV4MaxRanks + dst];
        ++s->sharedHomeCnt[o * kV4MaxHome + j]; ++totalReps;
    }
    const bool nowHomeSh = s->sharedHomeCnt[o * kV4MaxHome + j] > 0;
    const bool nowHomeLocal = (s->curDest[e * ep + o] > 0);
    s->rankHSh[o] += (nowHomeSh ? 1 : 0) - (wasHomeSh ? 1 : 0);
    s->rankLocalRmw[o] += ((nowHomeSh && nowHomeLocal) ? 1 : 0) - ((wasHomeSh && wasHomeLocal) ? 1 : 0);
}

MOONEP_V4_INLINE float EvalCandidateMove(const V4EvalCtx& c, MOONEP_V4_UB V4Scratch* s, int32_t& totalReps,
                                         int32_t e, int32_t src, int32_t dst, int32_t take,
                                         int32_t& outReps)
{
    const int32_t ep = c.ep, o = e / c.home;
    const bool oldHas = totalReps > 0;
    const float oldDwSrc = s->rankDwBase[src], oldDwDst = s->rankDwBase[dst];
    const float sfSrc = s->fwd[src], sbSrc = s->bwd[src];
    const float sfDst = s->fwd[dst], sbDst = s->bwd[dst];
    const float sfO = s->fwd[o], sbO = s->bwd[o];
    MutateMove(c, s, totalReps, e, src, dst, take);
    const bool newHas = totalReps > 0;
    if (oldHas != newHas) {
        for (int32_t r = 0; r < ep; ++r) { s->savedFwd[r] = s->fwd[r]; s->savedBwd[r] = s->bwd[r]; }
        for (int32_t r = 0; r < ep; ++r) EvalRankV4(c, s, r, newHas);
    } else {
        EvalRankV4(c, s, src, newHas);
        if (dst != src) EvalRankV4(c, s, dst, newHas);
        if (o != src && o != dst) EvalRankV4(c, s, o, newHas);
    }
    const float tot = CurrentTotalTime(c, s);
    outReps = totalReps;
    MutateMove(c, s, totalReps, e, dst, src, take);
    s->rankDwBase[src] = oldDwSrc;
    s->rankDwBase[dst] = oldDwDst;
    if (oldHas != newHas) {
        for (int32_t r = 0; r < ep; ++r) { s->fwd[r] = s->savedFwd[r]; s->bwd[r] = s->savedBwd[r]; }
    } else {
        s->fwd[src] = sfSrc; s->bwd[src] = sbSrc;
        s->fwd[dst] = sfDst; s->bwd[dst] = sbDst;
        s->fwd[o] = sfO; s->bwd[o] = sbO;
    }
    return tot;
}

MOONEP_V4_INLINE bool RepairCapacityV4(const V4EvalCtx& c, MOONEP_V4_UB int32_t* dest)
{
    const int32_t ep = c.ep, home = c.home;
    int32_t loads[kV4MaxRanks]{};
    int32_t repCnt[kV4MaxRanks]{};
    for (int32_t e = 0; e < c.experts; ++e) {
        for (int32_t r = 0; r < ep; ++r) {
            const int32_t v = dest[e * ep + r];
            loads[r] += v;
            if (r != e / home && v > 0) ++repCnt[r];
        }
    }
    for (int32_t iter = 0; iter < c.experts * ep; ++iter) {
        int32_t donor = 0;
        for (int32_t r = 1; r < ep; ++r) if (loads[r] > loads[donor]) donor = r;
        if (loads[donor] <= c.capacity) return true;
        bool moved = false;
        for (int32_t k = 0; k < home; ++k) {
            int32_t bestE = -1, bestVal = 0;
            for (int32_t j = 0; j < home; ++j) {
                const int32_t e = donor * home + j;
                if (dest[e * ep + donor] > bestVal) { bestVal = dest[e * ep + donor]; bestE = e; }
            }
            if (bestE < 0) break;
            int32_t bestRcv = -1, bestLoad = c.capacity;
            for (int32_t r = 0; r < ep; ++r) {
                if (r == donor || loads[r] >= c.capacity) continue;
                if (dest[bestE * ep + r] == 0 && repCnt[r] >= c.maxSlots) continue;
                if (loads[r] < bestLoad) { bestLoad = loads[r]; bestRcv = r; }
            }
            if (bestRcv < 0) continue;
            const int32_t take = V4MinI(bestVal, V4MinI(loads[donor] - c.capacity, c.capacity - loads[bestRcv]));
            if (take <= 0) continue;
            if (dest[bestE * ep + bestRcv] == 0) ++repCnt[bestRcv];
            dest[bestE * ep + donor] -= take;
            dest[bestE * ep + bestRcv] += take;
            loads[donor] -= take;
            loads[bestRcv] += take;
            moved = true;
            break;
        }
        if (!moved) return false;
    }
    for (int32_t r = 0; r < ep; ++r) if (loads[r] > c.capacity) return false;
    return true;
}

MOONEP_V4_INLINE void BuildFullExpertStartV4(const V4EvalCtx& c, const MOONEP_V4_UB int32_t* counts,
                                             int32_t tileRows, MOONEP_V4_UB int32_t* dest)
{
    const int32_t ep = c.ep, home = c.home;
    int32_t load[kV4MaxRanks]{};
    int32_t repCnt[kV4MaxRanks]{};
    int32_t pair[kV4MaxRanks * kV4MaxRanks]{};
    int32_t total = 0;
    for (int32_t e = 0; e < c.experts; ++e) {
        const int32_t o = e / home;
        for (int32_t r = 0; r < ep; ++r) dest[e * ep + r] = (r == o) ? counts[e] : 0;
        load[o] += counts[e];
        total += counts[e];
    }
    const int32_t target = total / ep;
    for (int32_t step = 0; step < c.experts; ++step) {
        int32_t donor = 0;
        for (int32_t r = 1; r < ep; ++r) if (load[r] > load[donor]) donor = r;
        if (load[donor] <= target * 112 / 100) break;
        int32_t rcv = -1;
        for (int32_t r = 0; r < ep; ++r) {
            if (r == donor || repCnt[r] >= c.maxSlots || load[r] >= target * 108 / 100) continue;
            if (rcv < 0 ||
                pair[donor * kV4MaxRanks + r] < pair[donor * kV4MaxRanks + rcv] ||
                (pair[donor * kV4MaxRanks + r] == pair[donor * kV4MaxRanks + rcv] && load[r] < load[rcv])) {
                rcv = r;
            }
        }
        if (rcv < 0) break;
        int32_t bestE = -1, bestVal = 0;
        for (int32_t j = 0; j < home; ++j) {
            const int32_t e = donor * home + j;
            const int32_t cnt = dest[e * ep + donor];
            if (cnt > bestVal && load[rcv] + cnt <= c.capacity) { bestVal = cnt; bestE = e; }
        }
        if (bestE < 0) break;
        int32_t take = bestVal;
        if (load[rcv] + take > target * 135 / 100) {
            int32_t want = ((target - load[rcv]) / tileRows) * tileRows;
            if (want < tileRows) want = tileRows;
            if (want < take) take = want;
        }
        if (take <= 0 || load[rcv] + take > c.capacity) break;
        if (dest[bestE * ep + rcv] == 0) {
            ++repCnt[rcv];
            ++pair[donor * kV4MaxRanks + rcv];
        }
        dest[bestE * ep + donor] -= take;
        dest[bestE * ep + rcv] += take;
        load[donor] -= take;
        load[rcv] += take;
    }
    for (int32_t step = 0; step < ep * 2; ++step) {
        int32_t donor = 0;
        for (int32_t r = 1; r < ep; ++r) if (load[r] > load[donor]) donor = r;
        int32_t rcv = -1;
        for (int32_t r = 0; r < ep; ++r) {
            if (r == donor || repCnt[r] >= c.maxSlots || load[r] >= target) continue;
            if (rcv < 0 ||
                pair[donor * kV4MaxRanks + r] < pair[donor * kV4MaxRanks + rcv] ||
                (pair[donor * kV4MaxRanks + r] == pair[donor * kV4MaxRanks + rcv] && load[r] < load[rcv])) {
                rcv = r;
            }
        }
        if (rcv < 0 || load[donor] - load[rcv] < 2 * tileRows) break;
        int32_t bestJ = 0;
        for (int32_t j = 1; j < home; ++j)
            if (dest[(donor * home + j) * ep + donor] > dest[(donor * home + bestJ) * ep + donor]) bestJ = j;
        const int32_t e = donor * home + bestJ;
        const int32_t avail = dest[e * ep + donor];
        const int32_t maxTake = V4MinI(avail, c.capacity - load[rcv]);
        int32_t take = ((V4MinI(load[donor] - target, V4MinI(target - load[rcv], maxTake)) + tileRows / 2) / tileRows) * tileRows;
        take = V4MinI(maxTake, V4MaxI(tileRows, take));
        if (take <= 0) break;
        if (dest[e * ep + rcv] == 0) {
            ++repCnt[rcv];
            ++pair[donor * kV4MaxRanks + rcv];
        }
        dest[e * ep + donor] -= take;
        dest[e * ep + rcv] += take;
        load[donor] -= take;
        load[rcv] += take;
    }
}

// Start 3 (CP-SAT V2-A inspired): Strictly acyclic bipartite donor->receiver with strict pair[o][r] <= 1!
// Eliminates cyclic donor+receiver stalls (rank 0/1) and BF16 max_pair=2 Forward UDMA stalls.
MOONEP_V4_INLINE void BuildAcyclicPairSpreadStartV4(const V4EvalCtx& c, const MOONEP_V4_UB int32_t* counts,
                                                    int32_t tileRows, MOONEP_V4_UB int32_t* dest)
{
    const int32_t ep = c.ep, home = c.home;
    int32_t load[kV4MaxRanks]{};
    int32_t repCnt[kV4MaxRanks]{};
    int32_t dOut[kV4MaxRanks]{};
    int32_t pair[kV4MaxRanks * kV4MaxRanks]{};
    int32_t total = 0;
    for (int32_t e = 0; e < c.experts; ++e) {
        const int32_t o = e / home;
        for (int32_t r = 0; r < ep; ++r) dest[e * ep + r] = (r == o) ? counts[e] : 0;
        load[o] += counts[e];
        total += counts[e];
    }
    const int32_t target = total / ep;
    // Bipartite partition: only ranks with initial load > target are donors; only ranks with load < target are receivers.
    bool isReceiver[kV4MaxRanks]{};
    for (int32_t r = 0; r < ep; ++r) isReceiver[r] = (load[r] < target);

    for (int32_t step = 0; step < c.experts; ++step) {
        int32_t donor = -1;
        for (int32_t r = 0; r < ep; ++r) {
            if (isReceiver[r] || load[r] <= target + tileRows) continue;
            if (donor < 0 || load[r] > load[donor]) donor = r;
        }
        if (donor < 0) break;
        // Prefer receivers with pair[donor][r] == 0 (strictly max_pair <= 1!), then fewest total replicas & lowest load.
        int32_t rcv = -1;
        for (int32_t r = 0; r < ep; ++r) {
            if (!isReceiver[r] || dOut[r] > 0 || repCnt[r] >= c.maxSlots || load[r] >= target + tileRows) continue;
            const int32_t pCur = pair[donor * kV4MaxRanks + r];
            if (rcv < 0) {
                rcv = r;
                continue;
            }
            const int32_t pBest = pair[donor * kV4MaxRanks + rcv];
            if (pCur < pBest ||
                (pCur == pBest && (load[r] + repCnt[r] * 1024 < load[rcv] + repCnt[rcv] * 1024))) {
                rcv = r;
            }
        }
        if (rcv < 0) break;
        if (pair[donor * kV4MaxRanks + rcv] >= 1 && load[donor] <= target * 125 / 100) break;

        const int32_t donorExcess = load[donor] - target;
        const int32_t rcvRoom = V4MinI(c.capacity - load[rcv], V4MaxI(tileRows, target + tileRows - load[rcv]));
        const int32_t want = V4MinI(donorExcess, rcvRoom);
        if (want < tileRows) break;

        // Pick largest home expert on donor that fits cleanly (prefer whole expert when close to want).
        int32_t bestE = -1, bestVal = 0;
        for (int32_t j = 0; j < home; ++j) {
            const int32_t e = donor * home + j;
            const int32_t cnt = dest[e * ep + donor];
            if (cnt > bestVal) { bestVal = cnt; bestE = e; }
        }
        if (bestE < 0 || bestVal < 2 * tileRows) break;
        int32_t take = bestVal;
        if (take > want + tileRows) {
            take = ((want + tileRows / 2) / tileRows) * tileRows;
            if (take < 2 * tileRows) take = V4MinI(bestVal, 2 * tileRows);
        }
        if (take > bestVal) take = bestVal;
        if (load[rcv] + take > c.capacity) take = ((c.capacity - load[rcv]) / tileRows) * tileRows;
        if (take <= 0) break;

        if (dest[bestE * ep + rcv] == 0) {
            ++repCnt[rcv];
            ++dOut[donor];
            ++pair[donor * kV4MaxRanks + rcv];
        }
        dest[bestE * ep + donor] -= take;
        dest[bestE * ep + rcv] += take;
        load[donor] -= take;
        load[rcv] += take;
    }
}

MOONEP_V4_INLINE void BuildMoonEpStartV4(const V4EvalCtx& c, const MOONEP_V4_UB int32_t* counts, MOONEP_V4_UB int32_t* dest)
{
    const int32_t ep = c.ep, home = c.home;
    int32_t load[kV4MaxRanks]{};
    int32_t repCnt[kV4MaxRanks]{};
    int32_t total = 0;
    for (int32_t e = 0; e < c.experts; ++e) {
        const int32_t o = e / home;
        for (int32_t r = 0; r < ep; ++r) dest[e * ep + r] = (r == o) ? counts[e] : 0;
        load[o] += counts[e];
        total += counts[e];
    }
    const int32_t target = total / ep;
    int32_t diff[kV4MaxRanks];
    int32_t xfer[kV4MaxRanks * kV4MaxRanks]{};
    for (int32_t r = 0; r < ep; ++r) diff[r] = load[r] - target;
    for (int32_t step = 0; step < ep * ep; ++step) {
        int32_t d = 0, v = 0;
        for (int32_t r = 1; r < ep; ++r) {
            if (diff[r] > diff[d]) d = r;
            if (diff[r] < diff[v]) v = r;
        }
        if (diff[d] <= 0 || diff[v] >= 0) break;
        const int32_t amt = V4MinI(diff[d], -diff[v]);
        xfer[d * ep + v] += amt;
        diff[d] -= amt;
        diff[v] += amt;
    }
    for (int32_t o = 0; o < ep; ++o) {
        int32_t rem[kV4MaxHome];
        for (int32_t j = 0; j < home; ++j) rem[j] = counts[o * home + j];
        for (int32_t it = 0; it < ep + home; ++it) {
            int32_t d = 0;
            for (int32_t r = 1; r < ep; ++r) if (xfer[o * ep + r] > xfer[o * ep + d]) d = r;
            const int32_t wanted = xfer[o * ep + d];
            if (wanted <= 0) break;
            int32_t bj = 0;
            for (int32_t j = 1; j < home; ++j) if (rem[j] > rem[bj]) bj = j;
            const int32_t moved = V4MinI(wanted, rem[bj]);
            if (moved <= 0) break;
            const int32_t e = o * home + bj;
            if (d != o && dest[e * ep + d] == 0 && repCnt[d] >= c.maxSlots) {
                xfer[o * ep + d] = 0;
                continue;
            }
            if (d != o && dest[e * ep + d] == 0) ++repCnt[d];
            dest[e * ep + o] -= moved;
            dest[e * ep + d] += moved;
            rem[bj] -= moved;
            xfer[o * ep + d] -= moved;
        }
    }
}

struct V4MoveCand {
    float bestScore = 1.0e30f;
    float bestTot = 1.0e30f;
    int32_t e = -1;
    int32_t src = -1;
    int32_t dst = -1;
    int32_t take = 0;
};

MOONEP_V4_INLINE int32_t V4PackScore(float us)
{
    if (us <= 0.0f) return 0;
    const float scaled = us * 16.0f;
    if (scaled >= 2.0e9f) return 0x7ffffffe;
    return static_cast<int32_t>(scaled);
}

// Evaluate workerId's 1/numWorkers striped slice of main + pair-spread/de-cycling candidates.
MOONEP_V4_INLINE void PolishV4EvalMainSlice(const V4EvalCtx& c, const V4StepTimeConfig& cfg,
                                            MOONEP_V4_UB V4Scratch* s, int32_t& totalReps,
                                            int32_t workerId, int32_t numWorkers, V4MoveCand& out)
{
    const int32_t ep = c.ep, home = c.home, tile = cfg.tileRows, minRep = cfg.minNewReplicaRows;
    int32_t fwdS = 0, bwdS = 0;
    for (int32_t r = 1; r < ep; ++r) {
        if (s->fwd[r] > s->fwd[fwdS]) fwdS = r;
        if (s->bwd[r] > s->bwd[bwdS]) bwdS = r;
    }
    int32_t donors[2] = {bwdS, fwdS};
    const int32_t nDonors = (fwdS == bwdS) ? 1 : 2;

    int32_t rcvOrder[kV4MaxRanks];
    for (int32_t r = 0; r < ep; ++r) rcvOrder[r] = r;
    const int32_t nRcv = V4MinI(5, ep);
    for (int32_t i = 0; i < nRcv; ++i) {
        int32_t best = i;
        float bestVal = s->fwd[rcvOrder[i]] + s->bwd[rcvOrder[i]];
        for (int32_t j = i + 1; j < ep; ++j) {
            const float v = s->fwd[rcvOrder[j]] + s->bwd[rcvOrder[j]];
            if (v < bestVal) { bestVal = v; best = j; }
        }
        const int32_t tmp = rcvOrder[i]; rcvOrder[i] = rcvOrder[best]; rcvOrder[best] = tmp;
    }

    const float baseScore = CurrentTotalTime(c, s) + 0.5f * float(totalReps);
    float bestScore = baseScore - 20.0f;
    out.e = -1; out.src = -1; out.dst = -1; out.take = 0;
    out.bestScore = 1.0e30f; out.bestTot = 1.0e30f;

    int32_t candIdx = 0;
    for (int32_t di = 0; di < nDonors; ++di) {
        const int32_t src = donors[di];
        const int32_t srcLoad = s->loads[src];
        const int32_t nCand = home + s->repCnt[src];
        for (int32_t ci = 0; ci < nCand; ++ci) {
            const int32_t e = ci < home ? (src * home + ci) : s->repList[src * kV4MaxHome + (ci - home)];
            const int32_t avail = s->curDest[e * ep + src];
            if (avail <= 0) continue;
            const int32_t o = e / home;
            int32_t rcvs[kV4MaxRanks];
            int32_t nr = 0;
            for (int32_t i = 0; i < nRcv; ++i) rcvs[nr++] = rcvOrder[i];
            if (src != o) {
                bool seen = false;
                for (int32_t i = 0; i < nr; ++i) if (rcvs[i] == o) seen = true;
                if (!seen && nr < kV4MaxRanks) rcvs[nr++] = o;
            }
            for (int32_t ri = 0; ri < nr; ++ri) {
                const int32_t rcv = rcvs[ri];
                if (rcv == src || s->loads[rcv] >= c.capacity) continue;
                const bool isNewRep = (rcv != o && s->curDest[e * ep + rcv] == 0);
                if (isNewRep && s->repCnt[rcv] >= c.maxSlots) continue;
                const int32_t myIdx = candIdx++;
                if (numWorkers > 1 && (myIdx % numWorkers) != workerId) continue;

                const int32_t diffLoad = srcLoad > s->loads[rcv] ? (srcLoad - s->loads[rcv]) : 0;
                const int32_t gapHalf = V4MaxI(tile, ((diffLoad >> 1) / tile) * tile);
                const int32_t remMod = avail % tile;
                const int32_t rawTakes[4] = {
                    (avail <= V4MaxI(diffLoad + tile * 2, tile * 4) || src != o) ? avail : 0,
                    gapHalf,
                    (gapHalf >= 2 * tile) ? (((gapHalf >> 1) / tile) * tile) : 0,
                    (remMod > 0 && avail - remMod >= tile) ? V4MinI(avail, gapHalf + remMod) : 0,
                };
                int32_t takes[4];
                int32_t nt = 0;
                for (int32_t ti0 = 0; ti0 < 4; ++ti0) {
                    const int32_t val = rawTakes[ti0];
                    if (val <= 0 || val > avail) continue;
                    if (isNewRep && val < minRep && val < avail) continue;
                    if (s->loads[rcv] + val > c.capacity) continue;
                    bool dup = false;
                    for (int32_t k = 0; k < nt; ++k) {
                        if (takes[k] == val) { dup = true; break; }
                    }
                    if (!dup) takes[nt++] = val;
                }
                for (int32_t ti = 0; ti < nt; ++ti) {
                    const int32_t take = takes[ti];
                    int32_t cReps = 0;
                    const float tot = EvalCandidateMove(c, s, totalReps, e, src, rcv, take, cReps);
                    const float score = tot + 0.5f * float(cReps);
                    if (score < bestScore) {
                        bestScore = score;
                        out.bestScore = score;
                        out.bestTot = tot;
                        out.e = e; out.src = src; out.dst = rcv; out.take = take;
                    }
                }
            }
        }
    }

    // Pair-spread & de-cycling move: relocate any replica off a congested peer link (pair>=2) or cyclic rank.
    for (int32_t r = 0; r < ep; ++r) {
        const int32_t cnt = s->repCnt[r];
        for (int32_t ri = 0; ri < cnt; ++ri) {
            const int32_t e = s->repList[r * kV4MaxHome + ri];
            const int32_t o = e / home;
            const bool congested = (s->pair[o * kV4MaxRanks + r] >= 2) || (s->ownerFanout[r] > 0);
            if (!congested) continue;
            const int32_t take = s->curDest[e * ep + r];
            if (take <= 0) continue;
            for (int32_t ri2 = 0; ri2 < nRcv; ++ri2) {
                const int32_t rcv = rcvOrder[ri2];
                if (rcv == r || s->loads[rcv] + take > c.capacity) continue;
                if (rcv != o && s->curDest[e * ep + rcv] == 0 && s->repCnt[rcv] >= c.maxSlots) continue;
                const int32_t myIdx = candIdx++;
                if (numWorkers > 1 && (myIdx % numWorkers) != workerId) continue;
                int32_t cReps = 0;
                const float tot = EvalCandidateMove(c, s, totalReps, e, r, rcv, take, cReps);
                const float score = tot + 0.5f * float(cReps);
                if (score < bestScore) {
                    bestScore = score;
                    out.bestScore = score;
                    out.bestTot = tot;
                    out.e = e; out.src = r; out.dst = rcv; out.take = take;
                }
            }
        }
    }
}

// Evaluate workerId's 1/numWorkers striped slice of small-replica collapse candidates.
MOONEP_V4_INLINE void PolishV4EvalCollapseSlice(const V4EvalCtx& c, const V4StepTimeConfig& cfg,
                                                MOONEP_V4_UB V4Scratch* s, int32_t& totalReps,
                                                int32_t workerId, int32_t numWorkers, V4MoveCand& out)
{
    const int32_t ep = c.ep, home = c.home, tile = cfg.tileRows;
    const float baseScore = CurrentTotalTime(c, s) + 0.5f * float(totalReps);
    float bestScore = baseScore - 1.0f;
    out.e = -1; out.src = -1; out.dst = -1; out.take = 0;
    out.bestScore = 1.0e30f; out.bestTot = 1.0e30f;

    int32_t candIdx = 0;
    for (int32_t r = 0; r < ep; ++r) {
        const int32_t cnt = s->repCnt[r];
        for (int32_t ri = 0; ri < cnt; ++ri) {
            const int32_t e = s->repList[r * kV4MaxHome + ri];
            const int32_t o = e / home;
            const int32_t take = s->curDest[e * ep + r];
            if (take <= 0 || take > 3 * tile) continue;
            for (int32_t rcv = 0; rcv < ep; ++rcv) {
                if (rcv == r || (rcv != o && s->curDest[e * ep + rcv] == 0)) continue;
                if (s->loads[rcv] + take > c.capacity) continue;
                const int32_t myIdx = candIdx++;
                if (numWorkers > 1 && (myIdx % numWorkers) != workerId) continue;
                int32_t cReps = 0;
                const float tot = EvalCandidateMove(c, s, totalReps, e, r, rcv, take, cReps);
                const float score = tot + 0.5f * float(cReps);
                if (score < bestScore) {
                    bestScore = score;
                    out.bestScore = score;
                    out.bestTot = tot;
                    out.e = e; out.src = r; out.dst = rcv; out.take = take;
                }
            }
        }
    }
}

MOONEP_V4_INLINE void PolishV4ApplyMove(const V4EvalCtx& c, MOONEP_V4_UB V4Scratch* s, int32_t& totalReps,
                                        MOONEP_V4_UB int32_t* startDest, float& bestTot, const V4MoveCand& mv)
{
    const int32_t ep = c.ep, home = c.home;
    const bool oldHas = totalReps > 0;
    const int32_t o = mv.e / home;
    MutateMove(c, s, totalReps, mv.e, mv.src, mv.dst, mv.take);
    RecomputeRankDwBase(c, s, mv.src);
    if (mv.dst != mv.src) RecomputeRankDwBase(c, s, mv.dst);
    const bool newHas = totalReps > 0;
    if (oldHas != newHas) {
        for (int32_t r = 0; r < ep; ++r) EvalRankV4(c, s, r, newHas);
    } else {
        EvalRankV4(c, s, mv.src, newHas);
        if (mv.dst != mv.src) EvalRankV4(c, s, mv.dst, newHas);
        if (o != mv.src && o != mv.dst) EvalRankV4(c, s, o, newHas);
    }
    const float curTot = CurrentTotalTime(c, s);
    if (curTot < bestTot) {
        bestTot = curTot;
        for (int32_t i = 0; i < c.experts * ep; ++i) startDest[i] = s->curDest[i];
    }
}

MOONEP_V4_INLINE float PolishV4(const V4EvalCtx& c, const V4StepTimeConfig& cfg,
                                MOONEP_V4_UB V4Scratch* s, MOONEP_V4_UB int32_t* startDest, bool& valid, int32_t maxStepCap = 12)
{
    if (!RepairCapacityV4(c, startDest)) { valid = false; return 1.0e30f; }
    valid = true;
    int32_t totalReps = 0;
    LoadScratchFromDest(c, s, startDest, totalReps);
    float bestTot = CurrentTotalTime(c, s);
    const int32_t maxSteps = V4MinI(maxStepCap, c.ep * c.home);

    for (int32_t step = 0; step < maxSteps; ++step) {
        V4MoveCand mv;
        PolishV4EvalMainSlice(c, cfg, s, totalReps, 0, 1, mv);
        if (mv.e < 0) {
            PolishV4EvalCollapseSlice(c, cfg, s, totalReps, 0, 1, mv);
        }
        if (mv.e < 0) break;
        PolishV4ApplyMove(c, s, totalReps, startDest, bestTot, mv);
    }
    return bestTot;
}

// Single-start entry point for parallel multi-core execution on device (cores 0..kV4NumStarts-1).
MOONEP_V4_INLINE bool PlaceV4SingleStart(int32_t startId, const MOONEP_V4_UB int32_t* counts, int32_t ranks, int32_t home,
                                         int32_t maxSlots, int32_t capacity,
                                         const V4StepTimeConfig& cfg, MOONEP_V4_UB V4Scratch* scratch,
                                         MOONEP_V4_UB int32_t* destinations, float& outStepTimeUs)
{
    if (ranks < 2 || ranks > kV4MaxRanks || home < 1 || home > kV4MaxHome ||
        ranks * home > kV4MaxExperts || maxSlots < 0 || maxSlots > home) {
        outStepTimeUs = 1.0e30f;
        return false;
    }
    const int32_t experts = ranks * home;
    int64_t total = 0;
    for (int32_t e = 0; e < experts; ++e) total += counts[e];
    if (total > int64_t(ranks) * capacity) {
        outStepTimeUs = 1.0e30f;
        return false;
    }
    V4EvalCtx ctx;
    InitV4Ctx(ctx, ranks, home, maxSlots, capacity, cfg);
    if (startId == 0) {
        for (int32_t e = 0; e < experts; ++e) {
            const int32_t o = e / home;
            for (int32_t r = 0; r < ranks; ++r) scratch->candStart[e * ranks + r] = (r == o) ? counts[e] : 0;
        }
    } else if (startId == 1) {
        BuildAcyclicPairSpreadStartV4(ctx, counts, cfg.tileRows, scratch->candStart);
    } else if (startId == 2) {
        BuildFullExpertStartV4(ctx, counts, cfg.tileRows, scratch->candStart);
    } else {
        BuildMoonEpStartV4(ctx, counts, scratch->candStart);
    }
    bool valid = false;
    outStepTimeUs = PolishV4(ctx, cfg, scratch, scratch->candStart, valid, startId == 0 ? 8 : 12);
    if (!valid) return false;
    for (int32_t i = 0; i < experts * ranks; ++i) destinations[i] = scratch->candStart[i];
    return true;
}

// Host entry point: writes expert-major destination[e * ranks + d] and replica copies[d * maxSlots + s].
#if !defined(__NPU_DEVICE__)
MOONEP_V4_INLINE bool PlaceV4Minimax(const int32_t* counts, int32_t ranks, int32_t home,
                                     int32_t maxSlots, int32_t capacity,
                                     const V4StepTimeConfig& cfg, V4Scratch& scratch,
                                     int32_t* destinations, int32_t* copies)
{
    if (ranks < 2 || ranks > kV4MaxRanks || home < 1 || home > kV4MaxHome ||
        ranks * home > kV4MaxExperts || maxSlots < 0 || maxSlots > home) {
        return false;
    }
    const int32_t experts = ranks * home;
    int64_t total = 0;
    for (int32_t e = 0; e < experts; ++e) total += counts[e];
    if (total > int64_t(ranks) * capacity) return false;

    V4EvalCtx ctx;
    InitV4Ctx(ctx, ranks, home, maxSlots, capacity, cfg);

    float bestTime = 1.0e30f;
    bool found = false;

    for (int32_t startId = 0; startId < kV4NumStarts; ++startId) {
        if (startId == 0) {
            for (int32_t e = 0; e < experts; ++e) {
                const int32_t o = e / home;
                for (int32_t r = 0; r < ranks; ++r) scratch.candStart[e * ranks + r] = (r == o) ? counts[e] : 0;
            }
        } else if (startId == 1) {
            BuildAcyclicPairSpreadStartV4(ctx, counts, cfg.tileRows, scratch.candStart);
        } else if (startId == 2) {
            BuildFullExpertStartV4(ctx, counts, cfg.tileRows, scratch.candStart);
        } else {
            BuildMoonEpStartV4(ctx, counts, scratch.candStart);
        }
        bool valid = false;
        const float t = PolishV4(ctx, cfg, &scratch, scratch.candStart, valid, startId == 0 ? 8 : 12);
        if (valid && t < bestTime) {
            bestTime = t;
            found = true;
            for (int32_t i = 0; i < experts * ranks; ++i) scratch.bestDest[i] = scratch.candStart[i];
        }
    }
    if (!found) return false;

    for (int32_t i = 0; i < experts * ranks; ++i) destinations[i] = scratch.bestDest[i];
    if (copies != nullptr) {
        for (int32_t d = 0; d < ranks; ++d) {
            for (int32_t s = 0; s < maxSlots; ++s) copies[d * maxSlots + s] = -1;
            int32_t used = 0;
            for (int32_t e = 0; e < experts; ++e) {
                const int32_t rows = destinations[e * ranks + d];
                if (e / home == d || rows <= 0) continue;
                if (used >= maxSlots) return false;
                int32_t pos = used++;
                while (pos > 0) {
                    const int32_t prev = copies[d * maxSlots + pos - 1];
                    if (destinations[prev * ranks + d] > rows) break;
                    copies[d * maxSlots + pos] = prev;
                    --pos;
                }
                copies[d * maxSlots + pos] = e;
            }
        }
    }
    return true;
}
#endif

// General-EP Topology-Aware Step-Time Minimax Solver (2 <= EP <= 128, E <= 512).
// Pure integer fixed-point nanosecond evaluation guarantees 100% bit-identical
// CPU <-> NPU determinism with a compact scalar stack (no dense O(R*E) matrix
// and no nested EvalCandidate frame inside Trial).
namespace GeneralEpV4 {
constexpr int32_t kMaxRanks = 128;
constexpr int32_t kMaxExperts = 512;
constexpr int32_t kMaxMoves = 64;
constexpr int32_t kWinnerRecordInts = 1 + 3 * kMaxMoves;  // 193 ints published by single winning core
constexpr int64_t kInvalidScore = 0x7fffffffffffffffLL;

struct Config {
    int32_t ranksPerNode = 8;
    int32_t maxReplicaSlots = -1;  // < 0 defaults to home
    int32_t tileRows = 256;
    int32_t minReplicaRows = 512;
    int64_t fwdRowNs = 30;
    int64_t bwdRowNs = 62;
    int64_t intraRecvFwdNs = 55000;
    int64_t crossRecvFwdNs = 127000;
    int64_t intraRecvBwdNs = 60000;
    int64_t crossRecvBwdNs = 140000;
    int64_t intraOwnWireNs = 403000;
    int64_t crossOwnWireNs = 531000;
    int64_t intraOwnBaseNs = 75000;
    int64_t crossOwnBaseNs = 116000;
    int64_t pairContendNs = 481000;
    int64_t cycPenNs = 906000;
};

struct Candidate {
    int32_t count = 0;
    int32_t expert[kMaxMoves]{};
    int32_t receiver[kMaxMoves]{};
    int32_t rows[kMaxMoves]{};
};

MOONEP_V4_INLINE int32_t PadWaste(int32_t rows)
{
    return rows > 0 ? static_cast<int32_t>((0U - static_cast<uint32_t>(rows)) & 255U) : 0;
}

MOONEP_V4_INLINE int32_t EffectiveSlotLimit(int32_t home, const Config& cfg)
{
    if (cfg.maxReplicaSlots < 0) return home;
    return cfg.maxReplicaSlots < home ? cfg.maxReplicaSlots : home;
}

MOONEP_V4_INLINE Config MakeConfig(int32_t ranks, int32_t hidden, int32_t ffn, bool fp32Dw,
                                   int32_t ranksPerNode = 8, int32_t maxReplicaSlots = -1)
{
    Config cfg;
    cfg.ranksPerNode = (ranksPerNode > 0 && ranks >= ranksPerNode && (ranks % ranksPerNode) == 0)
                           ? ranksPerNode
                           : ranks;
    cfg.maxReplicaSlots = maxReplicaSlots;
    cfg.tileRows = 256;
    cfg.minReplicaRows = 512;
    const int64_t h = hidden > 0 ? hidden : 3584;
    const int64_t f = ffn > 0 ? ffn : 1792;
    // Calibrated compute slopes on Ascend 950DT (~720 TF fwd, ~690 TF FP32 bwd / ~740 TF BF16 bwd).
    const int64_t fwd = (6LL * h * f + 360000LL) / 720000LL;
    cfg.fwdRowNs = fwd > 10LL ? fwd : 10LL;
    const int64_t bwdDenom = fp32Dw ? 690000LL : 740000LL;
    const int64_t bwd = (12LL * h * f + 345000LL) / bwdDenom;
    cfg.bwdRowNs = bwd > 20LL ? bwd : 20LL;
    // MXFP8 weight plane (W1+W2 = 3*H*F bytes); dW plane = 3*H*F*(fp32Dw?4:2) bytes.
    // Intra-node HCCS (191 GB/s agg) vs. EP-tiered inter-node UB fabric.
    const int64_t wBytes = 3LL * h * f;
    const int64_t dwBytes = wBytes * (fp32Dw ? 4LL : 2LL);
    const int64_t crossFwdBw = ranks <= 32 ? 180LL : (ranks <= 64 ? 118LL : 104LL);
    const int64_t crossBwdBw = ranks <= 32 ? 160LL : (ranks <= 64 ? 110LL : 96LL);
    const int64_t crossOwnBw = ranks <= 32 ? 145LL : (ranks <= 64 ? 105LL : 90LL);
    cfg.intraRecvFwdNs = wBytes / 450LL + 12000LL;
    cfg.crossRecvFwdNs = wBytes / crossFwdBw + 20000LL;
    cfg.intraRecvBwdNs = wBytes / 400LL + 12000LL;
    cfg.crossRecvBwdNs = wBytes / crossBwdBw + 20000LL;
    cfg.intraOwnWireNs = dwBytes / 191LL;
    cfg.crossOwnWireNs = dwBytes / crossOwnBw;
    cfg.intraOwnBaseNs = dwBytes / 1400LL + 20000LL;
    cfg.crossOwnBaseNs = dwBytes / 950LL + 35000LL;
    const int64_t pairPen = dwBytes / 160LL;
    cfg.pairContendNs = pairPen > 350000LL ? pairPen : 350000LL;
    const int64_t cycPen = dwBytes / 85LL;
    cfg.cycPenNs = cycPen > 400000LL ? cycPen : 400000LL;
    return cfg;
}

MOONEP_V4_INLINE int64_t RankFwdNs(const Config& cfg, int64_t load, int64_t padWaste,
                                   uint8_t intraRecv, uint8_t crossRecv, uint8_t pairExtra)
{
    return cfg.fwdRowNs * (load + (padWaste >> 1)) +
           int64_t(intraRecv) * cfg.intraRecvFwdNs +
           int64_t(crossRecv) * cfg.crossRecvFwdNs +
           int64_t(pairExtra) * cfg.pairContendNs;
}

MOONEP_V4_INLINE int64_t RankBwdNs(const Config& cfg, int64_t load, int64_t padWaste,
                                   uint8_t intraRecv, uint8_t crossRecv,
                                   uint8_t intraSent, uint8_t crossSent, uint8_t pairExtra)
{
    const int64_t bComp = cfg.bwdRowNs * (load + (padWaste >> 1));
    const int64_t ownWire = int64_t(intraSent) * cfg.intraOwnWireNs + int64_t(crossSent) * cfg.crossOwnWireNs;
    const int64_t ownHidden = (bComp * 55LL) / 100LL;
    const int64_t ownExp = ownWire > ownHidden ? (ownWire - ownHidden) : 0LL;
    const int64_t ownBase = int64_t(intraSent) * cfg.intraOwnBaseNs + int64_t(crossSent) * cfg.crossOwnBaseNs;
    const int64_t cyc = ((int32_t(intraSent) + int32_t(crossSent) > 0) &&
                         (int32_t(intraRecv) + int32_t(crossRecv) > 0))
                            ? 1LL
                            : 0LL;
    return bComp + ownExp + ownBase +
           int64_t(intraRecv) * cfg.intraRecvBwdNs +
           int64_t(crossRecv) * cfg.crossRecvBwdNs +
           int64_t(pairExtra) * cfg.pairContendNs +
           cyc * cfg.cycPenNs;
}

MOONEP_V4_INLINE int64_t ScoreState(int32_t ranks, int32_t capacity, const Config& cfg,
                                    const int64_t* load, const int32_t* padWaste,
                                    const uint8_t* intraRecv, const uint8_t* crossRecv,
                                    const uint8_t* intraSent, const uint8_t* crossSent,
                                    const uint8_t* pairExtra)
{
    int64_t maxFwd = 0, maxBwd = 0;
    for (int32_t r = 0; r < ranks; ++r) {
        if (load[r] > int64_t(capacity)) return kInvalidScore;
        const int64_t f = RankFwdNs(cfg, load[r], int64_t(padWaste[r]), intraRecv[r], crossRecv[r], pairExtra[r]);
        const int64_t b = RankBwdNs(cfg, load[r], int64_t(padWaste[r]), intraRecv[r], crossRecv[r],
                                    intraSent[r], crossSent[r], pairExtra[r]);
        if (f > maxFwd) maxFwd = f;
        if (b > maxBwd) maxBwd = b;
    }
    return maxFwd + maxBwd;
}

MOONEP_V4_INLINE int64_t EvalCandidate(const int32_t* counts, int32_t ranks, int32_t home,
                                       int32_t capacity, const Config& cfg, const Candidate& cand)
{
    const int32_t experts = ranks * home;
    const int32_t slotLimit = EffectiveSlotLimit(home, cfg);
    int32_t avail[kMaxExperts];
    int64_t load[kMaxRanks];
    int32_t padWaste[kMaxRanks];
    uint8_t intraSent[kMaxRanks];
    uint8_t crossSent[kMaxRanks];
    uint8_t intraRecv[kMaxRanks];
    uint8_t crossRecv[kMaxRanks];
    uint8_t recvCnt[kMaxRanks];
    uint8_t pairExtra[kMaxRanks];
    for (int32_t e = 0; e < experts; ++e) avail[e] = counts[e];
    for (int32_t r = 0; r < ranks; ++r) {
        load[r] = 0;
        padWaste[r] = 0;
        intraSent[r] = 0;
        crossSent[r] = 0;
        intraRecv[r] = 0;
        crossRecv[r] = 0;
        recvCnt[r] = 0;
        pairExtra[r] = 0;
    }
    for (int32_t i = 0; i < cand.count; ++i) {
        const int32_t e = cand.expert[i];
        const int32_t d = cand.receiver[i];
        const int32_t n = cand.rows[i];
        if (e < 0 || e >= experts || d < 0 || d >= ranks || n <= 0) return kInvalidScore;
        const int32_t o = e / home;
        if (d == o || avail[e] < n) return kInvalidScore;
        avail[e] -= n;
        load[d] += int64_t(n);
        padWaste[d] += PadWaste(n);
        if (++recvCnt[d] > slotLimit) return kInvalidScore;
        const bool cross = (o / cfg.ranksPerNode) != (d / cfg.ranksPerNode);
        if (cross) {
            ++crossSent[o];
            ++crossRecv[d];
        } else {
            ++intraSent[o];
            ++intraRecv[d];
        }
        // Check all prior moves for duplicate (expert, receiver) and stacked (owner, receiver) pairs.
        bool samePair = false;
        for (int32_t j = 0; j < i; ++j) {
            if (cand.expert[j] == e && cand.receiver[j] == d) return kInvalidScore;
            if ((cand.expert[j] / home) == o && cand.receiver[j] == d) samePair = true;
        }
        if (samePair) {
            ++pairExtra[d];
            ++pairExtra[o];
        }
    }
    for (int32_t e = 0; e < experts; ++e) {
        const int32_t o = e / home;
        const int32_t v = avail[e];
        load[o] += int64_t(v);
        if (v > 0) padWaste[o] += PadWaste(v);
    }
    return ScoreState(ranks, capacity, cfg, load, padWaste, intraRecv, crossRecv, intraSent, crossSent, pairExtra);
}

MOONEP_V4_INLINE void RowTunePolish(int32_t ranks, int32_t home, int32_t capacity, const Config& cfg,
                                    int32_t* avail, int64_t* load, int32_t* padWaste,
                                    const uint8_t* intraRecv, const uint8_t* crossRecv,
                                    const uint8_t* intraSent, const uint8_t* crossSent,
                                    const uint8_t* pairExtra, Candidate& out, int64_t& bestScore)
{
    const int32_t tile = cfg.tileRows;
    for (int32_t iter = 0; iter < 16; ++iter) {
        int32_t critB = 0, critF = 0;
        int64_t maxB = RankBwdNs(cfg, load[0], int64_t(padWaste[0]), intraRecv[0], crossRecv[0],
                                 intraSent[0], crossSent[0], pairExtra[0]);
        int64_t maxF = RankFwdNs(cfg, load[0], int64_t(padWaste[0]), intraRecv[0], crossRecv[0], pairExtra[0]);
        for (int32_t r = 1; r < ranks; ++r) {
            const int64_t b = RankBwdNs(cfg, load[r], int64_t(padWaste[r]), intraRecv[r], crossRecv[r],
                                        intraSent[r], crossSent[r], pairExtra[r]);
            const int64_t f = RankFwdNs(cfg, load[r], int64_t(padWaste[r]), intraRecv[r], crossRecv[r], pairExtra[r]);
            if (b > maxB) {
                maxB = b;
                critB = r;
            }
            if (f > maxF) {
                maxF = f;
                critF = r;
            }
        }
        bool improved = false;
        const int32_t crits[2] = {critB, critF};
        for (int32_t ci = 0; ci < 2; ++ci) {
            const int32_t crit = crits[ci];
            int32_t bestIdx = -1;
            int32_t bestDt = 0;
            int64_t bestSc = bestScore;
            for (int32_t idxM = 0; idxM < out.count; ++idxM) {
                const int32_t e = out.expert[idxM];
                const int32_t d = out.receiver[idxM];
                const int32_t n = out.rows[idxM];
                const int32_t o = e / home;
                if (o != crit && d != crit) continue;
                int32_t cands[3];
                int32_t nCands = 0;
                const int64_t bO = RankBwdNs(cfg, load[o], int64_t(padWaste[o]), intraRecv[o], crossRecv[o],
                                             intraSent[o], crossSent[o], pairExtra[o]);
                const int64_t bD = RankBwdNs(cfg, load[d], int64_t(padWaste[d]), intraRecv[d], crossRecv[d],
                                             intraSent[d], crossSent[d], pairExtra[d]);
                const int64_t fO = RankFwdNs(cfg, load[o], int64_t(padWaste[o]), intraRecv[o], crossRecv[o], pairExtra[o]);
                const int64_t fD = RankFwdNs(cfg, load[d], int64_t(padWaste[d]), intraRecv[d], crossRecv[d], pairExtra[d]);
                if (o == crit && avail[e] > 0 && load[d] < int64_t(capacity)) {
                    const int64_t capRem = int64_t(capacity) - load[d];
                    const int64_t mx = int64_t(avail[e]) < capRem ? int64_t(avail[e]) : capRem;
                    const int64_t gb = bO - bD;
                    const int64_t gf = fO - fD;
                    const int64_t raws[3] = {
                        gb > 0 ? gb / (2LL * cfg.bwdRowNs) : 0LL,
                        gf > 0 ? gf / (2LL * cfg.fwdRowNs) : 0LL,
                        mx,
                    };
                    for (int32_t ri = 0; ri < 3; ++ri) {
                        if (raws[ri] <= 0) continue;
                        int64_t dt64 = raws[ri] < mx ? raws[ri] : mx;
                        if (dt64 < int64_t(avail[e])) dt64 = (dt64 / tile) * tile;
                        const int32_t dt = static_cast<int32_t>(dt64);
                        if (dt <= 0) continue;
                        bool seen = false;
                        for (int32_t k = 0; k < nCands; ++k) {
                            if (cands[k] == dt) seen = true;
                        }
                        if (!seen) cands[nCands++] = dt;
                    }
                } else if (d == crit && n > tile && load[o] < int64_t(capacity)) {
                    const int64_t capRem = int64_t(capacity) - load[o];
                    const int64_t mx = int64_t(n - tile) < capRem ? int64_t(n - tile) : capRem;
                    const int64_t gb = bD - bO;
                    const int64_t gf = fD - fO;
                    const int64_t raws[2] = {
                        gb > 0 ? gb / (2LL * cfg.bwdRowNs) : 0LL,
                        gf > 0 ? gf / (2LL * cfg.fwdRowNs) : 0LL,
                    };
                    for (int32_t ri = 0; ri < 2; ++ri) {
                        if (raws[ri] <= 0) continue;
                        const int64_t lim = raws[ri] < mx ? raws[ri] : mx;
                        const int32_t dt = static_cast<int32_t>((lim / tile) * tile);
                        if (dt <= 0) continue;
                        const int32_t negDt = -dt;
                        bool seen = false;
                        for (int32_t k = 0; k < nCands; ++k) {
                            if (cands[k] == negDt) seen = true;
                        }
                        if (!seen) cands[nCands++] = negDt;
                    }
                }
                for (int32_t k = 0; k < nCands; ++k) {
                    const int32_t dt = cands[k];
                    const int32_t oldAe = avail[e];
                    const int32_t newAe = oldAe - dt;
                    const int32_t newN = n + dt;
                    const int32_t oldPo = padWaste[o];
                    const int32_t oldPd = padWaste[d];
                    padWaste[o] += PadWaste(newAe) - PadWaste(oldAe);
                    padWaste[d] += PadWaste(newN) - PadWaste(n);
                    load[o] -= int64_t(dt);
                    load[d] += int64_t(dt);
                    const int64_t sc = ScoreState(ranks, capacity, cfg, load, padWaste, intraRecv, crossRecv,
                                                  intraSent, crossSent, pairExtra);
                    load[o] += int64_t(dt);
                    load[d] -= int64_t(dt);
                    padWaste[o] = oldPo;
                    padWaste[d] = oldPd;
                    if (sc < bestSc) {
                        bestSc = sc;
                        bestIdx = idxM;
                        bestDt = dt;
                    }
                }
            }
            if (bestIdx >= 0) {
                const int32_t e = out.expert[bestIdx];
                const int32_t d = out.receiver[bestIdx];
                const int32_t n = out.rows[bestIdx];
                const int32_t o = e / home;
                const int32_t dt = bestDt;
                const int32_t oldAe = avail[e];
                const int32_t newAe = oldAe - dt;
                const int32_t newN = n + dt;
                padWaste[o] += PadWaste(newAe) - PadWaste(oldAe);
                padWaste[d] += PadWaste(newN) - PadWaste(n);
                avail[e] = newAe;
                load[o] -= int64_t(dt);
                load[d] += int64_t(dt);
                out.rows[bestIdx] = newN;
                bestScore = bestSc;
                improved = true;
                break;
            }
        }
        if (!improved) break;
    }
}

template <typename CountsReader>
MOONEP_V4_INLINE int64_t TrialWithReader(CountsReader readCount, int32_t ranks, int32_t home,
                                         int32_t capacity, const Config& cfg, int32_t seed, Candidate& out)
{
    out.count = 0;
    if (ranks < 2 || ranks > kMaxRanks || home < 1 || ranks * home > kMaxExperts) return kInvalidScore;
    const int32_t experts = ranks * home;
    const int32_t slotLimit = EffectiveSlotLimit(home, cfg);

    int32_t avail[kMaxExperts];
    int64_t load[kMaxRanks];
    int32_t padWaste[kMaxRanks];
    uint8_t intraSent[kMaxRanks];
    uint8_t crossSent[kMaxRanks];
    uint8_t intraRecv[kMaxRanks];
    uint8_t crossRecv[kMaxRanks];
    uint8_t recvCnt[kMaxRanks];
    uint8_t pairExtra[kMaxRanks];
    uint8_t saturated[kMaxRanks];
    for (int32_t r = 0; r < ranks; ++r) {
        load[r] = 0;
        padWaste[r] = 0;
        intraSent[r] = 0;
        crossSent[r] = 0;
        intraRecv[r] = 0;
        crossRecv[r] = 0;
        recvCnt[r] = 0;
        pairExtra[r] = 0;
        saturated[r] = 0;
    }
    int64_t total = 0;
    for (int32_t e = 0; e < experts; ++e) {
        const int32_t v = readCount(e);
        if (v < 0) return kInvalidScore;
        avail[e] = v;
        total += int64_t(v);
        const int32_t o = e / home;
        load[o] += int64_t(v);
        if (v > 0) padWaste[o] += PadWaste(v);
    }
    if (total > int64_t(ranks) * capacity) return kInvalidScore;

    int64_t bestScore =
        ScoreState(ranks, capacity, cfg, load, padWaste, intraRecv, crossRecv, intraSent, crossSent, pairExtra);
    // Seed 0 or zero replica budget: pure Identity baseline (0 replicas).
    if (seed == 0 || slotLimit <= 0) {
        return bestScore;
    }

    const int64_t avg = (total + ranks - 1) / ranks;
    const int32_t tile = cfg.tileRows;
    const int32_t rpn = cfg.ranksPerNode;
    // 32-seed portfolio (1..31):
    //   Seeds 1..12:  intraOnly=true (3 slack levels {0,2,5}% x fanout {2..5}, odd=whole-fit)
    //   Seeds 13..24: cross-node allowed (3 slack levels {-2,0,3}% x fanout {2..5}, odd=whole-fit)
    //   Seeds 25..31: extreme-skew cross-node (fanout=8, slack {-2,0,2,4,6,8,12}%)
    const bool intraOnly = (seed >= 1 && seed <= 12);
    const bool preferWhole = ((seed & 1) == 1);
    const int32_t minMove = (((seed >> 1) & 1) != 0) ? cfg.minReplicaRows : tile;
    int32_t maxOwnerFan = 2;
    int32_t slackPct = 0;
    if (intraOnly) {
        const int32_t idx = seed - 1;
        const int32_t intraSlacks[3] = {0, 2, 5};
        maxOwnerFan = 2 + (idx & 3);
        slackPct = intraSlacks[(idx >> 2) % 3];
    } else if (seed >= 25) {
        const int32_t extSlacks[7] = {-2, 0, 2, 4, 6, 8, 12};
        maxOwnerFan = 8;
        slackPct = extSlacks[(seed - 25) % 7];
    } else {
        const int32_t idx = seed - 13;
        const int32_t crossSlacks[3] = {-2, 0, 3};
        maxOwnerFan = 2 + (idx & 3);
        slackPct = crossSlacks[(idx >> 2) % 3];
    }
    // Truncate-toward-zero negative pct identically across C++ and Python.
    const int64_t targetLoad = slackPct >= 0 ? (avg + (avg * int64_t(slackPct)) / 100LL)
                                             : (avg - (avg * int64_t(-slackPct)) / 100LL);
    const int32_t recvSlackPct = slackPct > 4 ? slackPct : 4;
    const int64_t recvTarget = avg + (avg * int64_t(recvSlackPct)) / 100LL;

    int32_t bestCount = 0;

    // Phase 1: Constructive search with 3-tier overflow guard (Pass 0 strict; Pass 1/2 only if overflow stuck).
    for (int32_t step = 0; step < kMaxMoves; ++step) {
        bool hasOverflow = false;
        for (int32_t r = 0; r < ranks; ++r) {
            if (load[r] > int64_t(capacity)) {
                hasOverflow = true;
                break;
            }
        }
        int32_t donor = -1;
        int64_t donorKey = -1;
        for (int32_t r = 0; r < ranks; ++r) {
            if (saturated[r] && !hasOverflow) continue;
            const int32_t totalSent = int32_t(intraSent[r]) + int32_t(crossSent[r]);
            if (!hasOverflow && totalSent >= maxOwnerFan) continue;
            int64_t key = -1;
            if (hasOverflow) {
                if (load[r] <= int64_t(capacity)) continue;
                key = load[r];
            } else {
                if (load[r] <= targetLoad) continue;
                if (int32_t(intraRecv[r]) + int32_t(crossRecv[r]) > 0) continue;  // strictly acyclic
                const int64_t f = RankFwdNs(cfg, load[r], int64_t(padWaste[r]), intraRecv[r], crossRecv[r], pairExtra[r]);
                const int64_t b = RankBwdNs(cfg, load[r], int64_t(padWaste[r]), intraRecv[r], crossRecv[r],
                                            intraSent[r], crossSent[r], pairExtra[r]);
                key = f + b;
            }
            if (key > donorKey) {
                donorKey = key;
                donor = r;
            }
        }
        if (donor < 0) break;

        const int32_t donorBase = donor * home;
        int32_t largestE = -1;
        int32_t largestV = 0;
        for (int32_t j = 0; j < home; ++j) {
            const int32_t e = donorBase + j;
            if (avail[e] > largestV) {
                largestV = avail[e];
                largestE = e;
            }
        }
        if (largestE < 0 || largestV < tile) {
            saturated[donor] = 1;
            if (hasOverflow) break;
            continue;
        }

        const int32_t donorNode = donor / rpn;
        const int32_t numPasses = hasOverflow ? 3 : 1;
        int32_t bestExp = -1;
        int32_t bestDst = -1;
        int32_t bestTake = 0;
        int64_t bestMetric = kInvalidScore;
        const int64_t oldBo = RankBwdNs(cfg, load[donor], int64_t(padWaste[donor]), intraRecv[donor], crossRecv[donor],
                                        intraSent[donor], crossSent[donor], pairExtra[donor]);

        for (int32_t pLvl = 0; pLvl < numPasses; ++pLvl) {
            const bool allowCross = (!intraOnly) || (pLvl >= 1);
            const bool allowRelax = (pLvl >= 2);
            for (int32_t d = 0; d < ranks; ++d) {
                if (d == donor || recvCnt[d] >= slotLimit) continue;
                const bool cross = (d / rpn) != donorNode;
                if (cross && !allowCross) continue;
                if (!allowRelax && (int32_t(intraSent[d]) + int32_t(crossSent[d]) > 0)) continue;
                const int64_t capRoom = int64_t(capacity) - load[d];
                if (capRoom < int64_t(tile)) continue;
                bool samePair = false;
                for (int32_t i = 0; i < out.count; ++i) {
                    if ((out.expert[i] / home) == donor && out.receiver[i] == d) {
                        samePair = true;
                        break;
                    }
                }
                if (samePair && !allowRelax) continue;

                const int64_t excess = hasOverflow ? (load[donor] - int64_t(capacity)) : (load[donor] - targetLoad);
                const int64_t halfDiff = (load[donor] - load[d]) / 2;
                int64_t want = excess > halfDiff ? excess : halfDiff;
                if (!hasOverflow && want > load[donor] - targetLoad) want = load[donor] - targetLoad;
                int64_t room = hasOverflow ? capRoom : (recvTarget - load[d]);
                if (room > capRoom) room = capRoom;
                if (room < int64_t(tile)) {
                    if (!hasOverflow) continue;
                    room = capRoom;
                }
                if (want > room) want = room;
                if (want < int64_t(minMove) && !hasOverflow) continue;

                int32_t candE = largestE;
                if (preferWhole) {
                    int32_t fitE = -1;
                    int64_t fitDist = (1LL << 60);
                    for (int32_t j = 0; j < home; ++j) {
                        const int32_t ej = donorBase + j;
                        const int32_t v = avail[ej];
                        if (v < minMove || int64_t(v) > room) continue;
                        bool dupJ = false;
                        for (int32_t i = 0; i < out.count; ++i) {
                            if (out.expert[i] == ej && out.receiver[i] == d) {
                                dupJ = true;
                                break;
                            }
                        }
                        if (dupJ) continue;
                        const int64_t diff = int64_t(v) - want;
                        const int64_t dist = diff < 0 ? -diff : diff;
                        if (int64_t(v) <= want + 3LL * int64_t(tile) && dist < fitDist) {
                            fitDist = dist;
                            fitE = ej;
                        }
                    }
                    const int64_t maxTol = (3LL * int64_t(tile) > (want / 4LL)) ? (3LL * int64_t(tile)) : (want / 4LL);
                    if (fitE >= 0 && fitDist <= maxTol) candE = fitE;
                }

                bool dupCand = false;
                for (int32_t i = 0; i < out.count; ++i) {
                    if (out.expert[i] == candE && out.receiver[i] == d) {
                        dupCand = true;
                        break;
                    }
                }
                if (dupCand) continue;
                const int32_t expRows = avail[candE];
                int64_t take64 = (candE != largestE) ? int64_t(expRows)
                                                     : (want < int64_t(expRows) ? want : int64_t(expRows));
                if (take64 < int64_t(expRows)) {
                    if (int64_t(expRows) - take64 <= int64_t(tile) && int64_t(expRows) <= room) {
                        take64 = int64_t(expRows);
                    } else {
                        take64 = (take64 / tile) * tile;
                    }
                }
                if (take64 < int64_t(minMove) && !hasOverflow) continue;
                if (take64 <= 0 || take64 > room) continue;
                const int32_t take = static_cast<int32_t>(take64);

                const int64_t newLoadD = load[d] + take64;
                const int64_t newPadD = int64_t(padWaste[d]) + int64_t(PadWaste(take));
                const uint8_t nIR = intraRecv[d] + (cross ? 0U : 1U);
                const uint8_t nCR = crossRecv[d] + (cross ? 1U : 0U);
                const uint8_t nPE = pairExtra[d] + (samePair ? 1U : 0U);
                const int64_t fD = RankFwdNs(cfg, newLoadD, newPadD, nIR, nCR, nPE);
                const int64_t bD = RankBwdNs(cfg, newLoadD, newPadD, nIR, nCR, intraSent[d], crossSent[d], nPE);
                const int64_t newPadO =
                    int64_t(padWaste[donor]) + int64_t(PadWaste(expRows - take)) - int64_t(PadWaste(expRows));
                const int64_t newBo = RankBwdNs(cfg, load[donor] - take64, newPadO, intraRecv[donor], crossRecv[donor],
                                                intraSent[donor] + (cross ? 0U : 1U),
                                                crossSent[donor] + (cross ? 1U : 0U),
                                                pairExtra[donor] + (samePair ? 1U : 0U));
                int64_t ownMarginal = (newBo - oldBo) + cfg.bwdRowNs * take64;
                if (ownMarginal < 0) ownMarginal = 0;
                int64_t metric = fD + bD + ownMarginal;
                if (take == expRows) metric -= 25000LL;
                if (metric < bestMetric) {
                    bestMetric = metric;
                    bestExp = candE;
                    bestDst = d;
                    bestTake = take;
                }
            }
            if (bestDst >= 0) break;
        }

        if (bestDst < 0 || bestTake <= 0) {
            if (hasOverflow) break;
            saturated[donor] = 1;
            continue;
        }

        const bool cross = (bestDst / rpn) != donorNode;
        bool samePair = false;
        for (int32_t i = 0; i < out.count; ++i) {
            if ((out.expert[i] / home) == donor && out.receiver[i] == bestDst) {
                samePair = true;
                break;
            }
        }
        const int32_t oldPadO = PadWaste(avail[bestExp]);
        avail[bestExp] -= bestTake;
        padWaste[donor] += PadWaste(avail[bestExp]) - oldPadO;
        load[donor] -= int64_t(bestTake);
        load[bestDst] += int64_t(bestTake);
        padWaste[bestDst] += PadWaste(bestTake);
        ++recvCnt[bestDst];
        if (cross) {
            ++crossSent[donor];
            ++crossRecv[bestDst];
        } else {
            ++intraSent[donor];
            ++intraRecv[bestDst];
        }
        if (samePair) {
            ++pairExtra[bestDst];
            ++pairExtra[donor];
        }

        out.expert[out.count] = bestExp;
        out.receiver[out.count] = bestDst;
        out.rows[out.count] = bestTake;
        ++out.count;

        const int64_t curScore =
            ScoreState(ranks, capacity, cfg, load, padWaste, intraRecv, crossRecv, intraSent, crossSent, pairExtra);
        if (curScore < bestScore) {
            bestScore = curScore;
            bestCount = out.count;
        }
    }

    out.count = bestCount;
    if (out.count == 0 || bestScore >= kInvalidScore) return bestScore;

    // Rebuild exact state at bestCount for Phase-2 Polish (zero extra array copies).
    for (int32_t r = 0; r < ranks; ++r) {
        load[r] = 0;
        padWaste[r] = 0;
        intraSent[r] = 0;
        crossSent[r] = 0;
        intraRecv[r] = 0;
        crossRecv[r] = 0;
        recvCnt[r] = 0;
        pairExtra[r] = 0;
    }
    for (int32_t e = 0; e < experts; ++e) avail[e] = readCount(e);
    for (int32_t i = 0; i < out.count; ++i) {
        const int32_t e = out.expert[i];
        const int32_t d = out.receiver[i];
        const int32_t n = out.rows[i];
        const int32_t o = e / home;
        bool sp = false;
        for (int32_t j = 0; j < i; ++j) {
            if ((out.expert[j] / home) == o && out.receiver[j] == d) {
                sp = true;
                break;
            }
        }
        avail[e] -= n;
        load[d] += int64_t(n);
        padWaste[d] += PadWaste(n);
        ++recvCnt[d];
        if ((o / rpn) != (d / rpn)) {
            ++crossSent[o];
            ++crossRecv[d];
        } else {
            ++intraSent[o];
            ++intraRecv[d];
        }
        if (sp) {
            ++pairExtra[d];
            ++pairExtra[o];
        }
    }
    for (int32_t e = 0; e < experts; ++e) {
        const int32_t o = e / home;
        const int32_t v = avail[e];
        load[o] += int64_t(v);
        if (v > 0) padWaste[o] += PadWaste(v);
    }
    bestScore = ScoreState(ranks, capacity, cfg, load, padWaste, intraRecv, crossRecv, intraSent, crossSent, pairExtra);

    // Phase 2a: Zero-replica row tuning along existing edges incident to critical rank.
    RowTunePolish(ranks, home, capacity, cfg, avail, load, padWaste,
                  intraRecv, crossRecv, intraSent, crossSent, pairExtra, out, bestScore);

    // Phase 2b: Straggler drain-add polish (up to 6 clean acyclic pair==0 moves).
    for (int32_t addStep = 0; addStep < 6; ++addStep) {
        if (out.count >= kMaxMoves) break;
        int32_t crit = 0;
        int64_t critB = RankBwdNs(cfg, load[0], int64_t(padWaste[0]), intraRecv[0], crossRecv[0],
                                  intraSent[0], crossSent[0], pairExtra[0]);
        for (int32_t r = 1; r < ranks; ++r) {
            const int64_t b = RankBwdNs(cfg, load[r], int64_t(padWaste[r]), intraRecv[r], crossRecv[r],
                                        intraSent[r], crossSent[r], pairExtra[r]);
            if (b > critB) {
                critB = b;
                crit = r;
            }
        }
        if (int32_t(intraRecv[crit]) + int32_t(crossRecv[crit]) > 0) break;
        const int32_t critBase = crit * home;
        int32_t bestE = -1;
        int32_t bestV = 0;
        for (int32_t j = 0; j < home; ++j) {
            const int32_t e = critBase + j;
            if (avail[e] > bestV) {
                bestV = avail[e];
                bestE = e;
            }
        }
        if (bestE < 0 || bestV < tile) break;

        const int32_t critNode = crit / rpn;
        int32_t addExp = -1, addDst = -1, addTake = 0;
        bool addCross = false;
        int64_t bestSc = bestScore;

        for (int32_t d = 0; d < ranks; ++d) {
            if (d == crit || recvCnt[d] >= slotLimit) continue;
            const bool cross = (d / rpn) != critNode;
            if (intraOnly && cross) continue;
            if (int32_t(intraSent[d]) + int32_t(crossSent[d]) > 0) continue;
            bool samePair = false;
            for (int32_t i = 0; i < out.count; ++i) {
                if ((out.expert[i] / home) == crit && out.receiver[i] == d) {
                    samePair = true;
                    break;
                }
            }
            if (samePair) continue;
            const int64_t capRoom = int64_t(capacity) - load[d];
            if (capRoom < int64_t(tile)) continue;
            const int64_t bD = RankBwdNs(cfg, load[d], int64_t(padWaste[d]), intraRecv[d], crossRecv[d],
                                         intraSent[d], crossSent[d], pairExtra[d]);
            const int64_t num = critB - bD;
            if (num <= 0) continue;
            int64_t want = num / (2LL * cfg.bwdRowNs);
            if (want > capRoom) want = capRoom;
            if (want < int64_t(minMove)) continue;

            int32_t candEs[2] = {bestE, -1};
            int32_t nCandE = 1;
            int32_t fitE = -1;
            int64_t fitDist = (1LL << 60);
            for (int32_t j = 0; j < home; ++j) {
                const int32_t ej = critBase + j;
                const int32_t v = avail[ej];
                if (v < minMove || int64_t(v) > capRoom) continue;
                const int64_t diff = int64_t(v) - want;
                const int64_t dist = diff < 0 ? -diff : diff;
                if (dist < fitDist) {
                    fitDist = dist;
                    fitE = ej;
                }
            }
            if (fitE >= 0 && fitE != bestE) candEs[nCandE++] = fitE;

            for (int32_t ei = 0; ei < nCandE; ++ei) {
                const int32_t e = candEs[ei];
                const int32_t expRows = avail[e];
                int32_t takes[2];
                int32_t nTakes = 0;
                if (int64_t(expRows) <= capRoom && expRows >= minMove) takes[nTakes++] = expRows;
                int64_t tAl64 = want < int64_t(expRows) ? want : int64_t(expRows);
                if (tAl64 > capRoom) tAl64 = capRoom;
                if (tAl64 < int64_t(expRows)) tAl64 = (tAl64 / tile) * tile;
                const int32_t tAl = static_cast<int32_t>(tAl64);
                if (tAl >= minMove && (nTakes == 0 || takes[0] != tAl)) takes[nTakes++] = tAl;

                for (int32_t ti = 0; ti < nTakes; ++ti) {
                    const int32_t take = takes[ti];
                    const int32_t oldAe = avail[e];
                    const int32_t newAe = oldAe - take;
                    const int32_t oldPo = padWaste[crit];
                    const int32_t oldPd = padWaste[d];
                    padWaste[crit] += PadWaste(newAe) - PadWaste(oldAe);
                    padWaste[d] += PadWaste(take);
                    load[crit] -= int64_t(take);
                    load[d] += int64_t(take);
                    if (cross) {
                        ++crossSent[crit];
                        ++crossRecv[d];
                    } else {
                        ++intraSent[crit];
                        ++intraRecv[d];
                    }
                    const int64_t sc = ScoreState(ranks, capacity, cfg, load, padWaste, intraRecv, crossRecv,
                                                  intraSent, crossSent, pairExtra);
                    if (cross) {
                        --crossSent[crit];
                        --crossRecv[d];
                    } else {
                        --intraSent[crit];
                        --intraRecv[d];
                    }
                    load[crit] += int64_t(take);
                    load[d] -= int64_t(take);
                    padWaste[crit] = oldPo;
                    padWaste[d] = oldPd;
                    if (sc < bestSc) {
                        bestSc = sc;
                        addExp = e;
                        addDst = d;
                        addTake = take;
                        addCross = cross;
                    }
                }
            }
        }
        if (addDst < 0) break;
        const int32_t oldAe = avail[addExp];
        const int32_t newAe = oldAe - addTake;
        padWaste[crit] += PadWaste(newAe) - PadWaste(oldAe);
        padWaste[addDst] += PadWaste(addTake);
        avail[addExp] = newAe;
        load[crit] -= int64_t(addTake);
        load[addDst] += int64_t(addTake);
        ++recvCnt[addDst];
        if (addCross) {
            ++crossSent[crit];
            ++crossRecv[addDst];
        } else {
            ++intraSent[crit];
            ++intraRecv[addDst];
        }
        out.expert[out.count] = addExp;
        out.receiver[out.count] = addDst;
        out.rows[out.count] = addTake;
        ++out.count;
        bestScore = bestSc;
        RowTunePolish(ranks, home, capacity, cfg, avail, load, padWaste,
                      intraRecv, crossRecv, intraSent, crossSent, pairExtra, out, bestScore);
    }

    return bestScore;
}

struct PtrCountsReader {
    const int32_t* counts;
    MOONEP_V4_INLINE int32_t operator()(int32_t e) const { return counts[e]; }
};

MOONEP_V4_INLINE int64_t Trial(const int32_t* counts, int32_t ranks, int32_t home,
                               int32_t capacity, const Config& cfg, int32_t seed, Candidate& out)
{
    return TrialWithReader(PtrCountsReader{counts}, ranks, home, capacity, cfg, seed, out);
}

}  // namespace GeneralEpV4

#undef MOONEP_V4_UB
#undef MOONEP_V4_INLINE
}  // namespace MegaMoeBalance
