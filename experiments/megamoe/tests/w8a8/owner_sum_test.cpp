// Run the actual GradientTiles SUM and drain code with host memory operations.
// Some loads complete at the acquire event to check the prefetch schedule.
// Device timing and arbitrary hardware reordering are outside this model.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <vector>
#define __NPU_DEVICE__ 1
#define __host_aicore__
#define __aicore__
#define __gm__
using GM_ADDR = uint8_t*;
struct MegaMoeTrainTimerDevice {};
namespace MegaMoeTrainTimer { enum DynamicTimingType { AIV_BW_OWNER_DW1_SUM, AIV_BW_OWNER_DW2_SUM,
    AIV_BW_OWNER_DW1_WAIT, AIV_BW_OWNER_DW2_WAIT }; }
uint32_t timedTiles = 0;
struct MegaMoeTrainTimerTileScope {
    template<class... A> MegaMoeTrainTimerTileScope(A...) { ++timedTiles; }
};

namespace AscendC {
using bfloat16_t = uint16_t;
constexpr int EVENT_ID0 = 0, EVENT_ID1 = 1, PIPE_V = 2;
enum class MemDsbT { ALL };
enum class HardEvent { FIX_S, V_MTE2, MTE2_V, V_MTE3, MTE3_V, MTE3_MTE2, MTE3_S };
enum class TPosition { VECCALC };
enum class CacheMode { CACHE_MODE_NORMAL, CACHE_MODE_DISABLE };
enum class RoundMode { CAST_NONE, CAST_RINT };
bool live[7][2]{};
std::vector<HardEvent> events;
// In the final drain fixture a packed remote DMA becomes visible only
// on MTE2_V. A store can overlap one future DMA, never the end of a run.
bool deferLoad = false;
uint16_t* pendingDst = nullptr;
const uint16_t *pendingSrc = nullptr, *blockedSrc = nullptr;
uint64_t* delayedFlag = nullptr;
int32_t* arriving = nullptr;
uint32_t overlaps = 0;
constexpr uint64_t epochValue = 12345;
template<HardEvent e> void SetFlag(int id) { assert(!live[int(e)][id]); live[int(e)][id] = true; }
template<HardEvent e> void WaitFlag(int id) {
    assert(live[int(e)][id]); live[int(e)][id] = false; events.push_back(e);
    if (e == HardEvent::MTE2_V && pendingDst) {
        std::memcpy(pendingDst, pendingSrc, 65536);
        pendingDst = nullptr;
    }
    if (e == HardEvent::MTE3_S) {
        assert(!pendingDst);
        if (delayedFlag) {
            *delayedFlag = epochValue;
            delayedFlag = nullptr;
            blockedSrc = nullptr;
        }
    }
}
template<MemDsbT> void DataSyncBarrier() {}
template<int> void PipeBarrier() {}
template<class T> T ReadGmByPassDCache(T* p) { return *p; }
template<class T, class U> void WriteGmByPassDCache(T* p, U v) { *p = v; }
uint64_t GetSystemCycle() { static uint64_t n; return n++; }

alignas(64) uint8_t ub[224*1024];
template<class T> struct LocalTensor {
    T* p;
    uint32_t n;
    LocalTensor(TPosition, uint32_t off, uint32_t len) : p(reinterpret_cast<T*>(ub+off)), n(len) {
        assert(off % 32 == 0 && off + len*sizeof(T) <= sizeof(ub));
    }
    LocalTensor operator[](uint32_t i) const {
        assert(i < n);
        auto out = *this; out.p += i; out.n -= i;
        return out;
    }
};
template<class T> struct GlobalTensor {
    T* p;
    void SetGlobalBuffer(T* ptr) { p = ptr; }
    void SetL2CacheHint(CacheMode) {}
    T GetValue(int i) { return p[i]; }
};
struct DataCopyExtParams { uint32_t count, len, srcGap, dstGap, pad; };
template<class T> struct DataCopyPadExtParams { bool enable; int a,b,c; };
std::vector<uint32_t> loads, stores;
template<class T> void DataCopyPad(LocalTensor<T> dst, GlobalTensor<T> src, DataCopyExtParams cp,
                                   DataCopyPadExtParams<T>) {
    assert(cp.dstGap == 0 && cp.count * cp.len <= dst.n * sizeof(T));
    loads.push_back(cp.count);
    for (uint32_t i = 0; i < cp.count; ++i)
        std::memcpy(dst.p + i*cp.len/sizeof(T), src.p + i*(cp.len+cp.srcGap)/sizeof(T), cp.len);
}
template<class T> void DataCopyPad(GlobalTensor<T> dst, LocalTensor<T> src, DataCopyExtParams cp) {
    assert(cp.srcGap == 0 && cp.count * cp.len <= src.n * sizeof(T));
    if (pendingDst) ++overlaps;
    if (arriving) {
        assert(pendingDst && !*arriving);
        *arriving = 1;  // The helper requests work while another remote DMA is queued.
        arriving = nullptr;
    }
    stores.push_back(cp.count);
    for (uint32_t i = 0; i < cp.count; ++i)
        std::memcpy(dst.p + i*(cp.len+cp.dstGap)/sizeof(T), src.p + i*cp.len/sizeof(T), cp.len);
}
uint32_t packedLoads = 0;
void DataCopy(LocalTensor<bfloat16_t> dst, GlobalTensor<bfloat16_t> src, uint32_t n) {
    assert(n <= dst.n && (n == 32 * 256 || n == 64 * 256 || n == 128 * 256));
    loads.push_back(n / 256); ++packedLoads;
    if (deferLoad) {
        assert(!pendingDst && n == 128 * 256 && src.p != blockedSrc);
        pendingDst = dst.p;
        pendingSrc = src.p;
        return;
    }
    std::memcpy(dst.p, src.p, n * sizeof(bfloat16_t));
}
void DataCopy(LocalTensor<float> dst, GlobalTensor<float> src, uint32_t n) {
    assert(n == 64 * 256 && n <= dst.n);
    std::memcpy(dst.p, src.p, n * sizeof(float));
}
void Duplicate(LocalTensor<float> dst, float f, uint32_t n) {
    assert(n <= dst.n); std::fill_n(dst.p, n, f);
}
float expand(uint16_t v) {
    uint32_t x = uint32_t(v) << 16;
    float f; std::memcpy(&f, &x, sizeof(f)); return f;
}
uint16_t roundBf16(float f) {
    uint32_t x; std::memcpy(&x, &f, sizeof(f));
    return uint16_t((x + 0x7fffU + ((x >> 16) & 1U)) >> 16);
}
void Cast(LocalTensor<float> dst, LocalTensor<uint16_t> src, RoundMode mode, uint32_t n) {
    assert(mode == RoundMode::CAST_NONE && n <= dst.n && n <= src.n);
    for (uint32_t i = 0; i < n; ++i) dst.p[i] = expand(src.p[i]);
}
void Cast(LocalTensor<uint16_t> dst, LocalTensor<float> src, RoundMode mode, uint32_t n) {
    assert(mode == RoundMode::CAST_RINT && n <= dst.n && n <= src.n);
    for (uint32_t i = 0; i < n; ++i) dst.p[i] = roundBf16(src.p[i]);
}
void Add(LocalTensor<float> dst, LocalTensor<float> a, LocalTensor<float> b, uint32_t n) {
    assert(n <= dst.n && n <= a.n && n <= b.n);
    for (uint32_t i = 0; i < n; ++i) dst.p[i] = a.p[i] + b.p[i];
}
} // namespace AscendC

// A GET uses a symmetric address and becomes readable only after quiet.
#define DEEPEP_MEGAMOE_UDMA 1
#define __DAV_C310_VEC__ 1
constexpr int PIPE_S = 0;
struct Qps { unsigned qp_num = 33; } qps;
Qps* aclshmemi_udma_qp_info_fetch() { return &qps; }
GM_ADDR symmetricBase, peerBases[16]{}, queuedDst[16]{}, queuedSrc[16]{};
int worker = 0;
constexpr size_t tileBytes = 128 * 256 * sizeof(float);
template<class T, int> void aclshmemx_udma_qp_get_nbi(T* dst, T* src, void*, size_t n, int peer, int qp) {
    assert((peer == 1 || peer == 9) && !queuedDst[peer] && qp == 32 + worker && n == tileBytes);
    queuedDst[peer] = dst;
    queuedSrc[peer] = peerBases[peer] + (src - symmetricBase);
}
void aclshmemx_udma_qp_quiet(int peer, int qp) {
    assert((peer == 1 || peer == 9) && queuedDst[peer] && qp == 32 + worker);
    std::memcpy(queuedDst[peer], queuedSrc[peer], tileBytes);
    queuedDst[peer] = nullptr;
}

#include "kernels/mega_moe/common/mega_moe_gradient_tiles.hpp"
#include "kernels/mega_moe/common/mega_moe_weight_swizzle.hpp"

void checkSettings()
{
    using namespace MegaMoeBalance;
    int32_t map[32 * 16]{};
    GM_ADDR windows[32];
    std::fill_n(windows, 32, reinterpret_cast<GM_ADDR>(map));
    for (bool fp32 : {false, true}) for (bool transpose : {false, true})
    for (bool packed : {false, true}) for (uint32_t h : {3520U, 3584U}) for (uint32_t f : {1728U, 1792U}) {
        GradientTiles tiles{};
        tiles.Init(windows[0], 0, 8, windows, 0, 32, 16, h, f, true, fp32, transpose, packed);
        assert(tiles.packedPartials == ((packed || fp32) && !transpose && h == 3584U && f == 1792U));
        const WindowLayout layout(32, h, f, 8, 8);
        assert(tiles.partialOffset[0] == layout.grad1Offset && tiles.partialOffset[1] == layout.grad2Offset);
        const uint64_t plane = uint64_t(h) * f * tiles.ElementBytes();
        assert(layout.grad1Offset + 8 * 2 * plane <= layout.grad2Offset);
        assert(layout.grad2Offset + 8 * plane <= layout.totalBytes);
    }
}

// Emulate full 256x256 FIX writes in scheduler order, then read every 128-row
// ready half in strips. Each worker may borrow individual jobs before its
// persistent range. The destination is determined by coordinates alone.
void checkPackedReads(uint32_t rows, uint32_t cols)
{
    using namespace MegaMoeBalance;
    using namespace AscendC;
    const uint32_t ms = rows / 256, ns = cols / 256;
    std::vector<uint16_t> plane(rows * cols);
    auto sample = [](uint32_t r, uint32_t c) { return uint16_t((r * 40503U) ^ (c * 317U)); };
    std::vector<uint8_t> hits(ms * ns);
    for (uint32_t lane = 0; lane < 32; ++lane) {
        for (uint32_t job = lane; job < ms * ns; job += 32) {
            const auto c = MegaMoeTrainW8A8::SwizzleWeightTile(job, ms, ns);
            const uint32_t block = c.m * ns + c.n;
            assert(c.m < ms && c.n < ns);
            ++hits[block];
            assert(hits[block] == 1);
            for (uint32_t r = 0; r < 256; ++r) for (uint32_t i = 0; i < 256; ++i)
                plane[(block * 256 + r) * 256 + i] = sample(c.m * 256 + r, c.n * 256 + i);
        }
    }
    for (auto n : hits) assert(n == 1U);
    GradientTiles tiles{};
    tiles.packedPartials = true;
    auto* src = reinterpret_cast<GM_ADDR>(plane.data());
    for (uint32_t r = 0; r < rows; r += 128) for (uint32_t c = 0; c < cols; c += 256) {
        assert(GradientTileIndex(r, c, cols) == uint64_t(r / 128) * ns + c / 256);
        for (uint32_t strip : {32U, 64U, 128U}) for (uint32_t d = 0; d < 128; d += strip) {
            LocalTensor<uint16_t> dst(TPosition::VECCALC, 0, strip * 256);
            if (strip == 32) tiles.CopyBf16Partial<32>(dst, src, r + d, c, cols);
            if (strip == 64) tiles.CopyBf16Partial<64>(dst, src, r + d, c, cols);
            if (strip == 128) tiles.CopyBf16Partial<128>(dst, src, r + d, c, cols);
            for (uint32_t i = 0; i < strip; ++i) for (uint32_t j = 0; j < 256; ++j)
                assert(dst.p[i * 256 + j] == sample(r + d + i, c + j));
        }
    }
}

void checkPackedDrain(uint32_t matrix)
{
    using namespace MegaMoeBalance;
    using namespace AscendC;
    GradientTiles tiles{};
    tiles.home = 8; tiles.slots = 16; tiles.world = 32;
    tiles.hidden = 3584; tiles.ffn = 1792;
    tiles.tileCount[0] = 392; tiles.tileCount[1] = 196;
    tiles.singleRemoteBf16 = tiles.packedPartials = tiles.prefetchRemote = true;
    const uint32_t cols = matrix ? tiles.ffn : tiles.hidden, nc = cols / 256;
    const uint32_t end = tiles.tileCount[matrix];
    const uint32_t words = 16 * 588 * kEpochLineWords;
    std::vector<uint64_t> localFlags(words, epochValue), remote(words + 3584 * cols / 4, epochValue);
    tiles.regions[0] = reinterpret_cast<GM_ADDR>(localFlags.data());
    tiles.regions[1] = reinterpret_cast<GM_ADDR>(remote.data());
    tiles.partialOffset[matrix] = words * sizeof(uint64_t);
    auto* src = reinterpret_cast<uint16_t*>(tiles.Partial(1, 8, matrix));
    std::vector<uint16_t> out(3584 * cols);
    const auto offset = [=](uint32_t row, uint32_t col) {
        return ((row / 256 * nc + col / 256) * 256 + row % 256) * 256 + col % 256;
    };
    for (uint32_t i = 0; i < out.size(); ++i)
        src[i] = i % 17 ? roundBf16((float(i % 313) - 156.0f) / 31.0f) : 0x8000;
    const auto initial = [](uint32_t i) {
        return uint16_t(i % 29 ? roundBf16((float(i % 241) - 120.0f) / 17.0f) : 0x8000U);
    };
    enum Mode { Full, Holes, LateRemote, LateLocal, Handoff, MidRun, Helper, Legacy, Early };
    deferLoad = true;
    for (auto mode : {Full, Holes, LateRemote, LateLocal, Handoff, MidRun, Helper, Legacy, Early}) {
        for (bool local : {false, true}) for (uint32_t w = 0; w < (mode == Full ? 32U : 1U); ++w) {
            if (mode == LateLocal && !local) continue;
            const uint32_t first = OwnerQueueStart(w, matrix ? 0U : 196U);
            const uint32_t completed = mode == Holes ? 0x12U : 0U;
            GradientTiles::OwnerDrain d{};
            d.count = d.pending = 1; d.epoch = epochValue;
            d.assisting = mode == Helper;
            d.table.ids.Set(0, 16 + 8); d.table.offsets[1] = 1;
            auto& q = d.queues[0];
            q = {0, matrix, cols, first, end, completed, local, reinterpret_cast<GM_ADDR>(out.data())};
            tiles.ownerPrefetch = mode != Legacy;
            if (mode == LateRemote || mode == LateLocal) {
                const uint32_t delayed = first + (mode == LateLocal ? 64U : 0U);
                delayedFlag = (mode == LateLocal ? tiles.Flags(0, 0, matrix) : tiles.Flags(1, 8, matrix))
                              + delayed * kEpochLineWords;
                *delayedFlag = epochValue - 1U;
                blockedSrc = src + offset(delayed / nc * 128, delayed % nc * 256);
            }
            const auto verify = [&](bool check) {
                uint32_t liveTiles = 0;
                for (uint32_t t = first, bit = 1U; t < end; t += 32, bit <<= 1U) {
                    const bool skip = (completed & bit) || (mode == Early && t != first);
                    if (!skip) ++liveTiles;
                    for (uint32_t y = 0; y < 128; ++y) for (uint32_t x = 0; x < 256; ++x) {
                        const uint32_t r = t / nc * 128 + y, c = t % nc * 256 + x;
                        const uint32_t i = r * cols + c;
                        if (!check) out[i] = initial(i);
                        else {
                            const float base = local ? expand(initial(i)) : 0.0f;
                            const auto expected = skip ? initial(i) : roundBf16(base + expand(src[offset(r, c)]));
                            assert(out[i] == expected);
                        }
                    }
                }
                return liveTiles;
            };
            const auto expected = verify(false);
            timedTiles = packedLoads = overlaps = 0;
            events.clear(); stores.clear(); loads.clear();
            int32_t request = mode != MidRun, reply = 0, split = 0;
            if (mode == MidRun) arriving = &request;
            GradientTiles::AdaptiveHandoff handoff{&request, &reply, &split, 1U, true, true, true};
            const bool early = mode == Early;
            const bool used = tiles.DrainReady(d, 32, !early, nullptr, mode == Handoff || mode == MidRun ? &handoff : nullptr,
                                               early ? 1U : 0U);
            assert(used == early && d.pending == uint32_t(early));
            assert(!arriving);
            if (mode == MidRun && matrix) {
                assert(reply == OwnerComplete && d.takeFold);  // dW2 fits entirely in the first run.
            } else if (mode == Handoff || mode == MidRun) {
                assert(reply == AssistSum && uint32_t(split) == q.limit && q.limit < end);
                if (mode == MidRun) assert(uint32_t(split) >= first + 8 * 32);
                q.head = q.limit; q.limit = end;
                d.assisting = true; d.pending = 1;
                tiles.DrainReady(d, 32, true, nullptr);
                assert(!d.pending);
            }
            verify(true);
            assert(!pendingDst && !blockedSrc && !delayedFlag);
            assert(timedTiles == expected && stores.size() == expected && packedLoads == expected);
            for (auto& pair : live) assert(!pair[0] && !pair[1]);
            const uint32_t retires = std::count(events.begin(), events.end(), HardEvent::MTE3_S);
            assert(retires + overlaps == expected);
            if (mode == Full) assert(retires == (expected + 7U) / 8U);
            if (mode == Helper || mode == Legacy || mode == Early) assert(!overlaps);
            else assert(overlaps > 0);
        }
    }
    deferLoad = false;
}

void checkOwnerGet(uint32_t matrix)
{
    using namespace MegaMoeBalance;
    GradientTiles tiles{};
    tiles.home = 8; tiles.slots = 16; tiles.world = 32;
    tiles.sharedHomes = 1;
    tiles.hidden = tiles.ffn = 1792;
    tiles.fp32 = tiles.prefetchRemote = tiles.packedPartials = true;
    const uint32_t cols = tiles.hidden, rows = matrix ? tiles.hidden : 2 * tiles.ffn;
    std::vector<float> scratch(2 * tileBytes / sizeof(float)), packed(rows * cols), output(rows * cols);
    symmetricBase = tiles.regions[0] = reinterpret_cast<GM_ADDR>(output.data());
    peerBases[1] = tiles.regions[1] = reinterpret_cast<GM_ADDR>(packed.data());
    auto* buf = reinterpret_cast<GM_ADDR>(scratch.data());
    tiles.BindUdma(buf, 1, 32, 8);  // No spare QP for worker 1.
    assert(!tiles.udmaScratch);
    tiles.BindUdma(buf, 0, 32, 8);
    assert(tiles.udmaScratch == buf);
    GradientTiles::Contributors table{};
    table.ids.Set(0, 16 + 8);
    table.offsets[1] = 1;
    for (uint32_t i = 0; i < packed.size(); ++i) packed[i] = float(i % 997);
    for (bool local : {true, false}) {
        std::fill(output.begin(), output.end(), 0.5f);
        auto expected = output;
        // A strided run spans both 128-row halves and reuses the first bank.
        GradientTiles::OwnerQueue q{0, matrix, cols, 3, 96, 0, local, symmetricBase};
        tiles.SumUdmaRun(table, q, q.head, 32, 3, nullptr);
        for (uint32_t i = 0; i < output.size(); ++i) {
            const uint32_t r = i / cols, c = i % cols;
            if (GradientTileIndex(r, c, cols) % 32 != q.head || GradientTileIndex(r, c, cols) >= q.limit) continue;
            const auto offset = ((r / 256 * (cols / 256) + c / 256) * 256 + r % 256) * 256 + c % 256;
            expected[i] = (local ? 0.5f : 0.f) + packed[offset];
        }
        assert(!queuedDst[1] && output == expected);
    }
}

// Two or three sources on different nodes. Only the first eight workers may pull
// the local peer. Both the two-GET and mixed MTE/GET cases must sum in
// contributor order and leave the next half of the output untouched.
void checkEarlyOwnerGet()
{
    using namespace MegaMoeBalance;
    constexpr size_t words = tileBytes / sizeof(float);
    constexpr size_t prefix = 1024;
    std::vector<float> scratch(9 * 2 * words);
    for (int lane : {0, 8}) for (bool third : {false, true}) {
        worker = lane;
        qps.qp_num = 41;
        GradientTiles tiles{};
        tiles.home = 8; tiles.slots = 16; tiles.world = 16; tiles.ownerNodeRanks = 8;
        tiles.sharedHomes = 1;
        tiles.hidden = tiles.ffn = 256;
        tiles.fp32 = tiles.prefetchRemote = tiles.packedPartials = true;
        tiles.tileCount[1] = 2;
        tiles.partialOffset[1] = prefix * sizeof(float);
        std::vector<float> base(prefix + 2 * words), nearPeer(base.size(), -16777216.f);
        std::vector<float> farPeer(base.size(), 1.f), output(2 * words, 16777216.f);
        std::vector<float> lastPeer(base.size(), 2.f);
        tiles.regions[10] = reinterpret_cast<GM_ADDR>(lastPeer.data());
        symmetricBase = tiles.regions[0] = reinterpret_cast<GM_ADDR>(base.data());
        peerBases[1] = tiles.regions[1] = reinterpret_cast<GM_ADDR>(nearPeer.data());
        peerBases[9] = tiles.regions[9] = reinterpret_cast<GM_ADDR>(farPeer.data());
        tiles.BindUdma(reinterpret_cast<GM_ADDR>(scratch.data()), lane, 32, 24);
        GradientTiles::OwnerDrain d{};
        d.count = d.pending = 1;
        d.epoch = AscendC::epochValue;
        d.table.offsets[1] = third ? 3 : 2;
        if (third) {
            d.table.ids.Set(2, 10 * 16 + 8);
            tiles.Flags(10, 8, 1)[0] = d.epoch;
        }
        d.table.ids.Set(0, 1 * 16 + 8);
        d.table.ids.Set(1, 9 * 16 + 8);
        d.queues[0] = {0, 1, 256, 0, 1, 0, true, reinterpret_cast<GM_ADDR>(output.data())};
        tiles.Flags(0, 0, 1)[0] = tiles.Flags(1, 8, 1)[0] = d.epoch;
        assert(!tiles.DrainReady<true>(d, 32, false, nullptr, nullptr, 1));
        assert(!d.issuedMask && !queuedDst[1] && !queuedDst[9]);
        tiles.Flags(9, 8, 1)[0] = d.epoch;
        assert(tiles.DrainReady<true>(d, 32, false, nullptr, nullptr, 1));
        assert(d.issuedMask == (lane ? 2U : 3U) && d.pending == 1);
        assert((queuedDst[1] != nullptr) == (lane == 0) && queuedDst[9]);
        for (float v : output) assert(v == 16777216.f);
        tiles.DrainReady(d, 32, true, nullptr);
        assert(!d.pending && !d.issuedMask && !queuedDst[1] && !queuedDst[9]);
        for (size_t i = 0; i < output.size(); ++i) assert(output[i] == (i < words ? (third ? 3.f : 1.f) : 16777216.f));
    }
    qps.qp_num = 33;
    worker = 0;
}

void checkStartupHomes()
{
    using namespace MegaMoeBalance;
    using namespace AscendC;
    alignas(64) int32_t map[512];
    alignas(64) uint32_t workspace[33*16];
    GM_ADDR windows[32];
    auto* masks = reinterpret_cast<GM_ADDR>(workspace);
    auto* addr = reinterpret_cast<GM_ADDR>(map);
    std::fill_n(windows,32,addr);
    std::fill_n(workspace,33*16,0xdeadbeefU);
    uint32_t tests = 0;
    auto check = [&] {
        for (uint32_t r=0; r<32; ++r) {
            uint32_t expected = 0;
            for (uint32_t p=0; p<32; ++p) {
                for (int s=8; s<16; ++s) {
                    int id = map[16*p+s];
                    if (id >= 0 && id/8 == int(r)) expected |= 1U << (id%8);
                }
            }
            GradientTiles original{};
            original.Init(addr,0,8,windows,r,32,16,3584,1792,true,true,false);
            assert(original.sharedHomes == expected);
            for (uint32_t i=0; i<32; ++i)
                StartupHomes::Publish(addr,masks,r,(i*13+r)%32);
            // Check all independent consumers before the GET region is reused.
            for (uint32_t i=0; i<96; ++i) {
                GradientTiles v{};
                v.Init(addr,0,8,windows,r,32,16,3584,1792,true,true,false,false,masks);
                assert(v.sharedHomes == expected && v.map == original.map);
                assert(v.activeOffset == original.activeOffset && v.epochOffset == original.epochOffset);
                assert(v.flagOffset == original.flagOffset && v.packedPartials == original.packedPartials);
                for (int j=0; j<2; ++j) {
                    assert(v.tileCount[j] == original.tileCount[j]);
                    assert(v.partialOffset[j] == original.partialOffset[j]);
                }
            }
            for (int i=0; i<33*16; ++i) {
                if (i%16 || i>=32*16) assert(workspace[i] == 0xdeadbeefU);
                else workspace[i]=0xffffffffU;
            }
            ++tests;
        }
    };
    FILE* f=std::fopen("placement-i32.bin","rb");
    const bool frozen = f != nullptr;
    if (frozen) {
        const auto count = std::fread(map, sizeof(int32_t), 512, f);
        std::fclose(f);
        assert(count == 512);
        check();
    }
    for (int i=0; i<256; ++i) {
        std::fill_n(map,512,-1);
        map[16*(i/8)+8+(i%8)]=(i*97)%256;
        check();
    }
    uint32_t x=3280;
    for(int i=0; i<256; ++i) {
        for(auto& slot:map) {
            x=1664525U*x+1013904223U;
            slot=(x>>31) ? -1 : int((x>>16)&255U);
        }
        check();
    }
    for(int k : {255,-1,0}) { std::fill_n(map,512,k); check(); }
    assert(tests == (frozen ? 516U : 515U) * 32U);
    std::printf("%s masks=%u readers=%u\n", frozen ? "EP32_FROZEN_PLACEMENT_PASS" : "EP32_SYNTHETIC_PASS",
                tests, tests*96);
}

int main()
{
    using namespace MegaMoeBalance;
    using namespace AscendC;
    checkStartupHomes();
    checkSettings();
    checkOwnerGet(0);
    checkOwnerGet(1);
    checkEarlyOwnerGet();
    checkPackedReads(3584, 3584);
    checkPackedReads(3584, 1792);
    checkPackedDrain(0);
    checkPackedDrain(1);
    for (uint32_t matrix : {0U, 1U}) {
        const uint32_t cols = matrix ? 1792U : 3584U;
        const uint32_t row = 128, col = cols - 256, size = (row + 129)*cols;
        std::vector<uint16_t> src(size), second(size), local(size);
        for (uint32_t i = 0; i < size; ++i) {
            src[i] = i%17 ? roundBf16((float(i%251)-125.0f)/19.0f) : 0x8000;
            second[i] = roundBf16((float(i%239)-119.0f)/127.0f);
            local[i] = roundBf16((float(i%347)-173.0f)/31.0f);
        }
        GradientTiles tiles{};
        tiles.slots = 16; tiles.home = 8;
        std::vector<uint16_t> packedSrc(size), packedSecond(size);
        for (uint32_t r = 0; r < 256; ++r) for (uint32_t c = 0; c < cols; ++c) {
            const uint32_t off = ((c / 256) * 256 + r) * 256 + c % 256;
            packedSrc[off] = src[r * cols + c];
            packedSecond[off] = second[r * cols + c];
        }
        GradientTiles::Contributors contributors{};
        contributors.ids.Set(2, 6*16+8);
        contributors.ids.Set(3, 22*16+8);
        contributors.offsets[5] = 2;
        for (bool localActive : {false, true}) for (uint32_t copies = 0; copies <= 2; ++copies) {
            contributors.offsets[6] = 2 + copies;
            auto expected = local;
            for (uint32_t r = row; r < row+128; ++r) for (uint32_t c = col; c < col+256; ++c) {
                const auto i = r*cols+c;
                float v = localActive ? expand(local[i]) : 0.0f;
                if (copies) v += expand(src[i]);
                if (copies > 1) v += expand(second[i]);
                expected[i] = roundBf16(v);
            }
            for (bool packed : {false, true}) for (bool prefetch : {false, true}) for (bool enabled : {false, true}) {
                std::memset(ub, 0xa5, sizeof(ub));
                loads.clear(); stores.clear(); events.clear();
                packedLoads = 0;
                tiles.packedPartials = packed;
                tiles.regions[6] = reinterpret_cast<GM_ADDR>(packed ? packedSrc.data() : src.data());
                tiles.regions[22] = reinterpret_cast<GM_ADDR>(packed ? packedSecond.data() : second.data());
                tiles.singleRemoteBf16 = enabled;
                tiles.prefetchRemote = prefetch;
                auto output = local;
                tiles.SumTile(contributors, 5, localActive, matrix,
                              reinterpret_cast<GM_ADDR>(output.data()), row, col, cols);
                assert(output == expected);
                for (auto& pair : live) assert(!pair[0] && !pair[1]);
                const bool one = enabled && prefetch && copies == 1;
                const uint32_t rows = one ? 128 : prefetch ? 64 : 32;
                assert(stores == std::vector<uint32_t>(128/rows, rows));
                assert(loads == std::vector<uint32_t>((copies+localActive)*128/rows, rows));
                assert(packedLoads == (packed ? copies * 128 / rows : 0U));
                if (one) {
                    using E = HardEvent;
                    const std::vector<E> order{E::V_MTE2, E::MTE2_V, E::V_MTE3,
                                               E::MTE3_V, E::MTE3_MTE2, E::MTE3_S};
                    assert(events == order);
                }
            }
        }
    }
}
