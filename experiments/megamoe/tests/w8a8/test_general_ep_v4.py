# Copyright (c) 2026, FlexBal contributors
"""Bit-exact host C++ <-> Python parity, fallback, UBSan, and topology verification for GeneralEpV4."""

import ctypes
import importlib.util
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
_BP_SPEC = importlib.util.spec_from_file_location(
    "balancing_plan_direct",
    ROOT / "python/deep_ep_experimental/megamoe/balancing_plan.py",
)
_bp = importlib.util.module_from_spec(_BP_SPEC)
_BP_SPEC.loader.exec_module(_bp)
_gen_ep_v4_eval = _bp._gen_ep_v4_eval
_gen_ep_v4_make_config = _bp._gen_ep_v4_make_config
_gen_ep_v4_trial = _bp._gen_ep_v4_trial
plan_general_ep_v4_minimax = _bp.plan_general_ep_v4_minimax
plan_v4_minimax = _bp.plan_v4_minimax

HARNESS = r"""
#include <cstdint>
#include "moonep_placement_v4.hpp"
#include "moonep_rank_layout.hpp"
#include "moonep_small_replicas.hpp"

extern "C" int64_t eval_general_ep_v4(
    const int32_t* counts,
    int32_t ranks,
    int32_t home,
    int32_t capacity,
    int32_t hidden,
    int32_t ffn,
    int32_t fp32_dw,
    int32_t ranks_per_node,
    int32_t max_replica_slots,
    int32_t move_count,
    const int32_t* move_expert,
    const int32_t* move_receiver,
    const int32_t* move_rows)
{
    using namespace MegaMoeBalance::GeneralEpV4;
    const Config cfg = MakeConfig(ranks, hidden, ffn, fp32_dw != 0, ranks_per_node, max_replica_slots);
    Candidate cand;
    cand.count = move_count;
    for (int32_t i = 0; i < move_count && i < kMaxMoves; ++i) {
        cand.expert[i] = move_expert[i];
        cand.receiver[i] = move_receiver[i];
        cand.rows[i] = move_rows[i];
    }
    return EvalCandidate(counts, ranks, home, capacity, cfg, cand);
}

extern "C" int64_t run_general_ep_v4(
    const int32_t* counts,
    int32_t ranks,
    int32_t home,
    int32_t capacity,
    int32_t hidden,
    int32_t ffn,
    int32_t fp32_dw,
    int32_t ranks_per_node,
    int32_t max_replica_slots,
    int32_t num_workers,
    int32_t* out_count,
    int32_t* out_expert,
    int32_t* out_receiver,
    int32_t* out_rows)
{
    using namespace MegaMoeBalance::GeneralEpV4;
    const Config cfg = MakeConfig(ranks, hidden, ffn, fp32_dw != 0, ranks_per_node, max_replica_slots);
    int64_t best = kInvalidScore;
    Candidate best_cand;
    const int32_t expert_stride = MegaMoeBalance::RankExpertStride(ranks, home);
    int32_t workers = num_workers;
    if (workers > 32) workers = 32;
    if (workers < 2 || ranks * expert_stride < kWinnerRecordInts || ranks * expert_stride < 2 * workers) {
        *out_count = 0;
        return kInvalidScore;
    }
    for (int32_t seed = 0; seed < workers; ++seed) {
        Candidate cand;
        const int64_t sc = Trial(counts, ranks, home, capacity, cfg, seed, cand);
        if (sc < best) {
            best = sc;
            best_cand = cand;
        }
    }
    *out_count = best_cand.count;
    for (int32_t i = 0; i < best_cand.count; ++i) {
        out_expert[i] = best_cand.expert[i];
        out_receiver[i] = best_cand.receiver[i];
        out_rows[i] = best_cand.rows[i];
    }
    return best;
}

extern "C" void run_device_greedy_fallback(
    const int32_t* counts,
    int32_t ranks,
    int32_t home,
    int32_t n_per_rank,
    int32_t capacity,
    int32_t home_budget,
    int32_t* alloc_out)
{
    const int32_t experts = ranks * home;
    int32_t balance[128];
    int32_t z[128 * 128];
    for (int32_t i = 0; i < ranks * ranks; ++i) z[i] = 0;
    for (int32_t r = 0; r < ranks; ++r) {
        int32_t sum = 0;
        for (int32_t j = 0; j < home; ++j) sum += counts[r * home + j];
        balance[r] = sum - n_per_rank;
    }
    for (int32_t iter = 0; iter < ranks * ranks; ++iter) {
        int32_t surplus_rank = 0;
        int32_t deficit_rank = 0;
        int32_t max_balance = balance[0];
        int32_t min_balance = balance[0];
        for (int32_t r = 1; r < ranks; ++r) {
            const int32_t v = balance[r];
            if (v > max_balance) {
                max_balance = v;
                surplus_rank = r;
            }
            if (v < min_balance) {
                min_balance = v;
                deficit_rank = r;
            }
        }
        const int64_t peak = int64_t(n_per_rank) + max_balance;
        if (iter == 0 && peak <= capacity && peak * 100 <= int64_t(n_per_rank) * 115) break;
        if (max_balance <= 0 || min_balance >= 0) break;
        const int32_t move_tokens = -min_balance;
        z[surplus_rank * ranks + deficit_rank] = move_tokens;
        balance[surplus_rank] = max_balance - move_tokens;
        balance[deficit_rank] = 0;
    }
    for (int32_t i = 0; i < ranks * experts; ++i) alloc_out[i] = 0;
    for (int32_t owner = 0; owner < ranks; ++owner) {
        const int32_t expert_base = owner * home;
        for (int32_t j = 0; j < home; ++j) alloc_out[owner * experts + expert_base + j] = counts[expert_base + j];
        int32_t quota[128];
        for (int32_t r = 0; r < ranks; ++r) quota[r] = z[owner * ranks + r];
        int32_t retained[8] = {};
        int32_t left = (ranks == 32 && home == 8) ? home_budget : 0;
        for (int32_t iter = 0; iter < ranks + home; ++iter) {
            int32_t target_rank = 0;
            int32_t max_quota = quota[0];
            for (int32_t r = 1; r < ranks; ++r) {
                if (quota[r] > max_quota) {
                    max_quota = quota[r];
                    target_rank = r;
                }
            }
            if (max_quota <= 0) break;
            int32_t sel = 0;
            int32_t max_rem = alloc_out[owner * experts + expert_base];
            for (int32_t j = 1; j < home; ++j) {
                const int32_t rem = alloc_out[owner * experts + expert_base + j];
                if (rem > max_rem) {
                    max_rem = rem;
                    sel = j;
                }
            }
            if (max_rem <= 0) break;
            const int32_t take = max_rem < max_quota ? max_rem : max_quota;
            if (left > 0 && MegaMoeBalance::KeepAtHome(owner, target_rank, take, left)) {
                retained[sel] += take;
                left -= take;
            } else {
                alloc_out[target_rank * experts + expert_base + sel] += take;
            }
            alloc_out[owner * experts + expert_base + sel] = max_rem - take;
            quota[target_rank] = max_quota - take;
        }
        if (left < home_budget && home == 8) {
            for (int32_t j = 0; j < 8; ++j) alloc_out[owner * experts + expert_base + j] += retained[j];
        }
    }
}
"""

PARITY_CASES = [
    (10, 3, 512, 3584, 1792, False, 0.55),
    (16, 1, 512, 3584, 1792, False, 0.55),
    (16, 8, 4096, 3584, 1792, False, 0.0),
    (16, 8, 4096, 3584, 1792, False, 0.55),
    (32, 8, 4096, 3584, 1792, False, 0.0),
    (32, 8, 4096, 3584, 1792, False, 0.45),
    (32, 8, 4096, 3584, 1792, False, 0.70),
    (32, 8, 4096, 7168, 2560, True, 0.60),
    (64, 4, 4096, 3584, 1792, False, 0.55),
    (128, 4, 4096, 3584, 1792, False, 0.55),
]


def _compile_harness(tmp_path):
    cxx = shutil.which("g++") or shutil.which("c++")
    if cxx is None:
        return None, None
    src = tmp_path / "general_ep_v4_harness.cpp"
    lib_path = tmp_path / "libgeneral_ep_v4.so"
    src.write_text(HARNESS, encoding="utf-8")
    inc = ROOT / "csrc/kernels/mega_moe/common"
    subprocess.run(
        [cxx, "-O2", "-std=c++17", "-shared", "-fPIC", f"-I{inc}", str(src), "-o", str(lib_path)],
        check=True,
    )
    lib = ctypes.CDLL(str(lib_path))
    i32p = ctypes.POINTER(ctypes.c_int32)
    lib.eval_general_ep_v4.argtypes = [
        i32p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, i32p, i32p, i32p,
    ]
    lib.eval_general_ep_v4.restype = ctypes.c_int64
    lib.run_general_ep_v4.argtypes = [
        i32p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, i32p, i32p, i32p, i32p,
    ]
    lib.run_general_ep_v4.restype = ctypes.c_int64
    lib.run_device_greedy_fallback.argtypes = [
        i32p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, i32p,
    ]
    lib.run_device_greedy_fallback.restype = None
    return lib, cxx


def _make_skewed_counts(rng, ep, home, seq, topk, skew_scale):
    experts = ep * home
    total = ep * seq * topk
    if skew_scale == 0.0:
        counts = np.full(experts, total // experts, dtype=np.int32)
        counts[: total - int(counts.sum())] += 1
        return counts
    weights = rng.lognormal(mean=0.0, sigma=skew_scale, size=experts)
    raw = np.floor(weights / weights.sum() * total).astype(np.int32)
    diff = total - int(raw.sum())
    if diff > 0:
        raw[np.argsort(-weights)[:diff]] += 1
    elif diff < 0:
        idx = np.argsort(-raw)
        for i in idx:
            take = min(int(raw[i]), -diff)
            raw[i] -= take
            diff += take
            if diff == 0:
                break
    return raw


def _spread_counts_to_sources(counts, ep):
    experts = len(counts)
    src = np.zeros((ep, experts), dtype=np.int64)
    base_per_rank = counts // ep
    rem = counts - base_per_rank * ep
    src[:] = base_per_rank[None, :]
    for e in range(experts):
        src[: rem[e], e] += 1
    return src


def _expected_copies_from_alloc(alloc, home, slots):
    ep, experts = alloc.shape
    copies = np.full((ep, slots), -1, dtype=np.int32)
    for r in range(ep):
        reps = [(int(alloc[r, e]), e) for e in range(experts) if e // home != r and alloc[r, e] > 0]
        reps.sort(key=lambda pair: (-pair[0], -pair[1]))
        for idx, (_, e) in enumerate(reps[:slots]):
            copies[r, idx] = e
    return copies


class GeneralEpV4Tests(unittest.TestCase):
    def test_general_ep_v4_cpp_python_bit_exact(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            lib, _ = _compile_harness(Path(tmp_dir))
            if lib is None:
                self.skipTest("C++ compiler unavailable")
            for ep, home, seq, hidden, ffn, fp32_dw, skew in PARITY_CASES:
                with self.subTest(ep=ep, home=home, seq=seq, hidden=hidden, ffn=ffn, fp32_dw=fp32_dw, skew=skew):
                    rng = np.random.default_rng(20261215 + ep * 17 + int(skew * 100))
                    counts = _make_skewed_counts(rng, ep, home, seq, 8, skew)
                    capacity = 78080 if ep == 32 else int(seq * 8 * 2.4)

                    out_count = ctypes.c_int32(0)
                    out_exp = np.zeros(64, dtype=np.int32)
                    out_rcv = np.zeros(64, dtype=np.int32)
                    out_rows = np.zeros(64, dtype=np.int32)
                    cpp_score = lib.run_general_ep_v4(
                        counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        ep, home, capacity, hidden, ffn, int(fp32_dw), 8, home, 32,
                        ctypes.byref(out_count),
                        out_exp.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        out_rcv.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        out_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    )
                    cpp_moves = [
                        (int(out_exp[i]), int(out_rcv[i]), int(out_rows[i]))
                        for i in range(out_count.value)
                    ]

                    cfg = _gen_ep_v4_make_config(ep, hidden, ffn, fp32_dw, 8, home)
                    expert_stride = ((ep * home + 7) // 8) * 8
                    can_run = (ep * expert_stride >= 193) and (ep * expert_stride >= 64)
                    py_score = (1 << 63) - 1
                    py_moves = []
                    if can_run:
                        for seed in range(32):
                            sc, mv = _gen_ep_v4_trial(counts.tolist(), ep, home, capacity, cfg, seed)
                            if sc < py_score:
                                py_score = sc
                                py_moves = mv

                    self.assertEqual(cpp_score, py_score)
                    self.assertEqual(cpp_moves, py_moves)
                    if not can_run:
                        self.assertEqual(cpp_score, (1 << 63) - 1)
                        self.assertEqual(cpp_moves, [])
                    elif skew == 0.0:
                        self.assertEqual(cpp_moves, [])

    def test_end_to_end_cpp_python_parity_including_fallback_and_padded_stride(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            lib, _ = _compile_harness(Path(tmp_dir))
            if lib is None:
                self.skipTest("C++ compiler unavailable")

            # Bug 3: EP=10, home=3 (logical 30, padded stride 32 -> 2 workers on device).
            s_ep10 = np.zeros((10, 30), dtype=np.int64)
            s_ep10[:, :3] = 1024
            # Bug 1: EP=16, home=1, 115% identity bypass in device fallback.
            s_ep16 = np.full((16, 16), 2048, dtype=np.int64)
            s_ep16[:, 0] += 152
            s_ep16[:, 1] -= 152
            # Bug 1: EP=32, home=8, exact capacity 32768 with 1-row cross-owner imbalance.
            s_ep32 = np.eye(32, dtype=np.int64).repeat(8, axis=1) * 4096
            s_ep32[1, 8] -= 1
            s_ep32[1, 0] += 1
            # Bug 1: EP=128, home=4, kMaxMoves overflow fallback.
            s_ep128 = np.zeros((128, 512), dtype=np.int64)
            s_ep128[:, :8] = 4096

            cases = [
                ("ep10_padded_stride", s_ep10, 3, 78080),
                ("ep16_115pct_bypass", s_ep16, 1, 78080),
                ("ep32_exact_cap", s_ep32, 8, 32768),
                ("ep128_fallback", s_ep128, 4, 78080),
            ]
            for name, src, home, cap in cases:
                with self.subTest(name=name):
                    ep, experts = src.shape
                    counts = src.sum(axis=0).astype(np.int32)
                    n_per_rank = int(src[0].sum())
                    out_count = ctypes.c_int32(0)
                    out_exp = np.zeros(64, dtype=np.int32)
                    out_rcv = np.zeros(64, dtype=np.int32)
                    out_rows = np.zeros(64, dtype=np.int32)
                    sc = lib.run_general_ep_v4(
                        counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        ep, home, cap, 3584, 1792, 0, 8, home, 32,
                        ctypes.byref(out_count),
                        out_exp.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        out_rcv.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        out_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    )
                    alloc = np.zeros((ep, experts), dtype=np.int32)
                    if sc == (1 << 63) - 1:
                        lib.run_device_greedy_fallback(
                            counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                            ep, home, n_per_rank, cap, 0,
                            alloc.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        )
                    else:
                        for e in range(experts):
                            alloc[e // home, e] = counts[e]
                        for i in range(out_count.value):
                            e = int(out_exp[i])
                            d = int(out_rcv[i])
                            n = int(out_rows[i])
                            alloc[e // home, e] -= n
                            alloc[d, e] += n

                    plan = plan_general_ep_v4_minimax(
                        src, home_experts=home, replica_slots=home, max_recv_tokens=cap, quota_mode="locality"
                    )
                    np.testing.assert_array_equal(plan.source_quota.sum(axis=0), alloc.T)
                    np.testing.assert_array_equal(plan.copies, _expected_copies_from_alloc(alloc, home, home))
                    np.testing.assert_array_equal(plan.receive_counts, alloc.sum(axis=1))
                    np.testing.assert_array_equal(plan.source_quota.sum(axis=2), src)

    def test_signed_overflow_ubsan_clean(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            cxx = shutil.which("g++") or shutil.which("c++")
            if cxx is None:
                self.skipTest("C++ compiler unavailable")
            prog = tmp / "ubsan_check.cpp"
            exe = tmp / "ubsan_check"
            prog.write_text(
                r"""
#include <cassert>
#include <cstdint>
#include "moonep_placement_v4.hpp"
int main() {
    using namespace MegaMoeBalance::GeneralEpV4;
    int32_t counts[256] = {};
    counts[0] = 2147483615;
    counts[1] = 1;
    Candidate out;
    const Config cfg = MakeConfig(32, 3584, 1792, false, 8);
    const int64_t s0 = Trial(counts, 32, 8, 67108863, cfg, 0, out);
    const int64_t s1 = Trial(counts, 32, 8, 67108863, cfg, 1, out);
    assert(s0 == kInvalidScore);
    assert(s1 == kInvalidScore || s1 > 0);
    // Also exercise EvalCandidate directly with near-INT32_MAX load + padWaste.
    int32_t counts2[16] = {};
    counts2[0] = 2147483615;
    counts2[1] = 1;
    Candidate empty;
    const int64_t ev = EvalCandidate(counts2, 2, 8, 2147483647, MakeConfig(2, 3584, 1792, true, 8), empty);
    assert(ev > 0 && ev < kInvalidScore);
    return 0;
}
""",
                encoding="utf-8",
            )
            inc = ROOT / "csrc/kernels/mega_moe/common"
            res = subprocess.run(
                [cxx, "-O0", "-std=c++17", "-fsanitize=undefined", "-fno-sanitize-recover=all",
                 f"-I{inc}", str(prog), "-o", str(exe)],
                capture_output=True, text=True,
            )
            if res.returncode != 0:
                self.skipTest(f"UBSan runtime unavailable: {res.stderr.strip()}")
            run = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, msg=run.stderr)

    def test_duplicate_move_rejected_after_same_owner_pair(self):
        v = [1, 2, 0, 0, 0, 0]
        moves = [(0, 1, 1), (1, 1, 1), (1, 1, 1)]
        cfg = _gen_ep_v4_make_config(2, 3584, 1792, False, 8)
        self.assertEqual(_gen_ep_v4_eval(v, 2, 3, 4, cfg, moves), (1 << 63) - 1)
        with tempfile.TemporaryDirectory() as tmp_dir:
            lib, _ = _compile_harness(Path(tmp_dir))
            if lib is None:
                return
            c_arr = np.array(v, dtype=np.int32)
            ex = np.array([m[0] for m in moves], dtype=np.int32)
            rc = np.array([m[1] for m in moves], dtype=np.int32)
            rw = np.array([m[2] for m in moves], dtype=np.int32)
            cpp_ev = lib.eval_general_ep_v4(
                c_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                2, 3, 4, 3584, 1792, 0, 8, 3, len(moves),
                ex.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                rc.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                rw.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )
            self.assertEqual(cpp_ev, (1 << 63) - 1)

    def test_replica_slot_budget_respected_during_search(self):
        # Bug 5: Two donors overloading ranks 0 and 1 while rank 2 is underloaded.
        # Must succeed cleanly for slots in (0, 1, 8) without exceeding requested slot budget.
        src = np.eye(32, dtype=np.int64).repeat(8, axis=1) * 4096
        src[2, 16:24] -= 1024
        src[2, :16] += 512
        for slots in (0, 1, 8):
            with self.subTest(slots=slots):
                plan = plan_v4_minimax(
                    src, home_experts=8, replica_slots=slots, max_recv_tokens=78080,
                    hidden=3584, ffn=1792, dw_dtype="bf16",
                )
                self.assertLessEqual(int((plan.copies >= 0).sum(axis=1).max()) if slots else 0, slots)
                self.assertLessEqual(int(plan.receive_counts.max()), 78080)
                np.testing.assert_array_equal(plan.source_quota.sum(axis=2), src)
                if slots == 0:
                    self.assertTrue(plan.is_identity)

    def test_plan_v4_minimax_forwards_ranks_per_node(self):
        src = np.eye(32, dtype=np.int64).repeat(8, axis=1) * 4096
        src[8, 64:72] -= 512
        src[8, 0:8] += 512
        src[16, 128:136] -= 512
        src[16, 0:8] += 512
        for rpn in (0, 4, 8, 16):
            with self.subTest(ranks_per_node=rpn):
                p1 = plan_v4_minimax(
                    src, home_experts=8, replica_slots=8, max_recv_tokens=78080,
                    hidden=3584, ffn=1792, dw_dtype="bf16", ranks_per_node=rpn, quota_mode="locality",
                )
                p2 = plan_general_ep_v4_minimax(
                    src, home_experts=8, replica_slots=8, max_recv_tokens=78080,
                    hidden=3584, ffn=1792, dw_dtype="bf16", ranks_per_node=rpn, quota_mode="locality",
                )
                np.testing.assert_array_equal(p1.copies, p2.copies)
                np.testing.assert_array_equal(p1.source_quota, p2.source_quota)

    def test_general_ep_v4_python_dispatch_and_conservation(self):
        for ep, home, seq, hidden, ffn, fp32_dw, skew in PARITY_CASES:
            expert_stride = ((ep * home + 7) // 8) * 8
            if ep * expert_stride < 193:
                continue
            with self.subTest(ep=ep, home=home, seq=seq, hidden=hidden, ffn=ffn, fp32_dw=fp32_dw, skew=skew):
                rng = np.random.default_rng(20261215 + ep * 17 + int(skew * 100))
                counts = _make_skewed_counts(rng, ep, home, seq, 8, skew)
                capacity = 78080 if ep == 32 else int(seq * 8 * 2.4)
                src = _spread_counts_to_sources(counts, ep)

                plan = plan_v4_minimax(
                    src,
                    home_experts=home,
                    replica_slots=home,
                    max_recv_tokens=capacity,
                    hidden=hidden,
                    ffn=ffn,
                    dw_dtype="fp32" if fp32_dw else "bf16",
                    quota_mode="locality",
                )
                dest = plan.source_quota.sum(axis=0)
                np.testing.assert_array_equal(dest.sum(axis=1), counts)
                self.assertLessEqual(int(dest.sum(axis=0).max()), capacity)
                if skew == 0.0:
                    self.assertTrue(plan.is_identity)

                plan2 = plan_general_ep_v4_minimax(
                    src,
                    home_experts=home,
                    replica_slots=home,
                    max_recv_tokens=capacity,
                    hidden=hidden,
                    ffn=ffn,
                    dw_dtype="fp32" if fp32_dw else "bf16",
                    quota_mode="locality",
                )
                np.testing.assert_array_equal(plan.copies, plan2.copies)
                np.testing.assert_array_equal(plan.source_quota, plan2.source_quota)

    def test_fallback_ep9_home1_cap4096_respects_quota_mode(self):
        # EP=9, home=1 -> padded stride 16, R*E = 144 < 193 -> falls back to device greedy
        # while still preserving requested locality vs proportional quota_mode.
        src = np.zeros((9, 9), dtype=np.int64)
        src[:, 0] = 512
        for mode in ("locality", "proportional"):
            with self.subTest(quota_mode=mode):
                plan = plan_general_ep_v4_minimax(
                    src,
                    home_experts=1,
                    replica_slots=1,
                    max_recv_tokens=4096,
                    quota_mode=mode,
                )
                np.testing.assert_array_equal(plan.receive_counts, [512] * 9)
                self.assertEqual(int(plan.receive_counts.max()), 512)
                np.testing.assert_array_equal(plan.source_quota.sum(axis=2), src)
                if mode == "locality":
                    for r in range(9):
                        self.assertEqual(int(plan.source_quota[r, 0, r]), 512)
                else:
                    # 512 / 9 = 56 rem 8 -> 8 ranks get 57, 1 rank gets 56
                    np.testing.assert_array_equal(plan.source_quota.sum(axis=0)[0], [512] * 9)

                dispatched = plan_v4_minimax(
                    src,
                    home_experts=1,
                    replica_slots=1,
                    max_recv_tokens=4096,
                    quota_mode=mode,
                )
                np.testing.assert_array_equal(plan.copies, dispatched.copies)
                np.testing.assert_array_equal(plan.source_quota, dispatched.source_quota)

    def test_worker_guard_ep9_home1_and_ep16_home1_parity(self):
        # EP=9, home=1 -> padded stride 16, R*E = 144 < 193 -> falls back cleanly to device greedy.
        src9 = np.zeros((9, 9), dtype=np.int64)
        src9[:, 0] = 512
        plan9 = plan_general_ep_v4_minimax(
            src9, home_experts=1, replica_slots=1, max_recv_tokens=4096, quota_mode="locality"
        )
        self.assertFalse(plan9.is_identity)
        np.testing.assert_array_equal(plan9.receive_counts, [512] * 9)
        np.testing.assert_array_equal(plan9.source_quota.sum(axis=2), src9)

        # EP=16, home=1 -> R*E = 256 >= 193 -> runs 32-worker GeneralEpV4 cleanly.
        src16 = np.zeros((16, 16), dtype=np.int64)
        src16[:, 0] = 512
        plan16 = plan_general_ep_v4_minimax(
            src16, home_experts=1, replica_slots=1, max_recv_tokens=8192, quota_mode="locality"
        )
        self.assertLessEqual(int(plan16.receive_counts.max()), 8192)
        np.testing.assert_array_equal(plan16.source_quota.sum(axis=2), src16)

    def test_overflow_preserves_pair_and_acyclic_invariants(self):
        # Regression for EP=16 cap=49152 (1.5x N): overflow steps must not trigger
        # accidental max_pair >= 2 or cyclic donor+receiver edges when clean receivers exist.
        ep, home, cap = 16, 8, 49152
        rng = np.random.default_rng(20261224 + 101)
        profile = np.array([2.25, 1.95, 1.65, 1.05, 0.95, 0.45, 0.38, 0.32], dtype=np.float64)
        rank_scale = np.ones(ep, dtype=np.float64)
        for idx, r in enumerate(rng.permutation(8)):
            rank_scale[r] = profile[idx]
        for idx, r in enumerate(8 + rng.permutation(8)):
            rank_scale[r] = profile[idx]
        exp_w = np.zeros(ep * home, dtype=np.float64)
        for r in range(ep):
            s = rng.uniform(0.65, 1.45, size=home)
            exp_w[r * home : (r + 1) * home] = rank_scale[r] * (s / s.mean())
        counts = np.round(exp_w / exp_w.sum() * (ep * 32768)).astype(np.int64)
        counts[0] += ep * 32768 - int(counts.sum())
        src = _spread_counts_to_sources(counts, ep)
        plan = plan_general_ep_v4_minimax(
            src, home_experts=home, replica_slots=home, max_recv_tokens=cap,
            hidden=3584, ffn=1792, dw_dtype="fp32", ranks_per_node=8, quota_mode="locality",
        )
        self.assertLessEqual(int(plan.receive_counts.max()), cap)
        dest = plan.source_quota.sum(axis=0)
        pair = {}
        sent = [0] * ep
        recv = [0] * ep
        for e in range(ep * home):
            o = e // home
            for d in range(ep):
                if d != o and dest[e, d] > 0:
                    pair[(o, d)] = pair.get((o, d), 0) + 1
                    sent[o] += 1
                    recv[d] += 1
        self.assertLessEqual(max(pair.values(), default=0), 1)
        self.assertEqual(sum(1 for r in range(ep) if sent[r] > 0 and recv[r] > 0), 0)

    def test_fallback_ep128_home4_kmaxmoves_overflow(self):
        # 128 ranks * 4096 on 8 experts = 4,194,304 tokens -> cap=32768 requires > 64 moves
        # (exceeding kMaxMoves=64), triggering exact device greedy fallback.
        src = np.zeros((128, 512), dtype=np.int64)
        src[:, :8] = 4096
        for mode in ("locality", "proportional"):
            with self.subTest(quota_mode=mode):
                plan = plan_general_ep_v4_minimax(
                    src,
                    home_experts=4,
                    replica_slots=4,
                    max_recv_tokens=32768,
                    quota_mode=mode,
                )
                self.assertLessEqual(int(plan.receive_counts.max()), 32768)
                self.assertEqual(int(plan.receive_counts.max()), 32768)
                np.testing.assert_array_equal(plan.source_quota.sum(axis=2), src)

    def test_ep32_home8_single_cross_owner_route_capacity_bounds(self):
        # Bug 1 regression: exact cap=32768 with 1-row cross-owner imbalance falls back to device greedy
        # and balances cleanly to peak 32768 with 1 guest (matching moonep_rank.cpp).
        src = np.zeros((32, 256), dtype=np.int64)
        for r in range(32):
            src[r, r * 8 : (r + 1) * 8] = 4096
        src[1, 8] -= 1
        src[1, 0] += 1

        plan_exact = plan_general_ep_v4_minimax(
            src,
            home_experts=8,
            replica_slots=8,
            max_recv_tokens=32768,
            quota_mode="locality",
        )
        self.assertEqual(int(plan_exact.receive_counts.max()), 32768)
        self.assertEqual(int((plan_exact.copies >= 0).sum()), 1)
        np.testing.assert_array_equal(plan_exact.source_quota.sum(axis=2), src)

        plan_ok = plan_general_ep_v4_minimax(
            src,
            home_experts=8,
            replica_slots=8,
            max_recv_tokens=78080,
            quota_mode="locality",
        )
        self.assertEqual(int(plan_ok.receive_counts.max()), 32769)
        np.testing.assert_array_equal(plan_ok.source_quota.sum(axis=2), src)

    def test_ep32_home8_all_tokens_on_first_owner_cap78080(self):
        src = np.zeros((32, 256), dtype=np.int64)
        src[:, :8] = 4096
        plan = plan_general_ep_v4_minimax(
            src,
            home_experts=8,
            replica_slots=8,
            max_recv_tokens=78080,
            quota_mode="locality",
        )
        self.assertEqual(int(plan.receive_counts.max()), 78080)
        np.testing.assert_array_equal(plan.source_quota.sum(axis=2), src)

    def test_ep_tiered_cross_node_bw_monotonicity(self):
        cfg32 = _gen_ep_v4_make_config(32, 3584, 1792, False, 8)
        cfg64 = _gen_ep_v4_make_config(64, 3584, 1792, False, 8)
        cfg128 = _gen_ep_v4_make_config(128, 3584, 1792, False, 8)
        for key in ("intra_recv_fwd_ns", "intra_recv_bwd_ns", "intra_own_wire_ns", "intra_own_base_ns"):
            self.assertEqual(cfg32[key], cfg64[key])
            self.assertEqual(cfg64[key], cfg128[key])
        for key in ("cross_recv_fwd_ns", "cross_recv_bwd_ns", "cross_own_wire_ns"):
            self.assertLess(cfg32[key], cfg64[key])
            self.assertLess(cfg64[key], cfg128[key])


if __name__ == "__main__":
    unittest.main()
