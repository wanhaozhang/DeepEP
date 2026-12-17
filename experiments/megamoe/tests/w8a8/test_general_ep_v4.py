# Copyright (c) 2026, FlexBal contributors
"""Bit-exact host C++ <-> Python parity, fallback, and topology verification for GeneralEpV4."""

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
_gen_ep_v4_make_config = _bp._gen_ep_v4_make_config
_gen_ep_v4_trial = _bp._gen_ep_v4_trial
plan_general_ep_v4_minimax = _bp.plan_general_ep_v4_minimax
plan_v4_minimax = _bp.plan_v4_minimax

HARNESS = r"""
#include <cstdint>
#include "moonep_placement_v4.hpp"

extern "C" int64_t run_general_ep_v4(
    const int32_t* counts,
    int32_t ranks,
    int32_t home,
    int32_t capacity,
    int32_t hidden,
    int32_t ffn,
    int32_t fp32_dw,
    int32_t ranks_per_node,
    int32_t num_workers,
    int32_t* out_count,
    int32_t* out_expert,
    int32_t* out_receiver,
    int32_t* out_rows)
{
    using namespace MegaMoeBalance::GeneralEpV4;
    const Config cfg = MakeConfig(ranks, hidden, ffn, fp32_dw != 0, ranks_per_node);
    int64_t best = kInvalidScore;
    Candidate best_cand;
    const int32_t max_w = (ranks * (ranks * home)) / kRecordStride;
    int32_t workers = num_workers;
    if (workers > 32) workers = 32;
    if (workers > max_w) workers = max_w;
    if (workers < 2) {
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
"""

PARITY_CASES = [
    (16, 1, 512, 3584, 1792, False, 0.55),
    (16, 8, 4096, 3584, 1792, False, 0.0),
    (16, 8, 4096, 3584, 1792, False, 0.55),
    (32, 8, 4096, 3584, 1792, False, 0.0),
    (32, 8, 4096, 3584, 1792, False, 0.45),
    (32, 8, 4096, 3584, 1792, False, 0.70),
    (32, 8, 4096, 7168, 2560, True, 0.60),
    (64, 4, 4096, 3584, 1792, False, 0.55),
]


def _compile_harness(tmp_path):
    cxx = shutil.which("g++") or shutil.which("c++")
    if cxx is None:
        return None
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
    lib.run_general_ep_v4.argtypes = [
        i32p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, i32p, i32p, i32p, i32p,
    ]
    lib.run_general_ep_v4.restype = ctypes.c_int64
    return lib


def _make_skewed_counts(rng, ep, home, seq, topk, skew_scale):
    experts = ep * home
    total = ep * seq * topk
    if skew_scale == 0.0:
        counts = np.full(experts, total // experts, dtype=np.int32)
        counts[: total - int(counts.sum())] += 1
        return counts
    # Zipf-like multi-node skew with realistic hot ranks across nodes.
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


class GeneralEpV4Tests(unittest.TestCase):
    def test_general_ep_v4_cpp_python_bit_exact(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            lib = _compile_harness(Path(tmp_dir))
            if lib is None:
                self.skipTest("C++ compiler unavailable")
            for ep, home, seq, hidden, ffn, fp32_dw, skew in PARITY_CASES:
                with self.subTest(ep=ep, home=home, seq=seq, hidden=hidden, ffn=ffn, fp32_dw=fp32_dw, skew=skew):
                    rng = np.random.default_rng(20261215 + ep * 17 + int(skew * 100))
                    counts = _make_skewed_counts(rng, ep, home, seq, 8, skew)
                    capacity = 78080 if ep == 32 else int(seq * 8 * 2.4)

                    out_count = ctypes.c_int32(0)
                    out_exp = np.zeros(48, dtype=np.int32)
                    out_rcv = np.zeros(48, dtype=np.int32)
                    out_rows = np.zeros(48, dtype=np.int32)
                    cpp_score = lib.run_general_ep_v4(
                        counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        ep, home, capacity, hidden, ffn, int(fp32_dw), 8, 32,
                        ctypes.byref(out_count),
                        out_exp.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        out_rcv.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        out_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    )
                    cpp_moves = [
                        (int(out_exp[i]), int(out_rcv[i]), int(out_rows[i]))
                        for i in range(out_count.value)
                    ]

                    cfg = _gen_ep_v4_make_config(ep, hidden, ffn, fp32_dw, 8)
                    max_w = min(32, (ep * (ep * home)) // 160)
                    py_score = (1 << 63) - 1
                    py_moves = []
                    if max_w >= 2:
                        for seed in range(max_w):
                            sc, mv = _gen_ep_v4_trial(counts.tolist(), ep, home, capacity, cfg, seed)
                            if sc < py_score:
                                py_score = sc
                                py_moves = mv

                    self.assertEqual(cpp_score, py_score)
                    self.assertEqual(cpp_moves, py_moves)
                    if max_w < 2:
                        self.assertEqual(cpp_score, (1 << 63) - 1)
                        self.assertEqual(cpp_moves, [])
                    elif skew == 0.0:
                        self.assertEqual(cpp_moves, [])

    def test_general_ep_v4_python_dispatch_and_conservation(self):
        for ep, home, seq, hidden, ffn, fp32_dw, skew in PARITY_CASES:
            if (ep * (ep * home)) // 160 < 2:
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

    def test_fallback_ep16_home1_cap4096_respects_quota_mode(self):
        # Case 1: EP=16, home=1, cap=4096, expert 0 has 16*512 = 8192 tokens.
        # Must fall back cleanly to greedy (peak 512) without TypeError and honor quota_mode.
        src = np.zeros((16, 16), dtype=np.int64)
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
                np.testing.assert_array_equal(plan.receive_counts, [512] * 16)
                self.assertEqual(int(plan.receive_counts.max()), 512)
                np.testing.assert_array_equal(plan.source_quota.sum(axis=2), src)
                if mode == "locality":
                    for r in range(16):
                        self.assertEqual(int(plan.source_quota[r, 0, r]), 512)
                else:
                    np.testing.assert_array_equal(plan.source_quota[:, 0, :], np.full((16, 16), 32))

                dispatched = plan_v4_minimax(
                    src,
                    home_experts=1,
                    replica_slots=1,
                    max_recv_tokens=4096,
                    quota_mode=mode,
                )
                np.testing.assert_array_equal(plan.copies, dispatched.copies)
                np.testing.assert_array_equal(plan.source_quota, dispatched.source_quota)

    def test_worker_guard_ep16_home1_cap8192_matches_device_greedy(self):
        # Case 2: EP=16, home=1, cap=8192 -> (16*16)//160 == 1 < 2.
        # Matches moonep_rank.cpp's genV4Workers < 2 greedy fallthrough: [512]*16, NOT Identity [8192, 0, ...].
        src = np.zeros((16, 16), dtype=np.int64)
        src[:, 0] = 512
        plan = plan_general_ep_v4_minimax(
            src,
            home_experts=1,
            replica_slots=1,
            max_recv_tokens=8192,
            quota_mode="locality",
        )
        self.assertFalse(plan.is_identity)
        np.testing.assert_array_equal(plan.receive_counts, [512] * 16)
        np.testing.assert_array_equal(plan.source_quota.sum(axis=2), src)

    def test_fallback_ep128_home4_kmaxmoves_overflow(self):
        # Case 3: EP=128, home=4, M=4096, all tokens on experts 0..7, cap=78080.
        # GeneralEpV4 exhausts kMaxMoves=48 with overflow > 78080 and must fall back cleanly to greedy.
        src = np.zeros((128, 512), dtype=np.int64)
        src[:, :8] = 4096
        for mode in ("locality", "proportional"):
            with self.subTest(quota_mode=mode):
                plan = plan_general_ep_v4_minimax(
                    src,
                    home_experts=4,
                    replica_slots=4,
                    max_recv_tokens=78080,
                    quota_mode=mode,
                )
                self.assertLessEqual(int(plan.receive_counts.max()), 78080)
                self.assertEqual(int(plan.receive_counts.max()), 32768)
                np.testing.assert_array_equal(plan.source_quota.sum(axis=2), src)

    def test_ep32_home8_single_cross_owner_route_capacity_bounds(self):
        # Case 4: EP=32, home=8, M=4096, local routing + 1 cross-owner route.
        # Exact cap=32768 is infeasible under 256-row minimum transfer and must raise ValueError (not TypeError).
        # cap=78080 succeeds with peak 32769.
        src = np.zeros((32, 256), dtype=np.int64)
        for r in range(32):
            src[r, r * 8 : (r + 1) * 8] = 4096
        src[1, 8] -= 1
        src[1, 0] += 1

        with self.assertRaises(ValueError):
            plan_general_ep_v4_minimax(
                src,
                home_experts=8,
                replica_slots=8,
                max_recv_tokens=32768,
                quota_mode="locality",
            )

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
        # Case 5: EP=32, home=8, all tokens on experts 0..7, cap=78080 -> succeeds with peak 78080.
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


if __name__ == "__main__":
    unittest.main()
