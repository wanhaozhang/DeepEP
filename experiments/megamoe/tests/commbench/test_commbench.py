"""Run from the DeepEP root with python -B -m unittest experiments.megamoe.tests.commbench.test_commbench."""

import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from .__main__ import cases, describe, inputs, main, parser
from .plan import Case, Program, STAGES
from .evidence import measured
from .routes import EPS, MODELS, Routes, Shape, cut, peer_order, slices
from .verify import aggregate, check_plan, chunks

HERE = Path(__file__).resolve().parent


class Replay(unittest.TestCase):
    def test_hidden_override(self):
        args = parser().parse_args(["plan", "--hidden", "4096", "--stages", "dispatch,combine,x,dy,dx"])
        configs = cases(args)
        routes, _, meta = inputs(args, configs)
        s = routes.shape
        self.assertEqual(Shape(**meta["configs"][0]["shape"]), s)
        self.assertEqual(s.dims, (4096, 1792, 8, 256))
        self.assertEqual(routes.digest, Routes(Shape("p2small", 32), "balanced").digest)
        self.assertEqual([s.widths(k) for k in ("dispatch", "combine", "x", "dy", "dx")],
                         [(4256, 0), (8192, 0), (4096, 128), (4096, 128), (8192, 0)])
        check_plan(Program(configs[0], 0, routes))
        for h in (0, 999, 1152, 8448, True):
            with self.assertRaises(ValueError):
                Shape("p2small", 32, hidden=h)
        with self.assertRaises(ValueError):
            Case(s, pipe_layout="unpack")
        with self.assertRaises(ValueError):
            Case(Shape("p1", 32, hidden=8192), ("x",), x_source_bands=True, mx_packed=True, mx_unpack=True)
        with self.assertRaises(ValueError):
            Case(s, raw_bytes=1024)

    def test_rendezvous(self):
        from unittest.mock import Mock
        from .npu import init_gloo, node_identity, validate_nodes

        dist = Mock()
        init_gloo(dist, 3, 16, None)
        dist.FileStore.assert_not_called()
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "gloo")
            init_gloo(dist, 3, 16, path)
            dist.FileStore.assert_called_once_with(path, 16)
            self.assertEqual(dist.init_process_group.call_args.kwargs["rank"], 3)
        with self.assertRaises(ValueError):
            init_gloo(dist, 3, 16, "./not-shared")
        with patch.dict(os.environ, HCCL_IF_IP="192.0.2.1"):
            self.assertEqual(node_identity("hccl-ip"), "192.0.2.1")
        self.assertEqual(validate_nodes(["a"] * 8 + ["b"] * 8, 16), ["a", "b"])
        for hosts in (["a"] * 16, ["a", "b"] * 8):
            with self.assertRaises(ValueError):
                validate_nodes(hosts, 16)

    def test_local_expert_override(self):
        argv = ["plan", "--model", "p1", "--ep", "32"]
        args = parser().parse_args(argv)
        default, _, meta = inputs(args, cases(args))
        self.assertEqual(default.shape.dims, (7168, 2304, 6, 384))
        self.assertEqual(meta["configs"][0]["shape"], dict(name="p1", ep=32, tokens=4096))
        args = parser().parse_args(argv + ["--expert-per-rank", "6", "--sweep", "joint"])
        configs = cases(args)
        routes, _, meta = inputs(args, configs)
        s = routes.shape
        self.assertEqual((s.experts, s.dims, meta["routed_experts"]), (6, (7168, 2304, 6, 192), 192))
        self.assertTrue(all(Shape(**cfg["shape"]) == s for cfg in meta["configs"]))
        self.assertTrue(np.all(routes.totals == 4096))
        self.assertNotEqual(routes.digest, default.digest)
        check_plan(Program(Case(s, STAGES), 31, routes))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ids.npy"
            ids = routes.ids.reshape(32, 4096, 6).astype(np.int32)
            np.save(path, ids)
            self.assertEqual(Routes(s, "trace", path=path).digest, routes.digest)
            ids[0, 0, 0] = 192
            np.save(path, ids)
            with self.assertRaises(ValueError):
                Routes(s, "trace", path=path)

    def test_expert_override_guards(self):
        for value in (0, -1, True, 6.5, 129):
            with self.assertRaises(ValueError):
                Shape("p1", 32, expert_per_rank=value)
        self.assertEqual(Shape("p2small", 128, expert_per_rank=128).dims[3], 16384)
        for cmd in (["matrix"], ["plan", "--raw-bytes", "1024"]):
            with self.assertRaises(ValueError):
                cases(parser().parse_args(cmd + ["--expert-per-rank", "6"]))

    def test_all_shapes(self):
        for model, (_, _, k, total) in MODELS.items():
            for ep in EPS:
                s = Shape(model, ep)
                self.assertEqual(s.experts * ep, total)
                self.assertEqual(sorted(peer_order(ep - 1, ep)), list(range(ep)))
                p = Program(Case(s, STAGES), ep - 1, Routes(s))
                check_plan(p)
                rows = k * 4096 * (ep - 8) // ep
                for stage, record in p.summary()["stages"].items():
                    self.assertEqual(record["rows"], rows)
                    self.assertEqual(record["six_bytes"] + record["two_bytes"], rows * sum(s.widths(stage)))
                    self.assertEqual(record["wqe"], rows * (2 if stage in ("dy", "x") else 1))
                self.assertEqual(sorted(p.qps), list(range(32)))

    def test_reference_dispatch(self):
        s = Shape("p2small", 32)
        r = Routes(s)
        self.assertEqual(Case(s).params("dispatch"), (6, 128, 128))
        self.assertEqual(Case(s, groups=6).params("dispatch"), Case(s).params("dispatch"))
        edges = cases(parser().parse_args(["plan", "--stages", "dispatch,combine", "--sweep", "edges"]))
        self.assertEqual(len({(c.params("dispatch"), c.params("combine")) for c in edges}), 1)
        for ep in EPS:
            for tokens in (4096, 8192):
                p1, p2 = Shape("p1", ep, tokens), Shape("p2small", ep, tokens)
                fixed = ep == 16 and tokens == 4096
                self.assertEqual(p1.forward_budget, (4, 0) if fixed else (8, 4))
                self.assertEqual(p2.forward_budget, (8, 0) if fixed else (16, 8))
                self.assertEqual(Case(p1).params("dispatch"), (6, 48, 48) if fixed else (6, 64, 64))
                self.assertEqual(Case(p2).params("dispatch"), (6, 64, 64) if fixed else (6, 128, 128))
        sweep = cases(parser().parse_args(["plan", "--sweep", "window"]))
        settings = [c.params("dispatch") for c in sweep]
        self.assertEqual(len(settings), len(set(settings)))
        self.assertIn((6, 24, 24), settings)
        self.assertIn(Case(s).params("dispatch"), settings)
        for groups, turn, win, expected in [
            (6, 24, 24, 1195),
            (6, 24, 48, 1171),
            (6, 48, 24, 1152),
            (6, 48, 48, 690),
            (8, 64, 64, 384),
            (12, 96, 96, 427),
        ]:
            p = Program(Case(s, groups=groups, turn=turn, window=win), 0, r)
            info = p.summary()["stages"]["dispatch"]
            self.assertEqual(info["quiet"], expected)
            self.assertEqual(info["bytes"], 92012544)
            self.assertEqual(sum(n * count for n, count in info["window_histogram"].items()), 24576)

    def test_native_round_budget(self):
        # Identical native widths can have different GMM2 rounding and caps.
        for h, f, k, total, budget, win in [
            (4096, 1024, 8, 256, (8, 0), 64),   # No saved GMM1 or GMM2 round
            (3584, 1024, 8, 256, (16, 8), 128),  # Saves one GMM2 round
            (3584, 512, 8, 256, (16, 0), 48),   # Doubling exceeds 128 rows
            (3584, 1792, 8, 192, (6, 0), 48),   # No nominal divisor
        ]:
            with patch.dict(MODELS, custom=(h, f, k, total)):
                s = Shape("custom", 32)
                self.assertEqual(s.forward_budget, budget)
                self.assertEqual(Case(s).params("dispatch"), (6, win, win))

    def test_fragmented_rank_budget(self):
        for total in range(1, 145):
            counts = [0, total * 256 - 1]
            for policy, step in (("edge", 8), ("extra-round", 12)):
                widths = [len(w) for w in slices(counts, 16, edge_groups=8, policy=policy, jobs=7)]
                tail_wave = 2 + max(0, total - 32) // step
                expected = [8 if w < 2 or w >= tail_wave else step for w in range(len(widths))]
                self.assertEqual(widths, expected[:-1] + [total - sum(expected[:-1])])
                self.assertLessEqual(widths[-1], expected[-1])
        # Zero-row experts do not make a rank fragmented.
        for policy in ("edge", "extra-round"):
            waves = slices([0, 48 * 256], 16, edge_groups=8, policy=policy, jobs=7)
            self.assertEqual([len(w) for w in waves], [8, 8, 16, 8, 8])

    def test_automatic_and_explicit_waves(self):
        for name, edge, middle_c in [("p1", 4, 8), ("p2small", 8, 12)]:
            s = Shape(name, 32)
            for mode in ("balanced", "random"):
                r = Routes(s, mode)
                for policy in ("edge", "extra-round"):
                    auto = Program(Case(s, STAGES, wave_policy=policy), 2, r)
                    check_plan(auto)
                    expected = edge * 2 if mode == "balanced" else edge if policy == "edge" else middle_c
                    self.assertEqual(auto.channels[0].groups[:3], [edge, edge, expected])
                    self.assertEqual(auto.channels[0].groups, auto.channels[1].groups)
                    np.testing.assert_array_equal(auto.channels[0].peers, auto.channels[1].peers)
                    for ch in auto.channels[2:]:
                        self.assertEqual(ch.groups[0], 10 if name == "p2small" else 8)
        r = Routes(s)
        for args, sizes, quiet in [
            ([], [8, 8] + [16] * 6 + [8, 8], 240),
            (["--groups", "16"], [16] * 8, 192),
            (["--groups", "8", "--turn", "64", "--window", "64"], [8] * 16, 384),
            (["--groups", "6", "--turn", "24", "--window", "24"], [6] * 21 + [2], 1195),
        ]:
            c = cases(parser().parse_args(["plan", "--ep", "32", "--wave-policy", "extra-round"] + args))[0]
            stats = Program(c, 0, r).summary()["stages"]["dispatch"]
            self.assertEqual((stats["groups"], stats["quiet"]), (sizes, quiet))

    def test_owner_peaks(self):
        s = Shape("p2small", 16)
        r = Routes(s)
        for groups, window, rows, quiet, submits in [(6, 48, 848, 21, 143), (8, 64, 512, 8, 88)]:
            p = Program(Case(s, groups=groups, window=window, turn=window), 0, r)
            info = p.summary()["stages"]["dispatch"]
            self.assertEqual(info["max_owner_rows"], rows)
            self.assertEqual(info["max_owner_quiet"], quiet)
            self.assertEqual(info["max_owner_submits"], submits)
            self.assertEqual(info["max_owner_rows_over_mean"], rows / 512)
            self.assertEqual(info["rows_per_quiet"], info["rows"] / info["quiet"])
            avg = describe(Case(s, groups=groups, window=window, turn=window), r, None, 0)["rank_mean"]["dispatch"]
            self.assertEqual(avg["max_owner_rows_over_mean"], rows / 512)
            self.assertEqual(avg["rows_per_quiet"], info["rows_per_quiet"])

        # Combine limits a PUT window per peer; x uses two WQEs per row.
        # Recount each stage separately from the encoded device commands.
        p = Program(Case(s, ("dispatch", "combine", "x"), groups=6), 0, Routes(s, "random"))
        stats = p.summary()["stages"]
        bounds, ops, *_ = p.encode()
        for stage, ch in enumerate(p.channels):
            lanes = []
            for lo, hi in zip(bounds, bounds[1:]):
                segs = ops[lo:hi]
                sizes = segs[segs[:, 2] == sum(len(c.indices) for c in p.channels[:stage]), 12]
                lanes.append((
                    sum(map(int, sizes)),
                    np.count_nonzero(sizes == 0),
                    sum((int(n) * (2 if ch.stage == "x" else 1) + ch.batch - 1) // ch.batch for n in sizes),
                ))
            info = stats[ch.stage]
            peaks = tuple(info[k] for k in ("max_owner_rows", "max_owner_quiet", "max_owner_submits"))
            self.assertEqual(peaks, tuple(map(max, zip(*lanes))))

    def test_inactive_owners_in_mean(self):
        p = Program(Case(Shape("p1", 16), raw_bytes=1024, rows=256, plane="two"), 0)
        info = p.summary()["stages"]["dispatch"]
        self.assertEqual(info["max_owner_rows"], 32)
        self.assertEqual(info["max_owner_rows_over_mean"], 4)

    def test_route_conservation(self):
        self.assertEqual(cut([0, 2, 4, 7], 8), [0, 2, 3, 3])
        s = Shape("p2small", 16)
        for mode in ("random", "fixed", "expert_hot", "rank_hot", "node_hot"):
            r = Routes(s, mode, seed=71)
            for rank in (0, 15):
                expected = np.flatnonzero((r.ids // s.experts).ravel() == rank)
                for groups in (4, 6, 12):
                    ids, waves = r.layout(rank, groups)
                    np.testing.assert_array_equal(np.sort(ids), expected)
                    self.assertEqual(sum(t[2] for w in waves for t in w), expected.size)
            check_plan(Program(Case(s, ("dispatch", "combine")), 0, r))

    def test_exact_routes_empty_and_overload(self):
        s = Shape("p1", 16)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "topk.npy"
            ids = np.broadcast_to(np.arange(6), (16, 4096, 6))
            np.save(path, ids)
            routes = Routes(s, "trace", path=path)
            p = Program(Case(s), 1, routes)
            self.assertEqual(p.summary()["payload_bytes"], 0)
            info = p.summary()["stages"]["dispatch"]
            for k in ("max_owner_rows", "max_owner_quiet", "max_owner_submits"):
                self.assertEqual(info[k], 0)
            self.assertIsNone(info["max_owner_rows_over_mean"])
            self.assertIsNone(info["rows_per_quiet"])
            check_plan(p)
            np.save(path, ids * 0)
            with self.assertRaises(ValueError):
                Routes(s, "trace", path=path)

    def test_timer(self):
        s = Shape("p2small", 32)
        r = Routes(s)
        c = Case(s, ("combine",), groups=6)  # Historical six-group Timer trace.
        t = {
            "0": {
                "meta": {"world_size": 32, "shape": dict(M=4096, H=3584, F=1792, topk=8, experts_per_rank=8)},
                "waves": [
                    dict(wave=i, groups=n, rows=n * 256, combine_start=300 + i * 10)
                    for i, n in enumerate([6] * 21 + [2])
                ],
            }
        }
        p = Program(c, 0, r, t)
        self.assertEqual(min(o.ns for lane in p.lanes for o in lane if o.count), 300000)
        t["0"]["waves"][0]["rows"] -= 1
        with self.assertRaises(ValueError):
            Program(c, 0, r, t)

    def test_mx_sweep(self):
        s = Shape("p2small", 32)
        r = Routes(s)
        for stage in ("x", "dy"):
            args = parser().parse_args(["plan", "--stages", stage, f"--{stage}-source-bands", "--sweep", "mx", "--reverse"])
            sweep = cases(args)
            self.assertEqual(sweep[4:], sweep[:4][::-1])
            for i, c in enumerate(sweep[:4]):
                self.assertEqual(c.params(stage), (64 if i == 1 else 32, 128, 0))
                self.assertEqual((c.mx_packed, c.mx_unpack), (i >= 2, i == 3))
                p = Program(c, 5, r)
                check_plan(p)
                stats = p.summary()["stages"][stage]
                self.assertEqual((stats["rows"], stats["bytes"], stats["quiet"]), (24576, 90832896, 192))
                self.assertEqual(stats["wqe"], 49152 if i < 2 else 24576)
                self.assertEqual(stats["submits"], 1536 if i == 0 else 768)
                self.assertEqual(stats["window_histogram"], {128: 192})
                self.assertEqual(stats["six_bytes"], 3 * stats["two_bytes"])
                self.assertEqual(stats.get("local_unpack_bytes", 0), 2 * stats["bytes"] if i == 3 else 0)
                self.assertEqual(p.encode()[3], r.maximum * 3696 * (2 if i == 3 else 1))
        pressure = Case(s, ("x",))
        self.assertEqual(pressure.params("x"), (32, 64, 0))
        self.assertEqual(Program(pressure, 5, r).summary()["stages"]["x"]["rows_per_quiet"], 8)

    def test_packet_matrix_scope(self):
        for flags in ("--sweep pipe", "--pipe-layout unpack", "--stages x --x-source-bands --owner-xor4",
                      "--stages dy --dy-source-bands --owner-xor4 --sweep pipe"):
            with (
                self.subTest(flags=flags),
                patch("sys.argv", ["commbench", "matrix", *flags.split()]),
                patch("builtins.print") as output,
            ):
                main()
                output.assert_called_once()
                shape, _ = json.loads(output.call_args.args[0])
                self.assertEqual(shape, dict(name="p2small", ep=32, tokens=4096))

    def test_pipe_default_schedule_and_legacy_metadata(self):
        for flags in ([], ["--stages", "dy", "--dy-source-bands"]):
            args = parser().parse_args(["plan", *flags])
            _, _, meta = inputs(args, cases(args))
            self.assertFalse({"x_source_bands", "mx_packed", "mx_unpack", "pipe_layout", "owner_xor4"}
                             & meta["configs"][0].keys())
        r = Routes(Shape("p2small", 32), "random")
        auto = Program(Case(r.shape), 0, r)
        self.assertEqual(max(auto.channels[0].groups), 12)
        for flags, width in [([], 12), (["--groups", "16", "--edge-groups", "8"], 16)]:
            for case in cases(parser().parse_args(["plan", "--sweep", "pipe", *flags])):
                p = Program(case, 0, r)
                self.assertEqual(max(p.channels[0].groups), width)
                self.assertEqual(case.params("dispatch"), (6, 128, 128))
                if width == 12:
                    self.assertEqual(p.lanes, auto.lanes)

    def test_pipe_sweeps(self):
        s = Shape("p2small", 32)
        routes = Routes(s, "random")
        for stage in ("dispatch", "x", "dy"):
            bands = [] if stage == "dispatch" else [f"--{stage}-source-bands"]
            arg = ["plan", "--stages", stage, "--sweep", "pipe", "--reverse"] + bands
            sweep = cases(parser().parse_args(arg))
            mid = len(sweep) // 2
            self.assertEqual(sweep[mid:], sweep[:mid][::-1])
            self.assertEqual([x.pipe_layout for x in sweep[:mid]], (["off"] if bands else []) + ["pure", "unpack"])
            pure, unpack = [Program(c, 17, routes) for c in sweep[mid-2:mid]]
            self.assertEqual(pure.lanes, unpack.lanes)
            check_plan(unpack)
            _, ops, ids, loc, sym = unpack.encode()
            width, out = (3712, 3696) if bands else (3744, 3952)
            self.assertEqual((loc, sym), ((width + out) * routes.maximum, width * s.tokens))
            np.testing.assert_array_equal(ops[1::2, 11], ops[::2, 11])
            np.testing.assert_array_equal(ops[1::2, 13], ops[::2, 12])
            self.assertTrue(np.all(ops[::2, 7] == 0) and np.all(ops[1::2, 7] == 3))
            self.assertTrue(np.all(ops[:, 5] == width) and np.all(ops[:, 6] == 0))
            self.assertTrue(np.all(ops[::2, 11] + ops[::2, 12] <= routes.maximum))
            if bands:
                swap = Program(cases(parser().parse_args(arg + ["--owner-xor4"]))[mid-1], 17, routes)
                self.assertEqual(swap.qps, unpack.qps)
                self.assertEqual(swap.lanes, [unpack.lanes[i ^ 4] for i in range(32)])
                check_plan(swap)
            else:
                np.testing.assert_array_equal(ids[:len(ids)//2], ids[len(ids)//2:] // 8)
            summary = unpack.summary()["stages"][stage]
            self.assertEqual(summary["local_unpack_bytes"], summary["rows"] * (width + out))
            # The complete packet including scale padding is preserved. The final scale plane
            # must omit that padding, and metadata uses slot bits from the source token.
            footprint = [0, 0]
            for _, symmetric, offset, block in chunks(unpack, 3):
                self.assertTrue(block.flags.c_contiguous)
                footprint[symmetric] += block.nbytes
                if symmetric:
                    continue
                if offset < routes.maximum * width:
                    packet = block
                    start = offset // width
                elif block.shape[1] == 448:
                    np.testing.assert_array_equal(block, packet[:, :448])
                elif block.shape[1] == 14:
                    np.testing.assert_array_equal(block, packet[:, 448:462])
                else:
                    meta = block.view(np.uint32)
                    np.testing.assert_equal(meta[:, 4:], 0xA5A5A5A5)
                    rows = np.flatnonzero(packet[:, 0] != 0xA5A5A5A5A5A5A5A5)
                    self.assertTrue(np.all(meta[np.setdiff1d(np.arange(len(meta)), rows)] == 0xA5A5A5A5))
                    peer, token, slot, weight = meta[rows, :4].T
                    np.testing.assert_equal(peer, unpack.channels[0].peers[start + rows])
                    np.testing.assert_equal(token, unpack.channels[0].indices[start + rows])
                    np.testing.assert_equal(weight, 3 << 24 | peer << 18 | token << 3 | slot)
                    self.assertTrue(np.all(routes.ids[peer, token * 8 + slot] // 8 == 17))
            self.assertEqual(footprint, [loc, sym])

    def test_pipe_guards(self):
        for invalid in [["--ep", "16"], ["--model", "p1"], ["--stages", "x"], ["--stages", "combine"],
                        ["--owner-xor4"], ["--stages", "dy", "--dy-source-bands", "--mx-packed"],
                        ["--raw-bytes", "2048"], ["--sweep", "pipe"]]:
            with self.assertRaises(ValueError):
                cases(parser().parse_args(["plan", "--pipe-layout", "unpack"] + invalid))

    def test_x_prefetch_tail(self):
        for ep in (16, 32):
            s = Shape("p2small", ep, 8192)
            r = Routes(s, "expert_hot")
            rank = 0
            c = Case(s, ("x",), x_source_bands=True)
            p = Program(c, rank, r)
            check_plan(p)
            hist = p.summary()["stages"]["x"]["window_histogram"]
            self.assertGreater(hist[256], 0)
            for owner, lane in enumerate(p.lanes):
                peer, member = divmod(owner, 32 // ep)
                actual = []
                for op, fence in zip(lane[::2], lane[1::2], strict=True):
                    self.assertEqual((op.peer, fence.peer, fence.count), (peer, peer, 0))
                    actual.append((op.wave, op.first, op.count))
                expected = []
                if peer // 8 != rank // 8:
                    for e in range(s.experts):
                        lo = int(r.offsets[e] + r.counts[:peer, e].sum())
                        n = int(r.counts[peer, e])
                        split = (n + 1) // 2 if ep == 16 else n
                        offset = member * split
                        begin, end = lo + offset, lo + min(n, offset + split)
                        if begin < end:
                            expected.append((e, begin, min(128, end - begin)))
                            for start in range(begin + 128, end, 256):
                                expected.append((e, start, min(256, end - start)))
                self.assertEqual(actual, expected)

    def test_mx_guards(self):
        args = ["plan", "--stages", "x", "--x-source-bands"]
        for flags in [
            ["--ep", "128"], ["--timing", "none"], ["--gap-us", "1"], ["--dy-source-bands"],
            ["--stages", "x,dy"], ["--submit", "65"], ["--submit", "63"], ["--mx-unpack"],
            ["--mx-packed", "--submit", "64"], ["--sweep", "mx", "--submit", "32"],
        ]:
            with self.assertRaises(ValueError):
                cases(parser().parse_args(args + flags))
        for flags in (["--mx-packed"], ["--sweep", "mx"], ["--stages", "x", "--submit", "64"]):
            with self.assertRaises(ValueError):
                cases(parser().parse_args(["plan"] + flags))

    def test_mx_unpack_payload(self):
        s = Shape("p2small", 32)
        c = Case(s, ("x",), x_source_bands=True, mx_packed=True, mx_unpack=True)
        p = Program(c, 0, Routes(s))
        _, table, _, size, _ = p.encode()
        np.testing.assert_array_equal(table[1::2, 11], table[::2, 11])
        np.testing.assert_array_equal(table[1::2, 13], table[::2, 12])
        self.assertTrue(np.all(table[1::2, 7] == 2))
        h = s.dims[0]
        seen = 0
        for src, sym, offset, block in chunks(p, 3):
            if src or sym:
                continue
            if offset < size // 2:
                packet = block
                row = offset // (h + h // 32)
            elif block.shape[1] == h // 8:
                self.assertEqual(offset, size // 2 + row * h)
                np.testing.assert_array_equal(block, packet[:, : h // 8])
            else:
                self.assertEqual(offset, size // 2 + p.channels[0].local_rows * h + row * (h // 32))
                np.testing.assert_array_equal(block, packet[:, h // 8 :])
            self.assertTrue(block.flags.c_contiguous)
            seen += block.nbytes
        self.assertEqual(seen, size)

    def test_dy_source_sweep(self):
        s = Shape("p2small", 32)
        r = Routes(s)
        args = ["plan", "--ep", "32", "--stages", "dy", "--dy-source-bands"]
        default = cases(parser().parse_args(args))[0]
        self.assertEqual((default.dy_map_rows, default.params("dy")), (128, (32, 128, 0)))
        sweep = cases(parser().parse_args(args + ["--sweep", "dy", "--reverse"]))
        self.assertEqual(sweep[4:], sweep[:4][::-1])
        self.assertEqual([(c.dy_map_rows, c.window) for c in sweep[:4]], [(96, 64), (96, 128), (128, 64), (128, 128)])
        legacy = cases(parser().parse_args(args + ["--dy-map-rows", "96", "--window", "64"]))[0]
        self.assertEqual(legacy, sweep[0])
        self.assertEqual(Program(default, 5, r).summary(), Program(sweep[3], 5, r).summary())
        pressure = Program(Case(s, ("dy",)), 5, r)
        self.assertEqual(pressure.case.params("dy"), (32, 64, 0))
        self.assertEqual(pressure.summary()["stages"]["dy"]["rows_per_quiet"], 8)
        expected = [(384, 576, {64: 192, 32: 384}), (384, 384, {96: 192, 32: 192}),
                    (192, 384, {64: 384}), (192, 192, {128: 192})]
        digests = set()
        for c, (copies, quiet, histogram) in zip(sweep[:4], expected):
            p = Program(c, 5, r)
            check_plan(p)
            digests.add(signature(p))
            np.testing.assert_array_equal(p.channels[0].indices, pressure.channels[0].indices)
            info = p.summary()["stages"]["dy"]
            self.assertEqual((info["rows"], info["wqe"], info["submits"]), (24576, 49152, 1536))
            self.assertEqual((info["source_map_batches"], info["quiet"]), (copies, quiet))
            self.assertEqual(info["window_histogram"], histogram)
            self.assertEqual(info["six_bytes"], 3 * info["two_bytes"])
            for owner, lane in enumerate(p.lanes):
                self.assertEqual(p.qps[owner], (owner & ~3) | ((owner + 3 - 5) % 4))
                self.assertTrue(all(op.peer == owner for op in lane))
        self.assertEqual(len(digests), 1)  # Same addresses, peer, QP and WQE order.

    def test_dy_bands_tail_and_ownership(self):
        for ep in (16, 32):
            s = Shape("p2small", ep, 8192)
            r = Routes(s, "random")
            rank = ep - 2  # A non-identity rank for the 24:8 QP rotation.
            c = Case(s, ("dy",), dy_source_bands=True, dy_map_rows=128, window=128)
            p = Program(c, rank, r)
            check_plan(p)
            base = rank * s.experts
            starts = r.offsets[base : base + s.experts + 1] - r.offsets[base]
            parts = 32 // ep
            for owner, lane in enumerate(p.lanes):
                peer, member = divmod(owner, parts)
                self.assertEqual([op.wave for op in lane], sorted(op.wave for op in lane))
                self.assertEqual(p.qps[owner], (owner & ~3) | ((owner + 3 - rank) % 4))
                for op, fence in zip(lane[::2], lane[1::2], strict=True):
                    self.assertEqual((op.peer, fence.peer, fence.count), (peer, peer, 0))
                    self.assertTrue(0 < op.count <= 128)
                    e = int(starts.searchsorted(op.first, side="right")) - 1
                    row = op.first - starts[e]
                    self.assertEqual(row // 256, (row + op.count - 1) // 256)
                    counts = r.counts[:, base + e]
                    lo = counts[:peer].sum()
                    hi = lo + counts[peer]
                    if parts == 2:
                        mid = (lo + hi + 1) // 2
                        lo, hi = (mid, hi) if member else (lo, mid)
                    self.assertTrue(lo <= row and row + op.count <= hi)
            original = Program(Case(s, ("dy",), dy_source_bands=True, dy_map_rows=96, window=64), rank, r)
            self.assertEqual(signature(original), signature(p))

    def test_dy_bands_limits(self):
        args = ["plan", "--stages", "dy", "--dy-source-bands"]
        for flags in (["--ep", "64"], ["--stages", "x,dy"], ["--gap-us", "1"], ["--groups", "8"],
                      ["--timing", "timing.json"], ["--window", "129"], ["--sweep", "dy", "--window", "64"]):
            with self.assertRaises(ValueError):
                cases(parser().parse_args(args + flags))
        with self.assertRaises(ValueError):
            cases(parser().parse_args(["plan", "--stages", "dy", "--dy-map-rows", "128"]))
        s = Shape("p2small", 16)
        p = Program(Case(s, ("dy",), dy_source_bands=True), 0, Routes(s))
        self.assertEqual(p.summary()["stages"]["dy"]["window_histogram"], {64: 256})

    def test_edge_budgets(self):
        s = Shape("p2small", 32, 8192)
        r = Routes(s)
        p = Program(Case(s, ("dispatch", "combine"), groups=8, head=4, tail=4), 17, r)
        check_plan(p)
        for ch in p.channels:
            self.assertEqual(ch.groups, [4] + [8] * 31 + [4])
            self.assertEqual(len(ch.indices), 65536)

    def test_joint_schedule(self):
        configs = cases(parser().parse_args(["plan", "--ep", "32", "--sweep", "joint", "--reverse"]))
        self.assertEqual(configs[:5], configs[5:][::-1])
        r = Routes(configs[0].shape)
        for c, expected in zip(configs[:5], [690, 384, 427, 192, 240], strict=True):
            p = Program(c, 0, r)
            check_plan(p)
            v = p.summary()["stages"]["dispatch"]
            self.assertEqual(v["quiet"], expected)
            self.assertEqual(v["rows"], 24576)
            self.assertEqual(c.params("dispatch"), (6, 8 * c.groups, 8 * c.groups))
        self.assertEqual(v["groups"], [8, 8] + [16] * 6 + [8, 8])
        self.assertEqual(v["window_histogram"], {64: 96, 128: 144})
        self.assertEqual(v["submits"], 4224)

    def test_edge_threshold_and_tail_rows(self):
        def sizes(total):
            return [len(w) for w in slices([total * 256], 16, edge_groups=8)]

        self.assertEqual(sizes(0), [])
        self.assertEqual(sizes(5), [5])
        self.assertEqual(sizes(47), [8] * 5 + [7])
        self.assertEqual(sizes(48), [8, 8, 16, 8, 8])
        waves = list(slices([257, 0, 769, 257], 4, edge_groups=2, edge_waves=1))
        self.assertEqual([len(w) for w in waves], [2, 4, 2])
        self.assertEqual([w[-1][2] for w in waves], [1, 1, 1])

    def test_segmented_random(self):
        s = Shape("p2small", 32)
        r = Routes(s, "random")
        for rank in (0, 17, 31):
            keys, waves = r.layout(rank, 16, edge_groups=8)
            expected = np.flatnonzero((r.ids // s.experts).ravel() == rank)
            np.testing.assert_array_equal(np.sort(keys), expected)
            p = Program(Case(s, ("dispatch", "combine"), groups=16, edge_groups=8, turn=128), rank, r)
            check_plan(p)
            dispatch, combine = p.channels
            self.assertEqual(dispatch.groups, [len(w) for w in waves])
            self.assertEqual(dispatch.groups, combine.groups)
            np.testing.assert_array_equal(dispatch.peers, combine.peers)
            np.testing.assert_array_equal(dispatch.indices, combine.indices // s.dims[2])
            self.assertEqual(sorted(p.qps), list(range(32)))

    def test_dispatch_same_peer_expert_boundary(self):
        s = Shape("p2small", 32)
        # Destination 0 only receives source 8. Its first owner's 32 rows
        # cross from expert 0 to expert 1 after 17 rows, requiring two GETs.
        ids = np.broadcast_to(np.arange(8, 16, dtype=np.uint16), (32, 4096, 8)).copy()
        ids[8, :17, 0] = 0
        ids[8, 17:1024, 0] = 1
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "ids.npy"
            np.save(path, ids)
            p = Program(Case(s, groups=16, edge_groups=8, turn=128, window=128), 0, Routes(s, "trace", path=path))
            check_plan(p)
            self.assertEqual(p.summary()["stages"]["dispatch"]["window_histogram"], {17: 1, 15: 1, 32: 31})

    def test_partial_wave_owner_rotation(self):
        s = Shape("p2small", 32)
        # Only source 8 sends to rank 0. Its two waves contain 257 and 293 rows.
        other = np.arange(4096 * 8, dtype=np.uint16).reshape(4096, 8) % 248 + 8
        ids = np.broadcast_to(other, (32, 4096, 8)).copy()
        ids[8, :257, 0] = 0
        ids[8, 257:550, 0] = 1
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "ids.npy"
            np.save(path, ids)
            r = Routes(s, "trace", path=path)
        args = ["plan", "--stages", "dispatch,combine", "--groups", "2"]
        a, b = [cases(parser().parse_args(args + extra))[0] for extra in ([], ["--rotate-partial-waves"])]
        old, new = Program(a, 0, r), Program(b, 0, r)
        check_plan(old)
        check_plan(new)
        self.assertEqual(old.qps, new.qps)
        # For owner 4, W1 maps to job 6. Subtract the cumulative prefix
        # 257 % 32 before splitting 293 = 9 * 32 + 5 into contiguous jobs.
        def gets(p):
            return [(o.first, o.count) for o in p.lanes[4] if o.channel == 0 and o.count]

        self.assertEqual(gets(old), [(33, 8), (287, 10)])
        self.assertEqual(gets(new), [(41, 8), (307, 9)])
        for x, y in zip(old.lanes, new.lanes):
            self.assertEqual([o for o in x if o.channel == 1], [o for o in y if o.channel == 1])
        balanced = Routes(s)
        self.assertEqual(Program(a, 2, balanced).lanes, Program(b, 2, balanced).lanes)

    def test_invalid(self):
        for opts in (
            dict(window=0),
            dict(submit=33),
            dict(raw_bytes=16),
            dict(turn=300),
            dict(stages=("dy",), submit=3),
            dict(stages=("combine",), rotate_partial_waves=True),
            dict(raw_bytes=1024, rotate_partial_waves=True),
            dict(raw_bytes=1024, hop=2),
            dict(groups=16, edge_groups=8, tail=4),
            dict(groups=16, edge_groups=8, head=4),
            dict(groups=8, edge_groups=8),
            dict(groups=16, edge_groups=8, edge_waves=0),
            dict(groups=16, edge_groups=8, stages=("x",)),
            dict(edge_waves=3),
        ):
            with self.assertRaises(ValueError):
                Case(Shape("p1", 16), **opts)

    def test_payload_oracle(self):
        c = Case(Shape("p1", 16), ("dispatch", "combine"), raw_bytes=64, rows=96, pack=4)

        def get(rank, nonce):
            return {(src, sym): b for src, sym, _, b in chunks(Program(c, rank), nonce)}

        a, b = get(0, 1), get(8, 1)
        for put in (True, False):
            np.testing.assert_array_equal(a[True, not put], b[False, put])
            self.assertFalse(np.array_equal(a[True, not put], get(8, 2)[False, put]))

    def test_aggregate(self):
        data = [dict(rank=r, verified=True, qp_routes=256, payload_bytes=150000, us=[10, 10, 10]) for r in range(16)]
        data[5]["us"][0] = 15
        data[8]["us"][1] = 20
        result = aggregate(data, 16)
        self.assertEqual((result["p50_us"], result["p95_us"], result["effective_GBps_per_rank"]), (15, 20, 10))
        doc = dict(
            schema="commbench/1",
            status="device_verified",
            loops=3,
            route_sha256=None,
            traffic="synthetic",
            release="unpaced",
            configs=[dict(shape=dict(ep=16))],
            results=[dict(ranks=data, aggregate=result)],
        )
        self.assertEqual(list(measured(doc))[0]["rank_max_us"], [15, 20, 10])
        with self.assertRaises(ValueError):
            list(measured(dict(doc, status="cpu_plan")))
        with self.assertRaises(ValueError):
            list(measured(dict(doc, loops=4)))
        with self.assertRaises(ValueError):
            aggregate(data[:-1], 16)


def compile_mock(directory):
    home = Path(directory)
    for name in ("probe.cpp", "host_mock.cpp"):
        shutil.copyfile(HERE / name, home / name)
    if shutil.which("g++") or shutil.which("clang++"):
        cmd = [shutil.which("g++") or "clang++", "-O2", "-std=c++17", "host_mock.cpp", "-o", "test.exe"]
    elif os.environ.get("ZIG_EXE"):
        cmd = [os.environ["ZIG_EXE"], "c++", "-O2", "-std=c++17", "host_mock.cpp", "-o", "test.exe"]
    elif os.name == "nt":
        scripts = sorted(
            Path(os.environ["ProgramFiles"]).glob("Microsoft Visual Studio/*/*/VC/Auxiliary/Build/vcvars64.bat")
        )
        if not scripts and not shutil.which("cl"):
            raise unittest.SkipTest("no host C++17 compiler")
        init = "" if shutil.which("cl") else f'call "{scripts[-1]}" >nul || exit /b 1\n'
        (home / "test.cmd").write_text(init + "cl /nologo /EHsc /std:c++17 /utf-8 /O2 host_mock.cpp /Fe:test.exe\n")
        cmd = ["cmd.exe", "/d", "/c", "test.cmd"]
    else:
        raise unittest.SkipTest("no host C++17 compiler")
    subprocess.run(cmd, cwd=directory, check=True, env=dict(os.environ, TMP=directory, TEMP=directory), timeout=90)
    return home / "test.exe"


def signature(p):
    # Independent reconstruction from channel semantics (no encoded ABI fields).
    bases, loc, sym = [], 0, 0
    for c in p.channels:
        bases.append((loc, sym))
        loc += c.local_rows * (c.width + c.scale)
        sym += c.sym_rows * (c.width + c.scale)
    digest = 0
    for owner, lane in enumerate(p.lanes):
        for op in lane:
            c = p.channels[op.channel]
            for i in range(op.first, op.first + op.count):
                local_base, remote_base = bases[op.channel]
                for width in (c.width, c.scale):
                    if not width:
                        continue
                    x = local_base + i * width
                    y = remote_base + int(c.indices[i]) * width
                    digest = (digest * 131 + x + 3 * y + 7 * op.peer + 11 * p.qps[owner] + 13 * width + c.put) % 2**64
                    local_base += width * c.local_rows
                    remote_base += width * c.sym_rows
    return digest


class DeviceLoop(unittest.TestCase):
    def test_recorded_wqes(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = compile_mock(tmp)
            for ep, stages, opts in [
                (16, ("dispatch", "combine"), dict(raw_bytes=4096, pack=4, plane="two")),
                (32, ("combine",), dict(gap_us=3.5)),
                (32, ("dispatch",), dict(groups=16, edge_groups=8, turn=128, window=128)),
                (32, ("dy",), dict(dy_source_bands=True, dy_map_rows=128, window=128)),
                (32, ("x",), dict(x_source_bands=True, submit=64)),
                (32, ("x",), dict(x_source_bands=True, mx_packed=True)),
                (32, ("dy",), dict(dy_source_bands=True, mx_packed=True, mx_unpack=True)),
                (32, ("dispatch",), dict(pipe_layout="unpack")),
                (32, ("x",), dict(x_source_bands=True, pipe_layout="unpack", owner_xor4=True)),
                (32, ("dy",), dict(dy_source_bands=True, pipe_layout="unpack")),
                (64, ("dispatch",), dict(window=48, turn=24, submit=12)),
                (128, ("dy", "x", "dx"), {}),
            ]:
                s = Shape("p2small" if ep < 64 else "p1", ep, 8192 if ep == 128 else 4096)
                c = Case(s, stages, **opts)
                routing = "random" if ep == 128 or c.pipe_layout != "off" else "balanced"
                p = Program(c, ep - 1, None if c.raw_bytes else Routes(s, routing))
                check_plan(p)
                bounds, ops, ids, loc, sym = p.encode()
                header = struct.pack("<6I", ep, p.rank, loc, sym, ops.size, ids.size)
                blob = header + bounds.tobytes() + ops.tobytes() + ids.tobytes()
                got = subprocess.check_output([str(binary)], input=blob, timeout=30)
                stats = p.summary()["stages"].values()
                expected = [sum(a[k] for a in stats) for k in ("bytes", "wqe", "submits", "quiet")]
                self.assertEqual(list(map(int, got.split())), expected + [signature(p)])


if __name__ == "__main__":
    unittest.main()
