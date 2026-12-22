"""CPU regression tests for replay accounting, with no wheel or devices."""
from collections import defaultdict
import unittest

from .__main__ import summarize
from .traffic import overlap, owner, placement, prefetch


def event(name, tag, start, **fields):
    task = dict(expert_id=0, row_start=0, row_count=128, n_start=0, n_count=256,
                k_count=256, peer_rank=1, task_flags=tag)
    task.update(fields)
    return dict(name=name, task=task, core_id=1, group_id=0, start_cycle=start, end_cycle=start+1)


class TestReplay(unittest.TestCase):
    def test_same_rank_pairs(self):
        ranks = [dict(kernel_ms=dict(forward=[4, 1], backward=[1, 4])),
                 dict(kernel_ms=dict(forward=[1, 4], backward=[3, 1]))]
        cfg = dict(seq=4096, hidden=3584, ffn=1792, topk=8)
        summary = summarize(ranks, cfg, 864)
        self.assertEqual(summary["paired"]["p50_ms"], 5)
        self.assertEqual(summary["backward"]["p50_ms"], 3.5)
        self.assertAlmostEqual(summary["paired"]["mfu_pct"], 3*4/5*summary["forward"]["mfu_pct"])
        ranks[0]["kernel_ms"]["forward"].pop()
        with self.assertRaisesRegex(ValueError, "sample counts"):
            summarize(ranks, cfg, 864)

    def test_guest_without_rows(self):
        copies = [[1], [0]]
        ranks = [dict(replica_copies=copies, physical_slot_counts=[6, n]) for n in (2, 0)]
        result = placement(ranks, 1)
        self.assertEqual(result, [{0: []}, {0: [0]}])
        copies[0][0] = -1
        with self.assertRaisesRegex(ValueError, "no mapping"):
            placement(ranks, 1)

    def test_stripes_not_lanes(self):
        a = event("AIV_REPLICA_W1", 0x4711, 3, expert_id=1, row_count=256)
        b = event("AIV_REPLICA_W2", 0, 4, expert_id=1, row_count=256)
        quiet = event("AIV_REPLICA_UDMA_RETIRE", 0x4712, 6)
        spans = defaultdict(list)
        events = [a, dict(a, core_id=4, group_id=1), b, quiet, dict(quiet, core_id=4, group_id=1)]
        counts = prefetch(events, "forward", 256, 256, 1, [1], spans)
        self.assertEqual(counts, {"w1_get": 2*256*264, "w2_mte": 256*264})
        with self.assertRaisesRegex(ValueError, "without quiet"):
            prefetch(events[:-1], "forward", 256, 256, 1, [1], defaultdict(list))
        with self.assertRaisesRegex(ValueError, "duplicate weight lane"):
            prefetch([a] + events, "forward", 256, 256, 1, [1], defaultdict(list))

    def test_mixed_dW_and_x(self):
        issue = event("AIV_BW_OWNER_DW1_SUM", 0x47F1, 0)
        x = event("AIV_BW_REDISPATCH_X_SUBMIT", 0, 2)
        wait = event("AIV_BW_REDISPATCH_X_WAIT", 0, 6)
        retire = event("AIV_BW_OWNER_DW1_SUM", 0x47E1, 9)
        tail = [event(f"AIV_BW_OWNER_DW{m}_SUM", 0, 11+i, row_start=i*128)
                for m in (1, 2) for i in range(int(m == 1), 4 if m == 1 else 2)]
        events = [issue, x, wait, retire] + tail
        spans = defaultdict(list)
        data = owner(events, {0: [1, 2]}, [256], 256, 256, spans)
        tile = 128*256*4
        self.assertEqual(data, {"dw1_get": tile, "dw1_mte": 7*tile, "dw2_mte": 4*tile, "dw2_get": 0})
        self.assertEqual(overlap(spans["owner_pending"], spans["x_inflight"]), 5)
        for invalid in (events[1:], events[:-1], events + tail, [issue] + tail):
            with self.assertRaises(ValueError):
                owner(invalid, {0: [1, 2]}, [256], 256, 256, defaultdict(list))

    def test_empty_owner(self):
        self.assertEqual(owner([], {0: []}, [256], 256, 256, defaultdict(list)), {})
        with self.assertRaisesRegex(ValueError, "invalid owner coordinates"):
            owner([event("AIV_BW_OWNER_DW1_SUM", 0, 1, expert_id=1)],
                  {0: [1], 1: []}, [256, 256], 256, 256, defaultdict(list))


if __name__ == "__main__":
    unittest.main()
