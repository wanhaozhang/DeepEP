"""Ascend/MoonEP rank planner adapter. Diagnostic materialization is explicit."""
from functools import cached_property
import hashlib
import pickle

from .balancing_plan import (
    _locality_source_quota, _proportional_source_quota, _source_quota, plan_from_quota,
)


RANK_PLANNERS = ("moonep_rank", "moonep_rank_proportional", "moonep_rank_prefix_proportional")


def call_signature(stage, signature):
    digest = hashlib.sha256(pickle.dumps((stage, signature), protocol=4)).digest()
    return int.from_bytes(digest[:8], "little")


def check_admission(status, error=None):
    if status > -16:
        return
    peer, reason = divmod(-status - 16, 16)
    if reason == 9:
        message = "ranks disagree on call signature or microbatch order"
    elif reason == 8:
        message = error or "argument validation or resource preparation failed"
    else:
        message = ", ".join(name for bit, name in ((1, "logical expert ID out of range"),
            (2, "duplicate experts within TopK"), (4, "non-finite route weights")) if reason & bit)
    raise ValueError(f"rank={peer}: {message}")


def rank_control(owner, stage, error, signature):
    result = owner._balance.rank_control(call_signature(stage, signature), error is not None)
    check_admission(int(result.item()), error)


class _RankWorkspace:
    """Device views shared by both planner adapters. Only explicit snapshots copy counts to CPU."""

    def __init__(self, physical_ids, mapping, work, home, capacity, quota_fn):
        self.physical_ids = physical_ids
        self.mapping = mapping
        self._work = work
        self._world = mapping.shape[0]
        self._stride = (self._world * home + 7) // 8 * 8
        self._quota_fn = quota_fn
        self._home = home
        self._capacity = capacity

    def _counts(self, begin):
        rows = self._work[begin:begin + self._world * self._stride].reshape(self._world, self._stride)
        return rows[:, :self._world * self._home]

    def _snapshot(self, from_quota):
        world, stride = self._world, self._stride
        # RankWorkspace has sources, prefix, balance, then 32-byte aligned transfers and allocation.
        transfers = ((world + 1) * stride + world + 7) // 8 * 8
        begin = (transfers + world * world + 7) // 8 * 8
        sources = self._counts(0).cpu().numpy()
        alloc = self._counts(begin).cpu().numpy()
        copies = self.mapping[:, self._home:].contiguous().cpu().numpy()
        return from_quota(sources, copies, self._quota_fn(sources, alloc.T),
                          home_experts=self._home, max_recv_tokens=self._capacity)


class DeviceRankPlan(_RankWorkspace):
    def __init__(self, physical_ids, mapping, work, home, capacity, proportional=False,
                 defer_status=False, locality=False):
        quota_fn = (
            _locality_source_quota if locality
            else (_proportional_source_quota if proportional else _source_quota)
        )
        super().__init__(physical_ids, mapping, work, home, capacity, quota_fn)
        # A deferred plan is consumed by the device forward on the same stream.
        # Keep a conservative state until the kernel (or a later explicit
        # readback) admits it.  Initializing this field here prevents a failed
        # asynchronous launch from leaving an uninitialized identity decision.
        self._status_deferred = bool(defer_status)
        if defer_status:
            self.is_identity = False
        if not defer_status:
            self.check_status()

    @property
    def status_words(self):
        return self._work[-self._world:]

    def check_status(self):
        status = self.status_words.cpu().tolist()
        self.accept_status(min(status), any(status))

    def accept_status(self, minimum, has_replicas):
        check_admission(minimum)
        if minimum < 0:
            raise ValueError("MoonEP allocation requires more replica slots than available")
        self._status_deferred = False
        self.is_identity = not has_replicas

    @property
    def planner_status_deferred(self):
        """Whether the device forward still owns admission of this plan."""
        return self._status_deferred

    def defer_status(self):
        """Record a no-host-sync launch while conservatively using replicas."""
        self._status_deferred = True
        self.is_identity = False

    @cached_property
    def snapshot(self):
        return self._snapshot(plan_from_quota)
