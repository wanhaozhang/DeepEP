# Copyright (c) 2026, Wanhao Zhang

"""Pure NumPy planning contract for fixed-owner MegaMoE load balancing.

The contract follows FlexBal's fixed-owner ``copies/quota/physical_ids``
representation. This small reference policy is not its calibrated step-time
planner: it greedily moves rows from busy owners to less busy ranks, preferring
whole compute tiles. Runtime epochs, parameters, streams and storage leases do
not belong to a plan.

``source_quota[s, e, d]`` is the number of source ``s`` routes for logical expert
``e`` assigned to destination ``d``. A physical ID is ``d * (L + S) + slot``.
Slots ``[0, L)`` always name that rank's original experts; ``[L, L + S)`` name
the experts in ``copies[d]``. Every original route is retained exactly once.
"""

from dataclasses import dataclass
import hashlib
import math
import operator

import numpy as np


_I32_MAX = np.iinfo(np.int32).max


def _integer(value, name, minimum=0, maximum=_I32_MAX):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer")
    try:
        result = operator.index(value)
    except TypeError as error:
        raise ValueError(f"{name} must be an integer") from error
    if not minimum <= result <= maximum:
        raise ValueError(f"{name} must be in [{minimum}, {maximum}]")
    return result


def _array(value, name, minimum=0):
    value = np.asarray(value)
    if value.size and value.dtype.kind not in "iu":
        raise ValueError(f"{name} must contain integers")
    if value.size and (np.any(value < minimum) or np.any(value > _I32_MAX)):
        raise ValueError(f"{name} is outside the int32 range or contains negative counts")
    return np.array(value, dtype=np.int64, order="C", copy=True)


def _readonly(value):
    # Unlike merely clearing WRITEABLE, bytes-backed storage cannot be made
    # writable again. The caller cannot mutate the plan through an input alias.
    value = np.asarray(value, dtype="<i4", order="C")
    return np.frombuffer(value.tobytes(), dtype="<i4").reshape(value.shape)


def _counts(source_counts, home_experts):
    home = _integer(home_experts, "home_experts", 1)
    source = _array(source_counts, "source_counts")
    if source.ndim != 2 or source.shape[0] < 1 or source.shape[1] != source.shape[0] * home:
        raise ValueError("source_counts must have shape [EP, EP * home_experts]")
    if source.shape[1] > _I32_MAX or np.any(source.sum(axis=1) > _I32_MAX):
        raise ValueError("source route counts exceed int32 indexing")
    return source, home


@dataclass(frozen=True, eq=False)
class FixedOwnerPlan:
    """Validated, immutable execution metadata; use the factory functions.

    ``contributors[e]`` contains ``(rank, physical_slot)`` pairs with positive
    execution counts, including the owner only when it executes some routes.
    An empty owner still owns the final parameter gradient and optimizer state.
    Unused replica slots are ``-1`` and never become gradient contributors.
    """

    home_experts: int
    replica_slots: int
    max_recv_tokens: int
    source_counts: np.ndarray
    copies: np.ndarray
    source_quota: np.ndarray
    execution_counts: np.ndarray
    contributors: tuple
    digest: str

    def __post_init__(self):
        # A frozen dataclass alone does not freeze arrays supplied to its
        # constructor or dataclasses.replace(). Own immutable bytes even on
        # those paths; validate() remains responsible for semantic agreement.
        for name, minimum in (("source_counts", 0), ("copies", -1),
                              ("source_quota", 0), ("execution_counts", 0)):
            object.__setattr__(self, name, _readonly(_array(getattr(self, name), name, minimum)))
        for name, minimum, maximum in (("home_experts", 1, _I32_MAX),
                                       ("replica_slots", 0, _copy_limit(self.world_size, self.home_experts)),
                                       ("max_recv_tokens", 1, _I32_MAX)):
            object.__setattr__(self, name, _integer(getattr(self, name), name, minimum, maximum))
        contributors = []
        for entries in self.contributors:
            frozen_entries = []
            for pair in entries:
                if len(pair) != 2:
                    raise ValueError("contributors must contain (rank, physical_slot) pairs")
                frozen_entries.append(tuple(_integer(value, "contributor index") for value in pair))
            contributors.append(tuple(frozen_entries))
        object.__setattr__(self, "contributors", tuple(contributors))

    @property
    def world_size(self):
        return self.source_counts.shape[0]

    @property
    def num_experts(self):
        return self.source_counts.shape[1]

    @property
    def physical_slots(self):
        return self.home_experts + self.replica_slots

    @property
    def physical_to_logical(self):
        homes = np.arange(self.num_experts, dtype=np.int32).reshape(self.world_size, self.home_experts)
        return _readonly(np.concatenate((homes, self.copies), axis=1))

    @property
    def receive_counts(self):
        return _readonly(self.execution_counts.sum(axis=1, dtype=np.int64))

    @property
    def is_identity(self):
        return not bool(np.any(self.copies >= 0))

    def validate(self):
        """Recheck imported metadata, including its digest and derived fields."""
        other = plan_from_quota(
            self.source_counts, self.copies, self.source_quota,
            home_experts=self.home_experts, max_recv_tokens=self.max_recv_tokens,
        )
        if (self.replica_slots != other.replica_slots or self.digest != other.digest
                or self.contributors != other.contributors
                or not np.array_equal(self.execution_counts, other.execution_counts)):
            raise ValueError("plan metadata does not match its quota contract")


def _copy_limit(ep, home):
    # Device snapshots for E256 use one possible guest slot per home.
    return home if ep in (2, 4) and home * ep == 256 else 32


def plan_from_quota(source_counts, copies, source_quota, *, home_experts, max_recv_tokens):
    """Validate and freeze an explicit placement and exact source quotas.

    The supplied replica slot order is preserved for replay. A declared replica
    must execute at least one route: an empty slot must use ``-1`` instead.
    This avoids waiting for a gradient producer which will never execute.
    """
    source, home = _counts(source_counts, home_experts)
    capacity = _integer(max_recv_tokens, "max_recv_tokens", 1)
    placement = _array(copies, "copies", -1)
    quota = _array(source_quota, "source_quota")
    ep, experts = source.shape
    if placement.ndim != 2 or placement.shape[0] != ep:
        raise ValueError("copies must have shape [EP, replica_slots]")
    slots = _integer(placement.shape[1], "replica_slots", 0, _copy_limit(ep, home))
    if ep * (home + slots) > _I32_MAX:
        raise ValueError("physical expert IDs exceed int32")
    if quota.shape != (ep, experts, ep):
        raise ValueError("source_quota must have shape [EP, experts, EP]")
    if not np.array_equal(quota.sum(axis=2), source):
        raise ValueError("source quota violates route conservation")
    destination = quota.sum(axis=0)
    received = destination.sum(axis=0)
    if np.any(received > capacity):
        raise ValueError("receive capacity exceeded; routes must not be truncated")

    execution = np.zeros((ep, home + slots), dtype=np.int64)
    contributors = [[] for _ in range(experts)]
    for rank in range(ep):
        row = placement[rank]
        active = row[row >= 0]
        if np.any(active >= experts) or len(set(active.tolist())) != len(active):
            raise ValueError("copies contain invalid or duplicate experts")
        if np.any(active // home == rank):
            raise ValueError("a replica cannot duplicate its fixed owner on the same rank")
        remote_slots = {int(expert): home + slot for slot, expert in enumerate(row) if expert >= 0}
        for expert in range(experts):
            rows = int(destination[expert, rank])
            if expert // home == rank:
                slot = expert % home
            else:
                if (rows > 0) != (expert in remote_slots):
                    raise ValueError("nonzero remote quota and declared replicas disagree")
                if not rows:
                    continue
                slot = remote_slots[expert]
            execution[rank, slot] = rows
            if rows:
                contributors[expert].append((rank, slot))

    frozen = tuple(_readonly(value) for value in (source, placement, quota, execution))
    digest = hashlib.sha256()
    digest.update(np.asarray([1, ep, experts, home, slots, capacity], dtype="<i8").tobytes())
    for value in frozen:
        digest.update(value.tobytes())
    return FixedOwnerPlan(
        home, slots, capacity, *frozen,
        tuple(tuple(values) for values in contributors), digest.hexdigest(),
    )


def identity_plan(source_counts, *, home_experts, replica_slots=0, max_recv_tokens):
    """Keep every route on its logical expert's owner, with optional free slots."""
    source, home = _counts(source_counts, home_experts)
    slots = _integer(replica_slots, "replica_slots", 0, 32)
    ep, experts = source.shape
    quota = np.zeros((ep, experts, ep), dtype=np.int64)
    for expert in range(experts):
        quota[:, expert, expert // home] = source[:, expert]
    return plan_from_quota(
        source, np.full((ep, slots), -1, dtype=np.int32), quota,
        home_experts=home, max_recv_tokens=max_recv_tokens,
    )


def _source_quota(source, destination):
    """Intersect source-major and destination-major expert ordinal intervals."""
    ep, experts = source.shape
    quota = np.zeros((ep, experts, ep), dtype=np.int64)
    for expert in range(experts):
        source_end = source[:, expert].cumsum()
        destination_end = destination[expert].cumsum()
        quota[:, expert, :] = np.maximum(
            0,
            np.minimum(source_end[:, None], destination_end[None, :])
            - np.maximum((source_end - source[:, expert])[:, None],
                         (destination_end - destination[expert])[None, :]),
        )
    return quota


def _proportional_source_quota(source, destination):
    """Apportion destination rows among outstanding sources, breaking ties by rank."""
    source = np.asarray(source, dtype=np.int64)
    destination = np.asarray(destination, dtype=np.int64)
    ranks, experts = source.shape
    quota = np.zeros((ranks, experts, ranks), dtype=np.int64)
    for e in range(experts):
        remaining = source[:, e].copy()
        total = int(remaining.sum())
        for d in np.flatnonzero(destination[e]):
            demand = int(destination[e, d])
            if demand == total:
                quota[:, e, d] = remaining
                break
            take, residues = np.divmod(remaining * demand, total)
            extra = demand - int(take.sum())
            take[np.argsort(-residues, kind="stable")[:extra]] += 1
            quota[:, e, d] = take
            remaining -= take
            total -= demand
    return quota


def _locality_source_quota(source, destination):
    """Maximize local token retention q[r, e, r], then apportion cross-rank flow proportionally.

    Preserves both source and destination margins exactly while minimizing cross-rank
    Dispatch and Combine traffic across intra-node HCCS and inter-node links.
    """
    source = np.asarray(source, dtype=np.int64)
    destination = np.asarray(destination, dtype=np.int64)
    ranks, experts = source.shape
    quota = np.zeros((ranks, experts, ranks), dtype=np.int64)
    for e in range(experts):
        remaining_src = source[:, e].copy()
        remaining_dst = destination[e].copy()
        # Step 1: retain local routes whenever the source rank executes expert e.
        local_keep = np.minimum(remaining_src, remaining_dst)
        for r in range(ranks):
            if local_keep[r] > 0:
                quota[r, e, r] = local_keep[r]
                remaining_src[r] -= local_keep[r]
                remaining_dst[r] -= local_keep[r]
        # Step 2: distribute remaining cross-rank demand proportionally across remaining supply.
        total = int(remaining_src.sum())
        if total <= 0:
            continue
        for d in np.flatnonzero(remaining_dst):
            demand = int(remaining_dst[d])
            if demand == total:
                quota[:, e, d] += remaining_src
                break
            take, residues = np.divmod(remaining_src * demand, total)
            extra = demand - int(take.sum())
            if extra > 0:
                take[np.argsort(-residues, kind="stable")[:extra]] += 1
            quota[:, e, d] += take
            remaining_src -= take
            total -= demand
    return quota


def _build_source_quota(source, destination, quota_mode):
    if quota_mode == "interval":
        return _source_quota(source, destination)
    if quota_mode == "proportional":
        return _proportional_source_quota(source, destination)
    if quota_mode == "locality":
        return _locality_source_quota(source, destination)
    raise ValueError(f"unsupported quota_mode: {quota_mode!r}")


@dataclass(frozen=True)
class V4StepTimeParams:
    """Live Ascend 950DT silicon-calibrated parameters for Unified v4 (1.33% Total MAPE)."""

    aic_num: int = 32
    peak_tf_mxfp8: float = 864.0
    peak_tf_bf16: float = 432.0
    hbm_bw_gbs: float = 3407.0
    peer_link_gbs: float = 46.0
    fwd_peer_pull_gbs: float = 64.3
    bwd_peer_fp32_gbs: float = 46.0
    bwd_peer_bf16_gbs: float = 40.46
    owner_hccs_gbs: float = 191.0
    bwd_wpull_peer_gbs: float = 170.8
    fwd_tok_share: float = 0.214
    fwd_home_hide: float = 0.908
    fwd_rep_contend_udma_us: float = 199.5
    fwd_rep_contend_mte_us: float = 260.0
    bwd_tok_share: float = 0.892
    bwd_own_overlap_frac: float = 0.579
    bwd_pub_pen_base_us: float = 2.50
    bwd_pub_pen_opt_us: float = 0.35
    bwd_cyc_fp32_us: float = 1800.0
    bwd_cyc_bf16_us: float = 900.0
    fwd_extra_pair_pen_us: float = 850.0
    bwd_flex_ctrl_us: float = 7.5
    sustained_tdp: bool = True


def _v4_make_ctx(ep, home, seq, hidden, ffn, topk, dtype, dw_dtype,
                 udma_replica_pull, v24f_kernel_opt, has_shared, params):
    is_bf16 = (dtype == "bf16")
    peak_tf = params.peak_tf_bf16 if is_bf16 else params.peak_tf_mxfp8
    b_w = 2.0 if is_bf16 else 1.03125
    b_dw = 4.0 if dw_dtype == "fp32" else 2.0
    b_disp = 2.0 if is_bf16 else 1.03125
    aic = params.aic_num

    def cdiv(a, b):
        return (a + b - 1) // b

    def tile_us(k_in):
        return (2.0 * 256.0 * 256.0 * k_in) / (peak_tf / aic * 1e6)

    if ep < 2:
        rem_ratio = peer_ratio = sync_ratio = 0.0
    else:
        rem_ratio = ((ep - 1.0) / ep) / (7.0 / 8.0)
        peer_ratio = (8.0 / ep) if ep <= 8 else (1.0 + 0.15 * math.log2(ep / 8.0))
        sync_ratio = math.log2(ep) / 3.0
    fwd_udma_scale = 0.25 * rem_ratio + 0.75 * peer_ratio
    dim_scale = hidden / 7168.0
    n_f = cdiv(ffn, 256)
    n_h = cdiv(hidden, 256)
    m_sh = cdiv(seq, 256) if has_shared else 0
    t_h_ideal = tile_us(hidden)
    t_f_ideal = tile_us(ffn)
    t_2f_ideal = tile_us(2 * ffn)

    sh_up_tiles = m_sh * (2 * n_f)
    sh_up_min = sh_up_tiles // aic
    sh_dn_tiles = m_sh * n_h
    non_b7_pen = 0.30 if (hidden != 7168 or ffn != 2560) else 0.0
    if is_bf16:
        dt_sh, dt_g1, dt_g2 = 1.10, 2.05, 1.65
    else:
        base_bump = 0.0 if v24f_kernel_opt else 0.12
        dt_sh = 0.85 + non_b7_pen + base_bump
        dt_g1 = 1.55 + non_b7_pen + base_bump
        dt_g2 = 1.15 + non_b7_pen + base_bump

    t_sh_up = (max(1.0, sh_up_tiles / aic) * (t_h_ideal + dt_sh)) if has_shared else 0.0
    t_sh_min = sh_up_min * (t_h_ideal + dt_sh)
    t_sh_dn = (cdiv(sh_dn_tiles, aic) * (t_f_ideal + 1.0)) if has_shared else 0.0

    unp_bytes = seq * (topk + (2.0 if has_shared else 1.0)) * 2.0 * hidden
    t_unp_floor = unp_bytes / (params.hbm_bw_gbs * 1e3)
    unp_eff = 0.992 if seq >= 4096 else (0.94 if seq >= 1024 else 0.85)
    t_unp = t_unp_floor / unp_eff + 4.0
    t_epilogue = max(t_unp, t_sh_dn)

    expert_w_bytes = 3.0 * hidden * ffn * b_w
    expert_dw_bytes = 3.0 * hidden * ffn * b_dw
    dw_tiles_per_expert = n_h * n_f + (2 * n_f) * n_h

    pro = 12.0 + 0.003 * seq
    t_disp_w0 = 35.0 + 58.0 * fwd_udma_scale * dim_scale
    g1_wait = max(8.0, (t_disp_w0 - 8.0) - t_sh_min)
    g2_wait = 12.0 if seq >= 1024 else 9.0
    tail = (10.0 + (24.0 if seq <= 512 else 46.0) * fwd_udma_scale * dim_scale
            + (7.0 if seq <= 1024 else 11.0) * sync_ratio)
    small_wave_floor = 65.0 if seq <= 256 else 0.0
    fwd_base = pro + t_sh_up + g1_wait + g2_wait + tail + small_wave_floor
    fwd_wire_base = 180.0 + t_disp_w0 * 0.4

    non_b7_bwd = 0.35 if (hidden != 7168 or ffn != 2560) else 0.0
    if is_bf16:
        dt_dhp, dt_dx, dt_dw = 1.95, 1.85, 1.65
    else:
        bwd_bump = 0.0 if v24f_kernel_opt else 0.18
        dt_dhp = 1.05 + non_b7_bwd + bwd_bump
        dt_dx = 0.85 + non_b7_bwd + bwd_bump
        dt_dw = 0.65 + non_b7_bwd * 0.5 + bwd_bump
    t_dx_sh = (2 * m_sh * n_h / aic) * (t_f_ideal + dt_dx)
    if has_shared:
        k_dw_sh = cdiv(seq, 64) * 64
        k_steps_sh = max(1, k_dw_sh // 256)
        cold_sh = 1.42 if k_steps_sh == 1 else (0.25 if k_steps_sh == 2 else 0.0)
        t_dw_sh = max(
            (dw_tiles_per_expert / aic) * (tile_us(k_dw_sh) + dt_dw + cold_sh),
            (expert_dw_bytes / (params.hbm_bw_gbs * 1e3)) * 1.15,
        )
    else:
        t_dw_sh = 0.0

    pro_bwd = 35.0 + 0.010 * seq * dim_scale
    sh_bubble = 16.0 * (seq / 4096.0) ** 0.5 if has_shared else 0.0
    tail_bwd = (32.0 + 18.0 * sync_ratio) + (42.0 if seq <= 512 else 12.0)
    ep_delta = (rem_ratio - 1.0) * 490.0 * (seq / 4096.0) * dim_scale
    bwd_base = pro_bwd + sh_bubble + t_dw_sh + ep_delta + tail_bwd
    sh_ovh_tdp = (310.0 * (seq / 4096.0) - 85.2) if has_shared else 0.0
    bwd_base_tdp = t_dw_sh + sh_ovh_tdp + 85.0 + 38.0 * rem_ratio + 25.0 * sync_ratio
    bwd_wire_base = 600.0 + (seq * (topk + 3.0) * 2.0 * hidden) / (params.hbm_bw_gbs * 1e3)
    w_scale = expert_w_bytes / 56.8e6
    contend_base = params.fwd_rep_contend_udma_us if udma_replica_pull else params.fwd_rep_contend_mte_us
    # Physical per-peer HCCS BW stays at 46 GB/s; do not over-inflate FP32 peer BW.
    bwd_peer_dw_gbs = params.bwd_peer_fp32_gbs if dw_dtype == "fp32" else params.bwd_peer_bf16_gbs
    owner_agg_dw_gbs = params.owner_hccs_gbs

    return dict(
        ep=ep, home=home, aic=aic, seq=seq, h=hidden, f=ffn, topk=topk,
        is_bf16=is_bf16, dw_dtype=dw_dtype, peak_tf=peak_tf, b_disp=b_disp,
        n_f=n_f, n_h=n_h, m_sh=m_sh, has_shared=has_shared, sustained_tdp=params.sustained_tdp,
        t_h_ideal=t_h_ideal, t_f_ideal=t_f_ideal, t_2f_ideal=t_2f_ideal,
        dt_g1=dt_g1, dt_g2=dt_g2, t_sh_up=t_sh_up, t_epilogue=t_epilogue,
        expert_w_bytes=expert_w_bytes, expert_dw_bytes=expert_dw_bytes,
        dw_tiles_per_expert=dw_tiles_per_expert,
        dw_tile_k_slope=(2.0 * 256.0 * 256.0) / (peak_tf / aic * 1e6),
        pull_bw_peer=params.fwd_peer_pull_gbs if udma_replica_pull else 42.0,
        bwd_peer_dw_gbs=bwd_peer_dw_gbs,
        owner_agg_dw_gbs=owner_agg_dw_gbs,
        owner_hccs_gbs=params.owner_hccs_gbs,
        peer_link_gbs=params.peer_link_gbs,
        bwd_wpull_peer_gbs=params.bwd_wpull_peer_gbs,
        hbm_bw_gbs=params.hbm_bw_gbs,
        fwd_tok_share=params.fwd_tok_share,
        fwd_home_hide=params.fwd_home_hide,
        contend_per_rep=contend_base * w_scale,
        fwd_base=fwd_base, fwd_wire_base=fwd_wire_base,
        dt_dhp=dt_dhp, dt_dx=dt_dx, dt_dw=dt_dw, t_dx_sh=t_dx_sh,
        pub_pen_val=params.bwd_pub_pen_opt_us if v24f_kernel_opt else params.bwd_pub_pen_base_us,
        t_slot_hbm=(expert_dw_bytes / (params.hbm_bw_gbs * 1e3)) * 1.15,
        bwd_tok_share=params.bwd_tok_share,
        bwd_own_overlap_frac=params.bwd_own_overlap_frac,
        bwd_cyc_us=params.bwd_cyc_fp32_us if dw_dtype == "fp32" else params.bwd_cyc_bf16_us,
        fwd_extra_pair_pen_us=params.fwd_extra_pair_pen_us,
        bwd_flex_ctrl_us=params.bwd_flex_ctrl_us,
        bwd_base=bwd_base, bwd_base_tdp=bwd_base_tdp,
        bwd_tok_bytes=hidden * (4.0625 if not is_bf16 else 6.0),
        bwd_wire_base=bwd_wire_base,
    )


def _v4_eval_rank(row_counts, r_rep, d_out, h_sh, shared_home_flags,
                  max_from_one_owner, max_from_one_rep, has_replicas, ctx):
    home = ctx["home"]
    aic = ctx["aic"]
    n_r = 0
    m_tiles_r = 0
    m_tiles_home = 0
    for s, c in enumerate(row_counts):
        if c > 0:
            n_r += c
            mt = (c + 255) // 256
            m_tiles_r += mt
            if s < home:
                m_tiles_home += mt

    n_f = ctx["n_f"]
    n_h = ctx["n_h"]
    t_gmm1_r = (m_tiles_r * (2 * n_f) / aic) * (ctx["t_h_ideal"] + ctx["dt_g1"])
    t_gmm2_r = (m_tiles_r * n_h / aic) * (ctx["t_f_ideal"] + ctx["dt_g2"])

    expert_w_bytes = ctx["expert_w_bytes"]
    expert_dw_bytes = ctx["expert_dw_bytes"]
    max_peer_toks = n_r / ctx["ep"]
    peer_tok_bytes_r = max_peer_toks * (ctx["h"] * ctx["b_disp"] + ctx["h"] * 2.0)

    if has_replicas:
        max_p = max_from_one_owner if max_from_one_owner >= max_from_one_rep else max_from_one_rep
        if max_p > 0:
            t_wpull_wire = max(
                r_rep * expert_w_bytes / (ctx["owner_hccs_gbs"] * 1e3),
                (max_p * expert_w_bytes + ctx["fwd_tok_share"] * peer_tok_bytes_r) / (ctx["pull_bw_peer"] * 1e3),
            )
            t_home_hide = (m_tiles_home * (2 * n_f) / aic) * (ctx["t_h_ideal"] + ctx["dt_g1"]) * ctx["fwd_home_hide"]
            t_wpull_exposed = max(0.0, t_wpull_wire - t_home_hide)
            t_extra_pair = ctx["fwd_extra_pair_pen_us"] * (max_p - 1) if max_p > 1 else 0.0
            t_wpull_tax = t_wpull_exposed + (r_rep + 0.30 * d_out) * ctx["contend_per_rep"] + t_extra_pair
        else:
            t_wpull_tax = 0.0
    else:
        t_wpull_tax = 0.0

    base_fwd_r = ctx["fwd_base"] + t_gmm1_r + t_gmm2_r + ctx["t_epilogue"]
    tdp_f = (1.0 + 0.159 * (1.0 - math.exp(-max(0.0, n_r - 2000.0) / 10421.0))) if ctx["sustained_tdp"] else 1.0
    aic_crit_r = base_fwd_r * tdp_f + t_wpull_tax
    t_aiv1_wire_r = (
        peer_tok_bytes_r / (ctx["peer_link_gbs"] * 1e3)
        + max_from_one_owner * expert_w_bytes / (ctx["pull_bw_peer"] * 1e3)
        + ctx["fwd_wire_base"] + ctx["t_epilogue"]
    )
    fwd_r = aic_crit_r if aic_crit_r >= t_aiv1_wire_r else t_aiv1_wire_r

    t_dhp_r = ((ctx["m_sh"] + m_tiles_r) * n_f / aic) * (ctx["t_h_ideal"] + ctx["dt_dhp"])
    t_dx_r = ctx["t_dx_sh"] + (m_tiles_r * n_h / aic) * (ctx["t_2f_ideal"] + ctx["dt_dx"])

    t_dw_rt = 0.0
    active_dw_experts_r = 0
    dt_dw = ctx["dt_dw"]
    pub_pen_val = ctx["pub_pen_val"]
    t_slot_hbm = ctx["t_slot_hbm"]
    dw_tiles = ctx["dw_tiles_per_expert"]
    dw_scale = dw_tiles / aic
    k_slope = ctx["dw_tile_k_slope"]
    for s, rows_s in enumerate(row_counts):
        if rows_s <= 0:
            continue
        active_dw_experts_r += 1
        k_s = ((rows_s + 63) // 64) * 64
        k_steps_s = k_s // 256
        cold_s = 1.42 if k_steps_s <= 1 else (0.25 if k_steps_s == 2 else 0.0)
        pub_pen = pub_pen_val if (has_replicas and (s >= home or shared_home_flags[s])) else 0.0
        t_slot_compute = dw_scale * (k_slope * k_s + dt_dw + cold_s + pub_pen)
        t_dw_rt += t_slot_compute if t_slot_compute >= t_slot_hbm else t_slot_hbm

    total_dw_tiles_r = (active_dw_experts_r + (1 if ctx["has_shared"] else 0)) * dw_tiles
    fp32_pen = 140.0 * (total_dw_tiles_r / 7560.0) if (ctx["dw_dtype"] == "fp32" and not ctx["is_bf16"]) else 0.0

    if ctx["sustained_tdp"]:
        base_bwd_tdp = ctx["bwd_base_tdp"] + t_dhp_r + t_dx_r + t_dw_rt + fp32_pen
        tdp_b = 1.0 + 0.382 * (1.0 - math.exp(-max(0.0, n_r - 14257.0) / 17841.0))
        b_comp_r = base_bwd_tdp * tdp_b
    else:
        b_comp_r = ctx["bwd_base"] + t_dhp_r + t_dx_r + t_dw_rt + fp32_pen

    if has_replicas:
        t_own_hccs = 0.0
        if d_out > 0:
            local_rmw = 0
            for j in range(home):
                if shared_home_flags[j] and row_counts[j] > 0:
                    local_rmw += 1
            owner_remote_bytes = d_out * expert_dw_bytes
            owner_local_rmw_bytes = (2.0 * local_rmw + 1.0 * (h_sh - local_rmw)) * expert_dw_bytes
            t_own_hbm = (owner_local_rmw_bytes / (ctx["hbm_bw_gbs"] * 1e3)) * 1.40
            t_own_hccs = max(
                owner_remote_bytes / (ctx["owner_agg_dw_gbs"] * 1e3),
                (max_from_one_rep * expert_dw_bytes + ctx["bwd_tok_share"] * peer_tok_bytes_r)
                / (ctx["bwd_peer_dw_gbs"] * 1e3),
            ) + t_own_hbm
        t_bwd_wpull = 0.0
        if r_rep > 0:
            t_bwd_wpull = max(
                r_rep * expert_w_bytes / (ctx["owner_hccs_gbs"] * 1e3),
                max_from_one_owner * expert_w_bytes / (ctx["bwd_wpull_peer_gbs"] * 1e3),
            )
        t_owner_tax = max(0.0, t_own_hccs - ctx["bwd_own_overlap_frac"] * b_comp_r)
        t_cyc = ctx["bwd_cyc_us"] if (d_out > 0 and r_rep > 0) else 0.0
        t_ctrl = ctx["bwd_flex_ctrl_us"] if (d_out > 0 or r_rep > 0) else 0.0
        aic_bwd_r = b_comp_r + t_owner_tax + t_bwd_wpull + t_cyc + t_ctrl
    else:
        aic_bwd_r = b_comp_r

    peer_bulk_bwd_bytes_r = max_from_one_owner * expert_w_bytes + max_from_one_rep * expert_dw_bytes
    t_bwd_wire_r = (
        max_peer_toks * ctx["bwd_tok_bytes"] / (ctx["peer_link_gbs"] * 1e3)
        + peer_bulk_bwd_bytes_r / (ctx["owner_hccs_gbs"] * 1e3)
        + ctx["bwd_wire_base"]
    )
    return fwd_r, (aic_bwd_r if aic_bwd_r >= t_bwd_wire_r else t_bwd_wire_r)


class _V4MutableState:
    """Incremental per-rank state for O(home) minimax move evaluation."""

    def __init__(self, dest, ep, home, max_slots, ctx):
        self.ep = ep
        self.home = home
        self.max_slots = max_slots
        self.experts = ep * home
        self.ctx = ctx
        self.dest = [row[:] for row in dest]
        self.loads = [sum(dest[e][r] for e in range(self.experts)) for r in range(ep)]
        self.rep_cnt = [0] * ep
        self.owner_fanout = [0] * ep
        self.pair = [[0] * ep for _ in range(ep)]
        self.shared_home_cnt = [[0] * home for _ in range(ep)]
        self.total_reps = 0
        for e in range(self.experts):
            o, j = divmod(e, home)
            for r in range(ep):
                if r != o and dest[e][r] > 0:
                    self.rep_cnt[r] += 1
                    self.owner_fanout[o] += 1
                    self.pair[o][r] += 1
                    self.shared_home_cnt[o][j] += 1
                    self.total_reps += 1
        self.fwd = [0.0] * ep
        self.bwd = [0.0] * ep
        self.recompute_all()

    def _eval_rank(self, r):
        home = self.home
        ep = self.ep
        rc = [self.dest[r * home + j][r] for j in range(home)]
        for e in range(self.experts):
            if e // home != r and self.dest[e][r] > 0:
                rc.append(self.dest[e][r])
        sh_flags = [self.shared_home_cnt[r][j] > 0 for j in range(home)]
        h_sh = sum(1 for x in sh_flags if x)
        max_from_owner = max(self.pair[o][r] for o in range(ep))
        max_from_rep = max(self.pair[r])
        return _v4_eval_rank(
            rc, self.rep_cnt[r], self.owner_fanout[r], h_sh, sh_flags,
            max_from_owner, max_from_rep, self.total_reps > 0, self.ctx,
        )

    def recompute_all(self):
        for r in range(self.ep):
            self.fwd[r], self.bwd[r] = self._eval_rank(r)

    def total_time(self):
        return max(self.fwd) + max(self.bwd)

    def _mutate(self, e, src, dst, take):
        o, j = divmod(e, self.home)
        was_src_rep = (src != o and self.dest[e][src] > 0)
        was_dst_rep = (dst != o and self.dest[e][dst] > 0)
        self.dest[e][src] -= take
        self.dest[e][dst] += take
        self.loads[src] -= take
        self.loads[dst] += take
        now_src_rep = (src != o and self.dest[e][src] > 0)
        now_dst_rep = (dst != o and self.dest[e][dst] > 0)
        if was_src_rep and not now_src_rep:
            self.rep_cnt[src] -= 1
            self.owner_fanout[o] -= 1
            self.pair[o][src] -= 1
            self.shared_home_cnt[o][j] -= 1
            self.total_reps -= 1
        if not was_dst_rep and now_dst_rep:
            self.rep_cnt[dst] += 1
            self.owner_fanout[o] += 1
            self.pair[o][dst] += 1
            self.shared_home_cnt[o][j] += 1
            self.total_reps += 1
        return o

    def apply_move(self, e, src, dst, take):
        old_has = self.total_reps > 0
        o = self._mutate(e, src, dst, take)
        if old_has != (self.total_reps > 0):
            self.recompute_all()
        else:
            for r in {src, dst, o}:
                self.fwd[r], self.bwd[r] = self._eval_rank(r)

    def eval_move(self, e, src, dst, take):
        old_has = self.total_reps > 0
        o = e // self.home
        touched = {src, dst, o}
        saved_all = (self.fwd[:], self.bwd[:]) if not old_has else None
        saved_t = {r: (self.fwd[r], self.bwd[r]) for r in touched}
        self._mutate(e, src, dst, take)
        new_has = self.total_reps > 0
        if old_has != new_has:
            self.recompute_all()
        else:
            for r in touched:
                self.fwd[r], self.bwd[r] = self._eval_rank(r)
        tot = max(self.fwd) + max(self.bwd)
        reps = self.total_reps
        self._mutate(e, dst, src, take)
        if old_has != new_has:
            if saved_all is not None:
                self.fwd[:], self.bwd[:] = saved_all
            else:
                self.recompute_all()
        else:
            for r, (fv, bv) in saved_t.items():
                self.fwd[r], self.bwd[r] = fv, bv
        return tot, reps


def _v4_repair_capacity(dest, ep, home, max_slots, capacity, tile_rows):
    """Repair any rank exceeding max_recv_tokens using whole-expert then tile-aligned moves."""
    experts = ep * home
    loads = [sum(dest[e][r] for e in range(experts)) for r in range(ep)]
    rep_cnt = [sum(1 for e in range(experts) if e // home != r and dest[e][r] > 0) for r in range(ep)]
    if max(loads) <= capacity:
        return True
    for _ in range(experts * ep):
        donor = max(range(ep), key=lambda r: (loads[r], -r))
        if loads[donor] <= capacity:
            return True
        moved = False
        # Prefer home experts on donor (largest first)
        cands = sorted(range(donor * home, (donor + 1) * home), key=lambda e: (-dest[e][donor], e))
        for e in cands:
            avail = dest[e][donor]
            if avail <= 0:
                continue
            for rcv in sorted(range(ep), key=lambda r: (loads[r], r)):
                if rcv == donor or loads[rcv] >= capacity:
                    continue
                is_new = (dest[e][rcv] == 0)
                if is_new and rep_cnt[rcv] >= max_slots:
                    continue
                take = min(avail, loads[donor] - capacity, capacity - loads[rcv])
                if take <= 0:
                    continue
                if is_new:
                    rep_cnt[rcv] += 1
                dest[e][donor] -= take
                dest[e][rcv] += take
                loads[donor] -= take
                loads[rcv] += take
                moved = True
                break
            if moved:
                break
        if not moved:
            return False
    return max(loads) <= capacity


def _v4_full_expert_start(counts, ep, home, max_slots, capacity, tile_rows):
    experts = ep * home
    dest = [[0] * ep for _ in range(experts)]
    load = [0] * ep
    rep_cnt = [0] * ep
    pair = [[0] * ep for _ in range(ep)]
    for e, c in enumerate(counts):
        dest[e][e // home] = c
        load[e // home] += c
    target = sum(load) // ep
    for _ in range(experts):
        donor = max(range(ep), key=lambda r: (load[r], -r))
        if load[donor] <= target * 1.12:
            break
        cands = [r for r in range(ep) if r != donor and rep_cnt[r] < max_slots and load[r] < target * 1.08]
        if not cands:
            break
        rcv = min(cands, key=lambda r: (pair[donor][r], load[r], r))
        js = [j for j in range(home) if dest[donor * home + j][donor] > 0 and load[rcv] + dest[donor * home + j][donor] <= capacity]
        if not js:
            break
        j = max(js, key=lambda k: dest[donor * home + k][donor])
        e = donor * home + j
        take = dest[e][donor]
        if load[rcv] + take > target * 1.35:
            want = max(tile_rows, ((target - load[rcv]) // tile_rows) * tile_rows)
            take = min(take, want)
        if take <= 0 or load[rcv] + take > capacity:
            break
        if dest[e][rcv] == 0:
            rep_cnt[rcv] += 1
            pair[donor][rcv] += 1
        dest[e][donor] -= take
        dest[e][rcv] += take
        load[donor] -= take
        load[rcv] += take
    for _ in range(ep * 2):
        donor = max(range(ep), key=lambda r: (load[r], -r))
        cands = [r for r in range(ep) if r != donor and rep_cnt[r] < max_slots and load[r] < target]
        if not cands:
            break
        rcv = min(cands, key=lambda r: (pair[donor][r], load[r], r))
        if load[donor] - load[rcv] < 2 * tile_rows:
            break
        j = max(range(home), key=lambda k: dest[donor * home + k][donor])
        e = donor * home + j
        avail = dest[e][donor]
        max_take = min(avail, capacity - load[rcv])
        take = ((min(load[donor] - target, target - load[rcv], max_take) + tile_rows // 2) // tile_rows) * tile_rows
        take = min(max_take, max(tile_rows, take))
        if take <= 0:
            break
        if dest[e][rcv] == 0:
            rep_cnt[rcv] += 1
            pair[donor][rcv] += 1
        dest[e][donor] -= take
        dest[e][rcv] += take
        load[donor] -= take
        load[rcv] += take
    _v4_repair_capacity(dest, ep, home, max_slots, capacity, tile_rows)
    return dest


def _v4_moonep_start(counts, ep, home, max_slots, capacity, tile_rows):
    experts = ep * home
    dest = [[0] * ep for _ in range(experts)]
    load = [0] * ep
    for e, c in enumerate(counts):
        dest[e][e // home] = c
        load[e // home] += c
    target = sum(load) // ep
    transfers = [[0] * ep for _ in range(ep)]
    diff = [x - target for x in load]
    for _ in range(ep * ep):
        donor = max(range(ep), key=lambda r: (diff[r], -r))
        if diff[donor] <= 0:
            break
        rcv = min(range(ep), key=lambda r: (diff[r], r))
        if diff[rcv] >= 0:
            break
        amt = min(diff[donor], -diff[rcv])
        transfers[donor][rcv] += amt
        diff[donor] -= amt
        diff[rcv] += amt
    rep_cnt = [0] * ep
    for owner in range(ep):
        rem = [counts[owner * home + j] for j in range(home)]
        while True:
            d = max(range(ep), key=lambda r: transfers[owner][r])
            wanted = transfers[owner][d]
            if wanted <= 0:
                break
            j = max(range(home), key=lambda k: rem[k])
            moved = min(wanted, rem[j])
            if moved <= 0:
                break
            e = owner * home + j
            if d != owner and dest[e][d] == 0 and rep_cnt[d] >= max_slots:
                transfers[owner][d] = 0
                continue
            if d != owner and dest[e][d] == 0:
                rep_cnt[d] += 1
            dest[e][owner] -= moved
            dest[e][d] += moved
            rem[j] -= moved
            transfers[owner][d] -= moved
    _v4_repair_capacity(dest, ep, home, max_slots, capacity, tile_rows)
    return dest


def _v4_acyclic_pair_spread_start(totals, ep, home, max_slots, capacity, tile_rows):
    """CP-SAT V2-A guided strictly bipartite (acyclic) pair-spread start (pair[o][r] <= 1)."""
    experts = ep * home
    dest = [[0] * ep for _ in range(experts)]
    loads = [0] * ep
    for e, c in enumerate(totals):
        o = e // home
        dest[e][o] = c
        loads[o] += c
    mean_load = sum(totals) / max(1, ep)
    is_donor = [loads[r] > mean_load + tile_rows for r in range(ep)]
    rep_cnt = [0] * ep
    pair = [[0] * ep for _ in range(ep)]
    for o in sorted(range(ep), key=lambda r: -loads[r]):
        if not is_donor[o]:
            continue
        for j in sorted(range(home), key=lambda jj: -dest[o * home + jj][o]):
            e = o * home + j
            if loads[o] <= mean_load + tile_rows // 2:
                break
            c = dest[e][o]
            if c < 2 * tile_rows:
                continue
            excess = loads[o] - int(mean_load)
            best_r = -1
            best_load = capacity + 1
            for r in range(ep):
                if r == o or is_donor[r] or pair[o][r] >= 1 or rep_cnt[r] >= max_slots:
                    continue
                if loads[r] < best_load:
                    best_load = loads[r]
                    best_r = r
            if best_r < 0:
                continue
            take = min(c, excess, max(0, capacity - loads[best_r]))
            if take < c:
                take = (take // tile_rows) * tile_rows
            if take < tile_rows:
                continue
            dest[e][o] -= take
            dest[e][best_r] += take
            loads[o] -= take
            loads[best_r] += take
            rep_cnt[best_r] += 1
            pair[o][best_r] += 1
    _v4_repair_capacity(dest, ep, home, max_slots, capacity, tile_rows)
    return dest


def _gen_ep_v4_make_config(ranks, hidden, ffn, fp32_dw, ranks_per_node=8, max_replica_slots=-1):
    rpn = ranks_per_node if (ranks_per_node > 0 and ranks >= ranks_per_node and ranks % ranks_per_node == 0) else ranks
    h = int(hidden) if hidden > 0 else 3584
    f = int(ffn) if ffn > 0 else 1792
    fwd = (6 * h * f + 360000) // 720000
    fwd_row_ns = fwd if fwd > 10 else 10
    bwd_denom = 690000 if fp32_dw else 740000
    bwd = (12 * h * f + 345000) // bwd_denom
    bwd_row_ns = bwd if bwd > 20 else 20
    w_bytes = 3 * h * f
    dw_bytes = w_bytes * (4 if fp32_dw else 2)
    cross_fwd_bw = 180 if ranks <= 32 else (118 if ranks <= 64 else 104)
    cross_bwd_bw = 160 if ranks <= 32 else (110 if ranks <= 64 else 96)
    cross_own_bw = 145 if ranks <= 32 else (105 if ranks <= 64 else 90)
    pair_pen = dw_bytes // 160
    cyc_pen = dw_bytes // 85
    return {
        "ranks_per_node": rpn,
        "max_replica_slots": int(max_replica_slots),
        "tile_rows": 256,
        "min_replica_rows": 512,
        "fwd_row_ns": fwd_row_ns,
        "bwd_row_ns": bwd_row_ns,
        "intra_recv_fwd_ns": w_bytes // 450 + 12000,
        "cross_recv_fwd_ns": w_bytes // cross_fwd_bw + 20000,
        "intra_recv_bwd_ns": w_bytes // 400 + 12000,
        "cross_recv_bwd_ns": w_bytes // cross_bwd_bw + 20000,
        "intra_own_wire_ns": dw_bytes // 191,
        "cross_own_wire_ns": dw_bytes // cross_own_bw,
        "intra_own_base_ns": dw_bytes // 1400 + 20000,
        "cross_own_base_ns": dw_bytes // 950 + 35000,
        "pair_contend_ns": pair_pen if pair_pen > 350000 else 350000,
        "cyc_pen_ns": cyc_pen if cyc_pen > 400000 else 400000,
    }


def _gen_ep_v4_slot_limit(home, cfg):
    limit = cfg.get("max_replica_slots", -1)
    if limit < 0:
        return home
    return limit if limit < home else home


def _gen_ep_v4_rank_fwd_ns(cfg, load, pad_waste, intra_recv, cross_recv, pair_extra):
    return (
        cfg["fwd_row_ns"] * (load + (pad_waste >> 1))
        + intra_recv * cfg["intra_recv_fwd_ns"]
        + cross_recv * cfg["cross_recv_fwd_ns"]
        + pair_extra * cfg["pair_contend_ns"]
    )


def _gen_ep_v4_rank_bwd_ns(cfg, load, pad_waste, intra_recv, cross_recv, intra_sent, cross_sent, pair_extra):
    b_comp = cfg["bwd_row_ns"] * (load + (pad_waste >> 1))
    own_wire = intra_sent * cfg["intra_own_wire_ns"] + cross_sent * cfg["cross_own_wire_ns"]
    own_hidden = (b_comp * 55) // 100
    own_exp = (own_wire - own_hidden) if own_wire > own_hidden else 0
    own_base = intra_sent * cfg["intra_own_base_ns"] + cross_sent * cfg["cross_own_base_ns"]
    cyc = 1 if ((intra_sent + cross_sent > 0) and (intra_recv + cross_recv > 0)) else 0
    return (
        b_comp
        + own_exp
        + own_base
        + intra_recv * cfg["intra_recv_bwd_ns"]
        + cross_recv * cfg["cross_recv_bwd_ns"]
        + pair_extra * cfg["pair_contend_ns"]
        + cyc * cfg["cyc_pen_ns"]
    )


def _gen_ep_v4_score_state(ranks, capacity, cfg, load, pad_waste, intra_recv, cross_recv, intra_sent, cross_sent, pair_extra):
    k_invalid = (1 << 63) - 1
    max_fwd = 0
    max_bwd = 0
    for r in range(ranks):
        if load[r] > capacity:
            return k_invalid
        f = _gen_ep_v4_rank_fwd_ns(cfg, load[r], pad_waste[r], intra_recv[r], cross_recv[r], pair_extra[r])
        b = _gen_ep_v4_rank_bwd_ns(
            cfg, load[r], pad_waste[r], intra_recv[r], cross_recv[r], intra_sent[r], cross_sent[r], pair_extra[r]
        )
        if f > max_fwd:
            max_fwd = f
        if b > max_bwd:
            max_bwd = b
    return max_fwd + max_bwd


def _gen_ep_v4_eval(counts, ranks, home, capacity, cfg, moves):
    k_invalid = (1 << 63) - 1
    experts = ranks * home
    slot_limit = _gen_ep_v4_slot_limit(home, cfg)
    avail = list(counts)
    load = [0] * ranks
    pad_waste = [0] * ranks
    intra_sent = [0] * ranks
    cross_sent = [0] * ranks
    intra_recv = [0] * ranks
    cross_recv = [0] * ranks
    recv_cnt = [0] * ranks
    pair_extra = [0] * ranks
    rpn = cfg["ranks_per_node"]
    for i, (e, d, n) in enumerate(moves):
        if e < 0 or e >= experts or d < 0 or d >= ranks or n <= 0:
            return k_invalid
        o = e // home
        if d == o or avail[e] < n:
            return k_invalid
        avail[e] -= n
        load[d] += n
        pad_waste[d] += (-n) & 255
        recv_cnt[d] += 1
        if recv_cnt[d] > slot_limit:
            return k_invalid
        if (o // rpn) != (d // rpn):
            cross_sent[o] += 1
            cross_recv[d] += 1
        else:
            intra_sent[o] += 1
            intra_recv[d] += 1
        same_pair = False
        for j in range(i):
            ej, dj, _ = moves[j]
            if ej == e and dj == d:
                return k_invalid
            if (ej // home) == o and dj == d:
                same_pair = True
        if same_pair:
            pair_extra[d] += 1
            pair_extra[o] += 1
    for e in range(experts):
        o = e // home
        v = avail[e]
        load[o] += v
        if v > 0:
            pad_waste[o] += (-v) & 255
    return _gen_ep_v4_score_state(
        ranks, capacity, cfg, load, pad_waste, intra_recv, cross_recv, intra_sent, cross_sent, pair_extra
    )


def _gen_ep_v4_row_tune_polish(
    ranks, home, capacity, cfg, avail, load, pad_waste,
    intra_recv, cross_recv, intra_sent, cross_sent, pair_extra, moves, best_score,
):
    tile = cfg["tile_rows"]
    bwd_row_ns = cfg["bwd_row_ns"]
    fwd_row_ns = cfg["fwd_row_ns"]
    for _ in range(16):
        crit_b = 0
        crit_f = 0
        max_b = _gen_ep_v4_rank_bwd_ns(
            cfg, load[0], pad_waste[0], intra_recv[0], cross_recv[0], intra_sent[0], cross_sent[0], pair_extra[0]
        )
        max_f = _gen_ep_v4_rank_fwd_ns(cfg, load[0], pad_waste[0], intra_recv[0], cross_recv[0], pair_extra[0])
        for r in range(1, ranks):
            b = _gen_ep_v4_rank_bwd_ns(
                cfg, load[r], pad_waste[r], intra_recv[r], cross_recv[r], intra_sent[r], cross_sent[r], pair_extra[r]
            )
            f = _gen_ep_v4_rank_fwd_ns(cfg, load[r], pad_waste[r], intra_recv[r], cross_recv[r], pair_extra[r])
            if b > max_b:
                max_b = b
                crit_b = r
            if f > max_f:
                max_f = f
                crit_f = r
        improved = False
        for crit in (crit_b, crit_f):
            best_idx = -1
            best_dt = 0
            best_sc = best_score
            for idx_m, (e, d, n) in enumerate(moves):
                o = e // home
                if o != crit and d != crit:
                    continue
                cands = []
                b_o = _gen_ep_v4_rank_bwd_ns(
                    cfg, load[o], pad_waste[o], intra_recv[o], cross_recv[o], intra_sent[o], cross_sent[o], pair_extra[o]
                )
                b_d = _gen_ep_v4_rank_bwd_ns(
                    cfg, load[d], pad_waste[d], intra_recv[d], cross_recv[d], intra_sent[d], cross_sent[d], pair_extra[d]
                )
                f_o = _gen_ep_v4_rank_fwd_ns(cfg, load[o], pad_waste[o], intra_recv[o], cross_recv[o], pair_extra[o])
                f_d = _gen_ep_v4_rank_fwd_ns(cfg, load[d], pad_waste[d], intra_recv[d], cross_recv[d], pair_extra[d])
                if o == crit and avail[e] > 0 and load[d] < capacity:
                    mx = avail[e] if avail[e] < (capacity - load[d]) else (capacity - load[d])
                    gb = b_o - b_d
                    gf = f_o - f_d
                    for raw in (
                        gb // (2 * bwd_row_ns) if gb > 0 else 0,
                        gf // (2 * fwd_row_ns) if gf > 0 else 0,
                        mx,
                    ):
                        if raw <= 0:
                            continue
                        dt = raw if raw < mx else mx
                        if dt < avail[e]:
                            dt = (dt // tile) * tile
                        if dt > 0 and dt not in cands:
                            cands.append(dt)
                elif d == crit and n > tile and load[o] < capacity:
                    mx = (n - tile) if (n - tile) < (capacity - load[o]) else (capacity - load[o])
                    gb = b_d - b_o
                    gf = f_d - f_o
                    for raw in (
                        gb // (2 * bwd_row_ns) if gb > 0 else 0,
                        gf // (2 * fwd_row_ns) if gf > 0 else 0,
                    ):
                        if raw <= 0:
                            continue
                        lim = raw if raw < mx else mx
                        dt = (lim // tile) * tile
                        if dt > 0 and (-dt) not in cands:
                            cands.append(-dt)
                for dt in cands:
                    old_ae = avail[e]
                    new_ae = old_ae - dt
                    new_n = n + dt
                    old_po = pad_waste[o]
                    old_pd = pad_waste[d]
                    pad_waste[o] += (((-new_ae) & 255) if new_ae > 0 else 0) - (((-old_ae) & 255) if old_ae > 0 else 0)
                    pad_waste[d] += (((-new_n) & 255) if new_n > 0 else 0) - (((-n) & 255) if n > 0 else 0)
                    load[o] -= dt
                    load[d] += dt
                    sc = _gen_ep_v4_score_state(
                        ranks, capacity, cfg, load, pad_waste, intra_recv, cross_recv, intra_sent, cross_sent, pair_extra
                    )
                    load[o] += dt
                    load[d] -= dt
                    pad_waste[o] = old_po
                    pad_waste[d] = old_pd
                    if sc < best_sc:
                        best_sc = sc
                        best_idx = idx_m
                        best_dt = dt
            if best_idx >= 0:
                e, d, n = moves[best_idx]
                o = e // home
                dt = best_dt
                old_ae = avail[e]
                new_ae = old_ae - dt
                new_n = n + dt
                pad_waste[o] += (((-new_ae) & 255) if new_ae > 0 else 0) - (((-old_ae) & 255) if old_ae > 0 else 0)
                pad_waste[d] += (((-new_n) & 255) if new_n > 0 else 0) - (((-n) & 255) if n > 0 else 0)
                avail[e] = new_ae
                load[o] -= dt
                load[d] += dt
                moves[best_idx][2] = new_n
                best_score = best_sc
                improved = True
                break
        if not improved:
            break
    return best_score


def _gen_ep_v4_trial(counts, ranks, home, capacity, cfg, seed):
    k_invalid = (1 << 63) - 1
    k_max_moves = 64
    if ranks < 2 or ranks > 128 or home < 1 or ranks * home > 512:
        return k_invalid, []
    experts = ranks * home
    slot_limit = _gen_ep_v4_slot_limit(home, cfg)
    if any(c < 0 for c in counts) or sum(counts) > ranks * capacity:
        return k_invalid, []

    avail = list(counts)
    load = [0] * ranks
    pad_waste = [0] * ranks
    intra_sent = [0] * ranks
    cross_sent = [0] * ranks
    intra_recv = [0] * ranks
    cross_recv = [0] * ranks
    recv_cnt = [0] * ranks
    pair_extra = [0] * ranks
    saturated = [False] * ranks
    for e in range(experts):
        o = e // home
        load[o] += avail[e]
        if avail[e] > 0:
            pad_waste[o] += (-avail[e]) & 255

    best_score = _gen_ep_v4_score_state(
        ranks, capacity, cfg, load, pad_waste, intra_recv, cross_recv, intra_sent, cross_sent, pair_extra
    )
    if seed == 0 or slot_limit <= 0:
        return best_score, []

    total = sum(counts)
    avg = (total + ranks - 1) // ranks
    tile = cfg["tile_rows"]
    rpn = cfg["ranks_per_node"]
    intra_only = 1 <= seed <= 12
    prefer_whole = (seed & 1) == 1
    min_move = cfg["min_replica_rows"] if ((seed >> 1) & 1) else tile
    if intra_only:
        idx = seed - 1
        max_owner_fan = 2 + (idx & 3)
        slack_pct = (0, 2, 5)[(idx >> 2) % 3]
    elif seed >= 25:
        max_owner_fan = 8
        slack_pct = (-2, 0, 2, 4, 6, 8, 12)[(seed - 25) % 7]
    else:
        idx = seed - 13
        max_owner_fan = 2 + (idx & 3)
        slack_pct = (-2, 0, 3)[(idx >> 2) % 3]

    if slack_pct >= 0:
        target_load = avg + (avg * slack_pct) // 100
    else:
        target_load = avg - (avg * (-slack_pct)) // 100
    recv_slack_pct = slack_pct if slack_pct > 4 else 4
    recv_target = avg + (avg * recv_slack_pct) // 100

    moves = []
    best_count = 0

    for _ in range(k_max_moves):
        has_overflow = any(load[r] > capacity for r in range(ranks))
        donor = -1
        donor_key = -1
        for r in range(ranks):
            if saturated[r] and not has_overflow:
                continue
            if not has_overflow and (intra_sent[r] + cross_sent[r]) >= max_owner_fan:
                continue
            if has_overflow:
                if load[r] <= capacity:
                    continue
                key = load[r]
            else:
                if load[r] <= target_load:
                    continue
                if (intra_recv[r] + cross_recv[r]) > 0:
                    continue
                f = _gen_ep_v4_rank_fwd_ns(cfg, load[r], pad_waste[r], intra_recv[r], cross_recv[r], pair_extra[r])
                b = _gen_ep_v4_rank_bwd_ns(
                    cfg, load[r], pad_waste[r], intra_recv[r], cross_recv[r], intra_sent[r], cross_sent[r], pair_extra[r]
                )
                key = f + b
            if key > donor_key:
                donor_key = key
                donor = r
        if donor < 0:
            break

        donor_base = donor * home
        largest_e = -1
        largest_v = 0
        for j in range(home):
            e = donor_base + j
            if avail[e] > largest_v:
                largest_v = avail[e]
                largest_e = e
        if largest_e < 0 or largest_v < tile:
            saturated[donor] = True
            if has_overflow:
                break
            continue

        donor_node = donor // rpn
        num_passes = 3 if has_overflow else 1
        best_exp = -1
        best_dst = -1
        best_take = 0
        best_metric = k_invalid
        old_bo = _gen_ep_v4_rank_bwd_ns(
            cfg, load[donor], pad_waste[donor], intra_recv[donor], cross_recv[donor],
            intra_sent[donor], cross_sent[donor], pair_extra[donor]
        )

        for p_lvl in range(num_passes):
            allow_cross = (not intra_only) or (p_lvl >= 1)
            allow_relax = p_lvl >= 2
            for d in range(ranks):
                if d == donor or recv_cnt[d] >= slot_limit:
                    continue
                cross = (d // rpn) != donor_node
                if cross and not allow_cross:
                    continue
                if not allow_relax and (intra_sent[d] + cross_sent[d] > 0):
                    continue
                cap_room = capacity - load[d]
                if cap_room < tile:
                    continue
                same_pair = any((ej // home) == donor and dj == d for ej, dj, _ in moves)
                if same_pair and not allow_relax:
                    continue

                excess = (load[donor] - capacity) if has_overflow else (load[donor] - target_load)
                half_diff = (load[donor] - load[d]) // 2
                want = excess if excess > half_diff else half_diff
                if not has_overflow and want > load[donor] - target_load:
                    want = load[donor] - target_load
                room = cap_room if has_overflow else (recv_target - load[d])
                if room > cap_room:
                    room = cap_room
                if room < tile:
                    if not has_overflow:
                        continue
                    room = cap_room
                if want > room:
                    want = room
                if want < min_move and not has_overflow:
                    continue

                cand_e = largest_e
                if prefer_whole:
                    fit_e = -1
                    fit_dist = 1 << 60
                    for j in range(home):
                        ej = donor_base + j
                        v = avail[ej]
                        if v < min_move or v > room:
                            continue
                        if any(e0 == ej and d0 == d for e0, d0, _ in moves):
                            continue
                        dist = abs(v - want)
                        if v <= want + 3 * tile and dist < fit_dist:
                            fit_dist = dist
                            fit_e = ej
                    max_tol = (3 * tile) if (3 * tile) > (want // 4) else (want // 4)
                    if fit_e >= 0 and fit_dist <= max_tol:
                        cand_e = fit_e

                if any(e0 == cand_e and d0 == d for e0, d0, _ in moves):
                    continue
                exp_rows = avail[cand_e]
                take = exp_rows if (cand_e != largest_e) else (want if want < exp_rows else exp_rows)
                if take < exp_rows:
                    if exp_rows - take <= tile and exp_rows <= room:
                        take = exp_rows
                    else:
                        take = (take // tile) * tile
                if take < min_move and not has_overflow:
                    continue
                if take <= 0 or take > room:
                    continue

                new_load_d = load[d] + take
                new_pad_d = pad_waste[d] + ((-take) & 255)
                n_ir = intra_recv[d] + (0 if cross else 1)
                n_cr = cross_recv[d] + (1 if cross else 0)
                n_pe = pair_extra[d] + (1 if same_pair else 0)
                f_d = _gen_ep_v4_rank_fwd_ns(cfg, new_load_d, new_pad_d, n_ir, n_cr, n_pe)
                b_d = _gen_ep_v4_rank_bwd_ns(
                    cfg, new_load_d, new_pad_d, n_ir, n_cr, intra_sent[d], cross_sent[d], n_pe
                )
                new_pad_o = (
                    pad_waste[donor]
                    + (((-(exp_rows - take)) & 255) if (exp_rows - take) > 0 else 0)
                    - (((-exp_rows) & 255) if exp_rows > 0 else 0)
                )
                new_bo = _gen_ep_v4_rank_bwd_ns(
                    cfg, load[donor] - take, new_pad_o, intra_recv[donor], cross_recv[donor],
                    intra_sent[donor] + (0 if cross else 1), cross_sent[donor] + (1 if cross else 0),
                    pair_extra[donor] + (1 if same_pair else 0),
                )
                own_marginal = (new_bo - old_bo) + cfg["bwd_row_ns"] * take
                if own_marginal < 0:
                    own_marginal = 0
                metric = f_d + b_d + own_marginal
                if take == exp_rows:
                    metric -= 25000
                if metric < best_metric:
                    best_metric = metric
                    best_exp = cand_e
                    best_dst = d
                    best_take = take
            if best_dst >= 0:
                break

        if best_dst < 0 or best_take <= 0:
            if has_overflow:
                break
            saturated[donor] = True
            continue

        cross = (best_dst // rpn) != donor_node
        same_pair = any((ej // home) == donor and dj == best_dst for ej, dj, _ in moves)
        old_pad_o = ((-avail[best_exp]) & 255) if avail[best_exp] > 0 else 0
        avail[best_exp] -= best_take
        new_pad_o = ((-avail[best_exp]) & 255) if avail[best_exp] > 0 else 0
        pad_waste[donor] += new_pad_o - old_pad_o
        load[donor] -= best_take
        load[best_dst] += best_take
        pad_waste[best_dst] += (-best_take) & 255
        recv_cnt[best_dst] += 1
        if cross:
            cross_sent[donor] += 1
            cross_recv[best_dst] += 1
        else:
            intra_sent[donor] += 1
            intra_recv[best_dst] += 1
        if same_pair:
            pair_extra[best_dst] += 1
            pair_extra[donor] += 1
        moves.append([best_exp, best_dst, best_take])
        cur_score = _gen_ep_v4_score_state(
            ranks, capacity, cfg, load, pad_waste, intra_recv, cross_recv, intra_sent, cross_sent, pair_extra
        )
        if cur_score < best_score:
            best_score = cur_score
            best_count = len(moves)

    moves = moves[:best_count]
    if not moves or best_score >= k_invalid:
        return best_score, [tuple(m) for m in moves]

    # Rebuild exact state at best_count for Phase-2 Polish.
    avail = list(counts)
    load = [0] * ranks
    pad_waste = [0] * ranks
    intra_sent = [0] * ranks
    cross_sent = [0] * ranks
    intra_recv = [0] * ranks
    cross_recv = [0] * ranks
    recv_cnt = [0] * ranks
    pair_extra = [0] * ranks
    for i, (e, d, n) in enumerate(moves):
        o = e // home
        sp = any((moves[j][0] // home) == o and moves[j][1] == d for j in range(i))
        avail[e] -= n
        load[d] += n
        pad_waste[d] += (-n) & 255
        recv_cnt[d] += 1
        if (o // rpn) != (d // rpn):
            cross_sent[o] += 1
            cross_recv[d] += 1
        else:
            intra_sent[o] += 1
            intra_recv[d] += 1
        if sp:
            pair_extra[d] += 1
            pair_extra[o] += 1
    for e in range(experts):
        o = e // home
        v = avail[e]
        load[o] += v
        if v > 0:
            pad_waste[o] += (-v) & 255
    best_score = _gen_ep_v4_score_state(
        ranks, capacity, cfg, load, pad_waste, intra_recv, cross_recv, intra_sent, cross_sent, pair_extra
    )

    best_score = _gen_ep_v4_row_tune_polish(
        ranks, home, capacity, cfg, avail, load, pad_waste,
        intra_recv, cross_recv, intra_sent, cross_sent, pair_extra, moves, best_score,
    )

    for _ in range(6):
        if len(moves) >= k_max_moves:
            break
        crit = 0
        crit_b = _gen_ep_v4_rank_bwd_ns(
            cfg, load[0], pad_waste[0], intra_recv[0], cross_recv[0], intra_sent[0], cross_sent[0], pair_extra[0]
        )
        for r in range(1, ranks):
            b = _gen_ep_v4_rank_bwd_ns(
                cfg, load[r], pad_waste[r], intra_recv[r], cross_recv[r], intra_sent[r], cross_sent[r], pair_extra[r]
            )
            if b > crit_b:
                crit_b = b
                crit = r
        if (intra_recv[crit] + cross_recv[crit]) > 0:
            break
        crit_base = crit * home
        best_e = -1
        best_v = 0
        for j in range(home):
            e = crit_base + j
            if avail[e] > best_v:
                best_v = avail[e]
                best_e = e
        if best_e < 0 or best_v < tile:
            break

        crit_node = crit // rpn
        best_add = None
        best_sc = best_score
        for d in range(ranks):
            if d == crit or recv_cnt[d] >= slot_limit:
                continue
            cross = (d // rpn) != crit_node
            if intra_only and cross:
                continue
            if (intra_sent[d] + cross_sent[d]) > 0:
                continue
            if any((ej // home) == crit and dj == d for ej, dj, _ in moves):
                continue
            cap_room = capacity - load[d]
            if cap_room < tile:
                continue
            b_d = _gen_ep_v4_rank_bwd_ns(
                cfg, load[d], pad_waste[d], intra_recv[d], cross_recv[d], intra_sent[d], cross_sent[d], pair_extra[d]
            )
            num = crit_b - b_d
            if num <= 0:
                continue
            want = num // (2 * cfg["bwd_row_ns"])
            if want > cap_room:
                want = cap_room
            if want < min_move:
                continue

            cand_es = [best_e]
            fit_e = -1
            fit_dist = 1 << 60
            for j in range(home):
                ej = crit_base + j
                v = avail[ej]
                if v < min_move or v > cap_room:
                    continue
                dist = abs(v - want)
                if dist < fit_dist:
                    fit_dist = dist
                    fit_e = ej
            if fit_e >= 0 and fit_e != best_e:
                cand_es.append(fit_e)

            for e in cand_es:
                exp_rows = avail[e]
                takes = []
                if exp_rows <= cap_room and exp_rows >= min_move:
                    takes.append(exp_rows)
                t_al = want if want < exp_rows else exp_rows
                if t_al > cap_room:
                    t_al = cap_room
                if t_al < exp_rows:
                    t_al = (t_al // tile) * tile
                if t_al >= min_move and t_al not in takes:
                    takes.append(t_al)
                for take in takes:
                    old_ae = avail[e]
                    new_ae = old_ae - take
                    old_po = pad_waste[crit]
                    old_pd = pad_waste[d]
                    pad_waste[crit] += (((-new_ae) & 255) if new_ae > 0 else 0) - (((-old_ae) & 255) if old_ae > 0 else 0)
                    pad_waste[d] += (-take) & 255
                    load[crit] -= take
                    load[d] += take
                    if cross:
                        cross_sent[crit] += 1
                        cross_recv[d] += 1
                    else:
                        intra_sent[crit] += 1
                        intra_recv[d] += 1
                    sc = _gen_ep_v4_score_state(
                        ranks, capacity, cfg, load, pad_waste, intra_recv, cross_recv, intra_sent, cross_sent, pair_extra
                    )
                    if cross:
                        cross_sent[crit] -= 1
                        cross_recv[d] -= 1
                    else:
                        intra_sent[crit] -= 1
                        intra_recv[d] -= 1
                    load[crit] += take
                    load[d] -= take
                    pad_waste[crit] = old_po
                    pad_waste[d] = old_pd
                    if sc < best_sc:
                        best_sc = sc
                        best_add = (e, d, take, cross)
        if best_add is None:
            break
        e, d, take, cross = best_add
        old_ae = avail[e]
        new_ae = old_ae - take
        pad_waste[crit] += (((-new_ae) & 255) if new_ae > 0 else 0) - (((-old_ae) & 255) if old_ae > 0 else 0)
        pad_waste[d] += (-take) & 255
        avail[e] = new_ae
        load[crit] -= take
        load[d] += take
        recv_cnt[d] += 1
        if cross:
            cross_sent[crit] += 1
            cross_recv[d] += 1
        else:
            intra_sent[crit] += 1
            intra_recv[d] += 1
        moves.append([e, d, take])
        best_score = best_sc
        best_score = _gen_ep_v4_row_tune_polish(
            ranks, home, capacity, cfg, avail, load, pad_waste,
            intra_recv, cross_recv, intra_sent, cross_sent, pair_extra, moves, best_score,
        )

    return best_score, [tuple(m) for m in moves]


def _device_greedy_fallback(
    source,
    *,
    home,
    slots,
    capacity,
    quota_mode,
    hidden=3584,
    ffn=1792,
    home_budget=None,
):
    """Exact CPU mirror of moonep_rank.cpp's greedy fallback path and guest ordering."""
    ep, experts = source.shape
    totals = source.sum(axis=0).astype(np.int64)
    total_routes = int(totals.sum())
    if total_routes > ep * capacity:
        raise ValueError("receive capacity is smaller than the global route count")
    n = total_routes // ep
    owner_totals = totals.reshape(ep, home).sum(axis=1)
    balance = [int(owner_totals[r]) - n for r in range(ep)]
    z = np.zeros((ep, ep), dtype=np.int64)
    for it in range(ep * ep):
        surplus_rank = 0
        deficit_rank = 0
        max_balance = balance[0]
        min_balance = balance[0]
        for r in range(1, ep):
            v = balance[r]
            if v > max_balance:
                max_balance = v
                surplus_rank = r
            if v < min_balance:
                min_balance = v
                deficit_rank = r
        peak = n + max_balance
        if it == 0 and peak <= capacity and peak * 100 <= n * 115:
            break
        if max_balance <= 0 or min_balance >= 0:
            break
        move_tokens = -min_balance
        z[surplus_rank, deficit_rank] = move_tokens
        balance[surplus_rank] = max_balance - move_tokens
        balance[deficit_rank] = 0

    if home_budget is None:
        if (
            ep == 32
            and home == 8
            and hidden == 3584
            and ffn == 1792
            and n == 32768
            and quota_mode == "proportional"
            and capacity > n
        ):
            eff_home_budget = min(256, capacity - n)
        else:
            eff_home_budget = 0
    else:
        eff_home_budget = int(home_budget)

    alloc = np.zeros((ep, experts), dtype=np.int64)
    for owner in range(ep):
        expert_base = owner * home
        s_alloc = np.zeros((ep, home), dtype=np.int64)
        s_alloc[owner, :] = totals[expert_base : expert_base + home]
        quota = z[owner].copy()
        retained = [0] * home
        left = eff_home_budget if (ep == 32 and home == 8) else 0
        for _ in range(ep + home):
            target_rank = 0
            max_quota = int(quota[0])
            for r in range(1, ep):
                q = int(quota[r])
                if q > max_quota:
                    max_quota = q
                    target_rank = r
            if max_quota <= 0:
                break
            selected_local = 0
            max_rem = int(s_alloc[owner, 0])
            for j in range(1, home):
                rem = int(s_alloc[owner, j])
                if rem > max_rem:
                    max_rem = rem
                    selected_local = j
            if max_rem <= 0:
                break
            take = max_rem if max_rem < max_quota else max_quota
            if left > 0 and 0 < take <= left and (owner // 8) != (target_rank // 8):
                retained[selected_local] += take
                left -= take
            else:
                s_alloc[target_rank, selected_local] += take
            s_alloc[owner, selected_local] = max_rem - take
            quota[target_rank] = max_quota - take
        if left < eff_home_budget and home == 8:
            for j in range(home):
                s_alloc[owner, j] += retained[j]
        alloc[:, expert_base : expert_base + home] = s_alloc

    dest = alloc.T
    copies = np.full((ep, slots), -1, dtype=np.int32)
    for r in range(ep):
        if int(alloc[r].sum()) > capacity:
            raise ValueError("FlexBal placement exceeds max_recv_tokens")
        reps = [(int(dest[e, r]), e) for e in range(experts) if e // home != r and dest[e, r] > 0]
        reps.sort(key=lambda pair: (-pair[0], -pair[1]))
        if len(reps) > slots:
            raise ValueError("FlexBal placement requires more replica slots than available")
        for idx, (_, e) in enumerate(reps):
            copies[r, idx] = e
    quota_arr = _build_source_quota(source, dest, quota_mode)
    return plan_from_quota(source, copies, quota_arr, home_experts=home, max_recv_tokens=capacity)


def plan_general_ep_v4_minimax(
    source_counts,
    *,
    home_experts,
    replica_slots,
    max_recv_tokens,
    hidden=3584,
    ffn=1792,
    dw_dtype="bf16",
    ranks_per_node=8,
    quota_mode="locality",
    num_workers=32,
):
    """Bit-exact CPU mirror of MegaMoeBalance::GeneralEpV4 (2 <= EP <= 128, E <= 512)."""
    source, home = _counts(source_counts, home_experts)
    slots = _integer(replica_slots, "replica_slots", 0, 32)
    capacity = _integer(max_recv_tokens, "max_recv_tokens", 1)
    if quota_mode not in ("interval", "proportional", "locality"):
        raise ValueError(f"unsupported quota_mode: {quota_mode!r}")
    ep, experts = source.shape
    totals = source.sum(axis=0).tolist()
    cfg = _gen_ep_v4_make_config(ep, hidden, ffn, dw_dtype == "fp32", ranks_per_node, max_replica_slots=slots)
    expert_stride = ((experts + 7) // 8) * 8
    max_w = min(int(num_workers), 32)
    can_run = (ep * expert_stride >= 193) and (ep * expert_stride >= 2 * max_w) and (max_w >= 2)
    best_score = (1 << 63) - 1
    best_moves = None
    if can_run:
        for seed in range(max_w):
            sc, mv = _gen_ep_v4_trial(totals, ep, home, capacity, cfg, seed)
            if sc < best_score:
                best_score = sc
                best_moves = mv
    if best_moves is None:
        return _device_greedy_fallback(
            source, home=home, slots=slots, capacity=capacity, quota_mode=quota_mode, hidden=hidden, ffn=ffn
        )
    dest = np.zeros((experts, ep), dtype=np.int64)
    for e in range(experts):
        dest[e, e // home] = totals[e]
    for e, d, n in best_moves:
        dest[e, e // home] -= n
        dest[e, d] += n
    copies = np.full((ep, slots), -1, dtype=np.int32)
    for r in range(ep):
        reps = [(int(dest[e, r]), e) for e in range(experts) if e // home != r and dest[e, r] > 0]
        reps.sort(key=lambda pair: (-pair[0], -pair[1]))
        if len(reps) > slots:
            raise ValueError("replica slot budget exceeded")
        for idx, (_, e) in enumerate(reps):
            copies[r, idx] = e
    quota = _build_source_quota(source, dest, quota_mode)
    return plan_from_quota(source, copies, quota, home_experts=home, max_recv_tokens=capacity)


def plan_v4_minimax(
    source_counts,
    *,
    home_experts,
    replica_slots,
    max_recv_tokens,
    hidden=7168,
    ffn=2560,
    topk=8,
    dtype="w8a8",
    dw_dtype="fp32",
    has_shared=True,
    udma_replica_pull=True,
    v24f_kernel_opt=True,
    ranks_per_node=8,
    quota_mode="interval",
    tile_rows=256,
    min_new_replica_rows=512,
    params=None,
):
    """Build a FixedOwnerPlan minimizing calibrated end-to-end step time max_r T_fwd(r) + max_r T_bwd(r).

    Uses multi-start incremental local search over Identity, Full-Expert-First, and MoonEP starts,
    accounting for straggler barriers, 256-row tile quantization, replica weight pulls, replica dW
    tile/cold-K overhead, and owner gradient reduction (AIV_BW_OWNER_DW1/2_SUM).
    """
    source, home = _counts(source_counts, home_experts)
    slots = _integer(replica_slots, "replica_slots", 0, 32)
    capacity = _integer(max_recv_tokens, "max_recv_tokens", 1)
    tile = _integer(tile_rows, "tile_rows", 1)
    min_rep = _integer(min_new_replica_rows, "min_new_replica_rows", 1)
    if quota_mode not in ("interval", "proportional", "locality"):
        raise ValueError(f"unsupported quota_mode: {quota_mode!r}")

    ep, experts = source.shape
    totals = source.sum(axis=0).tolist()
    total_routes = sum(totals)
    if total_routes > ep * capacity:
        raise ValueError("receive capacity is smaller than the global route count")
    if total_routes == 0 or ep < 2 or slots == 0:
        return identity_plan(source, home_experts=home, replica_slots=slots, max_recv_tokens=capacity)
    if ep > 8:
        return plan_general_ep_v4_minimax(
            source,
            home_experts=home,
            replica_slots=slots,
            max_recv_tokens=capacity,
            hidden=hidden,
            ffn=ffn,
            dw_dtype=dw_dtype,
            ranks_per_node=ranks_per_node,
            quota_mode=quota_mode,
        )

    seq = max(1, int(round(total_routes / (ep * max(1, topk)))))
    cost_params = params if params is not None else V4StepTimeParams()
    ctx = _v4_make_ctx(
        ep, home, seq, hidden, ffn, topk, dtype, dw_dtype,
        udma_replica_pull, v24f_kernel_opt, has_shared, cost_params,
    )

    def polish(start_dest):
        if not _v4_repair_capacity(start_dest, ep, home, slots, capacity, tile):
            return None, float("inf")
        st = _V4MutableState(start_dest, ep, home, slots, ctx)
        best_tot = st.total_time()
        best_dest = [row[:] for row in st.dest]

        for _ in range(ep * home * 2):
            fwd_s = max(range(ep), key=lambda r: st.fwd[r])
            bwd_s = max(range(ep), key=lambda r: st.bwd[r])
            donors = [bwd_s] if fwd_s == bwd_s else [bwd_s, fwd_s]
            rank_tot = [st.fwd[r] + st.bwd[r] for r in range(ep)]
            receivers = sorted(range(ep), key=lambda r: (rank_tot[r], r))[:min(6, ep)]

            best_score = st.total_time() + 0.5 * st.total_reps
            best_move = None

            for src in donors:
                src_load = st.loads[src]
                cand_experts = [src * home + j for j in range(home) if st.dest[src * home + j][src] > 0]
                for e in range(experts):
                    if e // home != src and st.dest[e][src] > 0:
                        cand_experts.append(e)

                for e in cand_experts:
                    avail = st.dest[e][src]
                    o = e // home
                    rcv_list = list(receivers)
                    if src != o and o not in rcv_list:
                        rcv_list.append(o)
                    for rcv in rcv_list:
                        if rcv == src:
                            continue
                        rcv_load = st.loads[rcv]
                        if rcv_load >= capacity:
                            continue
                        is_new_rep = (rcv != o and st.dest[e][rcv] == 0)
                        if is_new_rep and st.rep_cnt[rcv] >= slots:
                            continue

                        gap_half = max(tile, ((max(0, src_load - rcv_load)) // 2 // tile) * tile)
                        takes = set()
                        if avail <= max(src_load - rcv_load + tile * 2, tile * 4) or src != o:
                            takes.add(avail)
                        for mult in (0.5, 0.75, 1.0, 1.25):
                            t = int(round(gap_half * mult / tile)) * tile
                            if 0 < t <= avail:
                                takes.add(t)
                        rem_mod = avail % tile
                        if rem_mod > 0 and avail - rem_mod >= tile:
                            t = min(avail, gap_half + rem_mod)
                            if 0 < t <= avail:
                                takes.add(t)

                        for take in sorted(takes):
                            if is_new_rep and take < min_rep and take < avail:
                                continue
                            if rcv_load + take > capacity:
                                continue
                            tot, reps = st.eval_move(e, src, rcv, take)
                            score = tot + 0.5 * reps
                            if score < best_score - 1.0:
                                best_score = score
                                best_move = (e, src, rcv, take, tot)

            # Pair-spread move: relocate replicas off congested peer links (pair[o][r]>=2) or cyclic owner-receivers.
            for e in range(experts):
                o = e // home
                for r in range(ep):
                    if r == o or st.dest[e][r] <= 0:
                        continue
                    if st.pair[o][r] < 2 and st.owner_fanout[r] == 0:
                        continue
                    take = st.dest[e][r]
                    for rcv in receivers:
                        if rcv == r or st.loads[rcv] + take > capacity:
                            continue
                        if rcv != o and st.dest[e][rcv] == 0 and st.rep_cnt[rcv] >= slots:
                            continue
                        tot, reps = st.eval_move(e, r, rcv, take)
                        score = tot + 0.5 * reps
                        if score < best_score - 1.0:
                            best_score = score
                            best_move = (e, r, rcv, take, tot)

            if best_move is None:
                for e in range(experts):
                    o = e // home
                    for r in range(ep):
                        if r == o or st.dest[e][r] <= 0 or st.dest[e][r] > 3 * tile:
                            continue
                        take = st.dest[e][r]
                        for rcv in range(ep):
                            if rcv == r or (rcv != o and st.dest[e][rcv] == 0):
                                continue
                            if st.loads[rcv] + take > capacity:
                                continue
                            tot, reps = st.eval_move(e, r, rcv, take)
                            score = tot + 0.5 * reps
                            if score < best_score - 1.0:
                                best_score = score
                                best_move = (e, r, rcv, take, tot)

            if best_move is None:
                break
            e, src, rcv, take, tot = best_move
            st.apply_move(e, src, rcv, take)
            if tot < best_tot:
                best_tot = tot
                best_dest = [row[:] for row in st.dest]

        return best_dest, best_tot

    dest_id = [[0] * ep for _ in range(experts)]
    for e, c in enumerate(totals):
        dest_id[e][e // home] = c

    starts = [
        dest_id,
        _v4_full_expert_start(totals, ep, home, slots, capacity, tile),
        _v4_moonep_start(totals, ep, home, slots, capacity, tile),
        _v4_acyclic_pair_spread_start(totals, ep, home, slots, capacity, tile),
    ]
    best_dest, best_tot = None, float("inf")
    for s_dest in starts:
        d, t = polish(s_dest)
        if d is not None and t < best_tot:
            best_dest, best_tot = d, t
    if best_dest is None:
        raise ValueError("v4 minimax planner cannot meet receive capacity with this replica budget")

    dest_arr = np.asarray(best_dest, dtype=np.int64)
    copies = np.full((ep, slots), -1, dtype=np.int32)
    for r in range(ep):
        reps = [(int(dest_arr[e, r]), e) for e in range(experts) if e // home != r and dest_arr[e, r] > 0]
        reps.sort(key=lambda pair: (-pair[0], -pair[1]))
        if len(reps) > slots:
            raise ValueError("replica slot budget exceeded")
        for idx, (_, e) in enumerate(reps):
            copies[r, idx] = e

    quota = _build_source_quota(source, dest_arr, quota_mode)
    return plan_from_quota(source, copies, quota, home_experts=home, max_recv_tokens=capacity)


def remap_physical_ids_fast(plan, source_rank, logical_ids):
    """Vectorized NumPy route materialization, bit-identical to remap_physical_ids."""
    if not isinstance(plan, FixedOwnerPlan):
        raise TypeError("expected FixedOwnerPlan")
    rank = _integer(source_rank, "source_rank", 0, plan.world_size - 1)
    ids = _array(logical_ids, "logical_ids")
    if ids.ndim != 2 or not 1 <= ids.shape[1] <= min(32, plan.num_experts):
        raise ValueError("logical_ids must have shape [tokens, TopK], with TopK in [1, min(32, E)]")
    if ids.size and np.any(ids >= plan.num_experts):
        raise ValueError("logical expert ID is out of range")
    flat = ids.ravel()
    n_experts = plan.num_experts
    actual = np.bincount(flat, minlength=n_experts)
    if not np.array_equal(actual, plan.source_counts[rank]):
        raise ValueError("local route histogram does not match the frozen plan")

    phys_map = np.full((n_experts, plan.world_size), -1, dtype=np.int32)
    p2l = plan.physical_to_logical
    for dst in range(plan.world_size):
        for slot in range(plan.physical_slots):
            ex = int(p2l[dst, slot])
            if ex >= 0:
                phys_map[ex, dst] = dst * plan.physical_slots + slot

    # Stable sort groups identical experts in exact token-major, TopK-major ordinal order.
    order = np.argsort(flat, kind="stable")
    sorted_ex = flat[order]
    result_sorted = np.empty(flat.shape, dtype=np.int32)
    ends = np.cumsum(actual, dtype=np.int64)
    starts = np.empty_like(ends)
    starts[0] = 0
    starts[1:] = ends[:-1]
    rank_quota = plan.source_quota[rank]
    for e in np.flatnonzero(actual):
        pos = int(starts[e])
        for dst in np.flatnonzero(rank_quota[e]):
            cnt = int(rank_quota[e, dst])
            result_sorted[pos:pos + cnt] = phys_map[e, dst]
            pos += cnt
    result = np.empty(flat.shape, dtype=np.int32)
    result[order] = result_sorted
    return result.reshape(ids.shape)


def plan_expert_balance(source_counts, *, home_experts, replica_slots, max_recv_tokens,
                        tile_rows=256, min_transfer_rows=256, min_gain_rows=0,
                        quota_mode="interval"):
    """Build a deterministic greedy row plan, subject to a hard receive limit.

    Busy owners donate their largest remaining experts to the least loaded
    eligible ranks. Whole ``tile_rows`` transfers are preferred; exact tails
    can complete an existing replica. A new replica receives at least
    ``min_transfer_rows``. Ties use rank/expert IDs, and final replica slots use
    ascending logical IDs. This heuristic does not claim optimal placement.

    If identity fits, adoption requires both a positive peak receive-count
    improvement of at least ``min_gain_rows`` and a strictly lower peak tile
    load. Each rank's tile load sums ``ceil(expert_rows / tile_rows)`` across
    its physical experts. This proxy rejects extra tail fragmentation; it does
    not predict end-to-end execution time, weight traffic, or overlap.

    Otherwise capacity repair takes priority over both gain thresholds.
    Unreachable capacity raises ``ValueError`` instead of returning a truncated
    or invalid plan. The caller can increase capacity or replica budget and
    retry explicitly.
    """
    source, home = _counts(source_counts, home_experts)
    slots = _integer(replica_slots, "replica_slots", 0, 32)
    capacity = _integer(max_recv_tokens, "max_recv_tokens", 1)
    tile = _integer(tile_rows, "tile_rows", 1)
    minimum = _integer(min_transfer_rows, "min_transfer_rows", 1)
    gain = _integer(min_gain_rows, "min_gain_rows")
    if quota_mode not in ("interval", "proportional", "locality"):
        raise ValueError(f"unsupported quota_mode: {quota_mode!r}")
    ep, experts = source.shape
    totals = source.sum(axis=0)
    destination = np.zeros((experts, ep), dtype=np.int64)
    for expert in range(experts):
        destination[expert, expert // home] = totals[expert]
    load = destination.sum(axis=0)
    initial_peak = int(load.max())
    initial_peak_tiles = int(((destination + tile - 1) // tile).sum(axis=0).max())
    total = int(load.sum())
    if total > ep * capacity:
        raise ValueError("receive capacity is smaller than the global route count")
    replicas = [set() for _ in range(ep)]

    def move_towards(target):
        for owner in sorted(range(ep), key=lambda rank: (-int(load[rank]), rank)):
            while load[owner] > target:
                moved = False
                expert_order = sorted(range(owner * home, (owner + 1) * home),
                                      key=lambda expert: (-int(destination[expert, owner]), expert))
                for expert in expert_order:
                    available = int(destination[expert, owner])
                    if not available:
                        continue
                    for rank in sorted(range(ep), key=lambda r: (int(load[r]), r)):
                        if rank == owner or load[rank] >= target:
                            continue
                        existing = expert in replicas[rank]
                        if not existing and len(replicas[rank]) >= slots:
                            continue
                        needed = max(int(load[owner] - target), 1 if existing else minimum)
                        take = min(needed, available, int(target - load[rank]))
                        if take <= 0 or (not existing and take < minimum):
                            continue
                        rounded = take // tile * tile
                        if rounded >= (1 if existing else minimum):
                            take = rounded
                        destination[expert, owner] -= take
                        destination[expert, rank] += take
                        load[owner] -= take
                        load[rank] += take
                        replicas[rank].add(expert)
                        moved = True
                        break
                    if moved:
                        break
                if not moved:
                    break

    move_towards((total + ep - 1) // ep)
    if int(load.max()) > capacity:
        move_towards(capacity)
    if int(load.max()) > capacity:
        raise ValueError("greedy placement cannot meet receive capacity with this replica/minimum-row budget")
    improvement = initial_peak - int(load.max())
    peak_tiles = int(((destination + tile - 1) // tile).sum(axis=0).max())
    if initial_peak <= capacity and (improvement <= 0 or improvement < gain or peak_tiles >= initial_peak_tiles):
        return identity_plan(source, home_experts=home, replica_slots=slots, max_recv_tokens=capacity)
    copies = np.full((ep, slots), -1, dtype=np.int32)
    for rank, values in enumerate(replicas):
        ordered = sorted(values)
        copies[rank, :len(ordered)] = ordered
    return plan_from_quota(source, copies, _build_source_quota(source, destination, quota_mode),
                           home_experts=home, max_recv_tokens=capacity)


def remap_physical_ids(plan, source_rank, logical_ids):
    """CPU oracle for local stable-ordinal route materialization.

    Route order is token-major then TopK slot. Input counts must match exactly
    the source histogram used to build the plan. Repeated experts within one
    token are rejected, matching the new MegaMoE public input contract.
    """
    if not isinstance(plan, FixedOwnerPlan):
        raise TypeError("expected FixedOwnerPlan")
    rank = _integer(source_rank, "source_rank", 0, plan.world_size - 1)
    ids = _array(logical_ids, "logical_ids")
    if ids.ndim != 2 or not 1 <= ids.shape[1] <= min(32, plan.num_experts):
        raise ValueError("logical_ids must have shape [tokens, TopK], with TopK in [1, min(32, E)]")
    if ids.size and np.any(ids >= plan.num_experts):
        raise ValueError("logical expert ID is out of range")
    ordered = np.sort(ids, axis=1)
    if np.any(ordered[:, 1:] == ordered[:, :-1]):
        raise ValueError("repeated logical experts within one token are unsupported")
    actual = np.bincount(ids.ravel(), minlength=plan.num_experts)
    if not np.array_equal(actual, plan.source_counts[rank]):
        raise ValueError("local route histogram does not match the frozen plan")
    ends = plan.source_quota[rank].cumsum(axis=1, dtype=np.int64)
    ordinals = np.zeros(plan.num_experts, dtype=np.int64)
    slot_for = {}
    for destination, row in enumerate(plan.physical_to_logical):
        for slot, expert in enumerate(row):
            if expert >= 0:
                slot_for[destination, int(expert)] = slot
    result = np.empty(ids.shape, dtype=np.int32)
    for index, expert in enumerate(ids.ravel()):
        expert = int(expert)
        destination = int(np.searchsorted(ends[expert], ordinals[expert], side="right"))
        ordinals[expert] += 1
        result.ravel()[index] = destination * plan.physical_slots + slot_for[destination, expert]
    return result
