# Copyright (c) 2026, Wanhao Zhang

"""Compatibility imports for the single public CPU placement contract.

DeviceRankPlan snapshots must pass the public remapper's FixedOwnerPlan
type check. Keep the planners, quota helpers and plan class together.
"""

from ..balancing_plan import (
    FixedOwnerPlan,
    V4StepTimeParams,
    _locality_source_quota,
    _proportional_source_quota,
    _source_quota,
    identity_plan,
    plan_expert_balance,
    plan_from_quota,
    plan_v4_minimax,
    remap_physical_ids,
    remap_physical_ids_fast,
)

__all__ = [
    "FixedOwnerPlan", "V4StepTimeParams", "identity_plan", "plan_expert_balance",
    "plan_from_quota", "plan_v4_minimax", "remap_physical_ids", "remap_physical_ids_fast",
    "_locality_source_quota", "_proportional_source_quota", "_source_quota",
]
