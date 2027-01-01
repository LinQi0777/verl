# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Deterministic, read-only recommendations at a weight publication boundary."""

import math
from dataclasses import dataclass, replace
from statistics import fmean

from verl.trainer.config import ElasticityConfig

from .constraints import (
    _active_rollout_ranks,
    check_step_switch_overlap,
    check_surviving_rollout_capacity,
    check_target_batch_constraints,
    select_donor_devices,
    validate_device_map,
)
from .types import (
    AllocationPlan,
    CandidateEvaluation,
    ElasticityDecision,
    ElasticityHistory,
    ElasticitySnapshot,
    HandoffCostStats,
    PlanValidationResult,
    ScenarioEstimate,
    canonical_membership_identity,
    collect_missing_optional_metrics,
)


@dataclass(frozen=True)
class PolicyThresholds:
    """Internal priors for RFC 9268's eight-device example."""

    horizon_updates: int = 8
    min_observations_for_steady_state: int = 3
    safety_margin_seconds: float = 10.0
    safety_margin_ratio: float = 0.05
    low_gain_scale_factor: float = 0.25
    low_gain_overhead_factor: float = 1.15
    low_gain_donor_penalty: float = 1.4
    early_clear_fraction: float = 0.25
    trial_budget_seconds: float = 240.0
    trial_budget_ratio: float = 0.85
    sustained_pressure_steps: int = 2
    tool_wait_discount_weight: float = 1.0
    min_rollout_headroom_ratio: float = 0.15
    scaling_efficiency: float = 0.96
    default_expand_pause_seconds: float = 18.8
    default_shrink_pause_seconds: float = 7.8
    default_drain_seconds: float = 10.0
    default_rollout_startup_seconds: float = 25.0
    default_overlap_credit_ratio: float = 1.0


DEFAULT_THRESHOLDS = PolicyThresholds()


def _number(x, minimum=0):
    return type(x) in (int, float) and math.isfinite(x) and x >= minimum


def _count(x, minimum=0):
    return type(x) is int and x >= minimum


def _observation_error(snap, cfg, now):
    dl, ro, tr, topo = snap.dataloader, snap.rollout, snap.trainer, snap.topology
    times = [snap.observed_at] + [m.observed_at for m in (dl, ro, tr, snap.multiturn) if m.observed_at is not None]
    if (
        not all(_number(t) for t in [now, *times])
        or max(times) > now + 1e-6
        or now - min(times) > cfg.max_observation_age_seconds
    ):
        return "stale_observation", (), math.inf if not all(_number(t) for t in [now, *times]) else now - min(times)
    age = now - min(times)
    critical = {
        "dataloader.sampleable_groups": _count(dl.sampleable_groups),
        "dataloader.outstanding_groups": _count(dl.outstanding_groups),
        "dataloader.unfinished_sessions": _count(dl.unfinished_sessions),
        "rollout.total_replicas": _count(ro.total_replicas, 1) and ro.total_replicas == topo.rollout_replicas,
        "rollout.active_replicas": _count(ro.active_replicas, 1) and ro.active_replicas <= topo.rollout_replicas,
        "rollout.total_inflight_requests": _count(ro.total_inflight_requests),
        "trainer.sample_wait_seconds": _number(tr.sample_wait_seconds),
        "trainer.update_duration_seconds": _number(tr.update_duration_seconds) and tr.update_duration_seconds > 0,
        "trainer.optimizer_update": _count(tr.optimizer_update),
        "trainer.global_step": _count(tr.global_step),
        "allocation_generation": _count(snap.allocation_generation),
        "weight_version": _count(snap.weight_version),
    }
    missing = tuple(name for name, valid in critical.items() if not valid)
    if missing:
        return "missing_critical_metrics", missing, age
    if tr.checkpoint_in_progress or tr.validation_in_progress or tr.recovery_in_progress:
        return "lifecycle_busy", (), age
    if dl.input_exhausted:
        return "input_exhausted", (), age
    if tr.remaining_updates is not None and not _count(tr.remaining_updates, 1):
        return "insufficient_horizon", (), age
    if topo.disaggregation_enabled or topo.actor_strategy != "fsdp2":
        return "unsupported_layout", (), age
    if (
        not all(
            _count(v, 1)
            for v in (
                topo.parameter_sync_step,
                topo.ppo_mini_batch_size,
                topo.rollout_n,
                topo.rollout_replica_size,
                topo.shard_group_size,
            )
        )
        or topo.train_batch_size != topo.ppo_mini_batch_size * topo.parameter_sync_step
    ):
        return "invalid_topology", (), age
    if not validate_device_map(snap):
        return "invalid_device_mapping", (), age
    if _active_rollout_ranks(snap) is None:
        return "invalid_rollout_activity", (), age
    loads = dict(ro.inflight_by_replica)
    if loads and (
        set(loads) != set(ro.replica_ids)
        or not all(map(_count, loads.values()))
        or sum(loads.values()) != ro.total_inflight_requests
    ):
        return "invalid_replica_load", (), age
    if check_step_switch_overlap(snap, cfg):
        return "step_switch_device_overlap", (), age
    return "", (), age


def compute_tool_wait_discount(snapshot, thresholds=DEFAULT_THRESHOLDS):
    """Discount extra rollout capacity when tool calls limit throughput."""
    mt = snapshot.multiturn
    if mt.available_execution_slots == 0:
        return 0.0
    ratio = mt.tool_wait_ratio
    if not _number(ratio):
        if not (_number(mt.tool_wait_seconds) and _number(mt.total_turn_seconds) and mt.total_turn_seconds):
            return 1.0
        ratio = mt.tool_wait_seconds / mt.total_turn_seconds
    return max(0.0, 1 - thresholds.tool_wait_discount_weight * min(1.0, ratio))


def estimate_current_rates(snapshot: ElasticitySnapshot, history: ElasticityHistory):
    """Return train, supply and sync seconds, and whether supply was measured."""
    topo, dl, tr = snapshot.topology, snapshot.dataloader, snapshot.trainer
    batch = topo.ppo_mini_batch_size
    train = tr.update_duration_seconds
    sync = tr.weight_sync_seconds if _number(tr.weight_sync_seconds) else 0.0
    if _count(dl.completed_groups_in_window, 1) and _number(dl.window_duration_seconds) and dl.window_duration_seconds:
        return train, batch * dl.window_duration_seconds / dl.completed_groups_in_window, sync, True
    key = snapshot.allocation_generation, topo.train_replicas, topo.rollout_replicas
    same = history.last_allocation_key == key and history.last_membership_identity == canonical_membership_identity(
        snapshot
    )
    cursor = history.last_supply_cursor
    updates = topo.parameter_sync_step
    if same and cursor and _count(cursor.optimizer_update) and tr.optimizer_update > cursor.optimizer_update:
        updates = tr.optimizer_update - cursor.optimizer_update
        if _count(dl.consumed_groups_total) and _count(cursor.consumed_groups_total):
            consumed = dl.consumed_groups_total - cursor.consumed_groups_total
            supplied = dl.sampleable_groups - cursor.sampleable_groups + consumed
            if consumed >= 0 and supplied > 0:
                now = snapshot.observed_at if dl.observed_at is None else dl.observed_at
                elapsed = max(now - cursor.observed_at, updates * train + tr.sample_wait_seconds + sync)
                return train, batch * elapsed / supplied, sync, True
    fallback = train + tr.sample_wait_seconds / updates
    if same and not tr.sample_wait_seconds and history.recent_supply_times_per_update:
        fallback = fmean(history.recent_supply_times_per_update)
    return train, fallback, sync, False


def detect_bottleneck(snapshot, train, supply, discount):
    """Classify sustained pressure from batch supply and sample wait."""
    dl, ro, tr = snapshot.dataloader, snapshot.rollout, snapshot.trainer
    ready = dl.sampleable_groups >= snapshot.topology.ppo_mini_batch_size
    waiting = tr.sample_wait_seconds >= max(0.1, 0.05 * train) or (tr.trainer_idle_ratio or 0) > 0.25
    if supply > train * 1.05 or (waiting and not ready and (ro.total_inflight_requests or dl.unfinished_sessions)):
        return "tool_bound" if discount < 0.35 else "rollout"
    return "train" if ready and train > supply * 1.05 else "none"


def enumerate_candidate_allocations(snapshot, cfg, direction, *, measured_supply=None, thresholds=DEFAULT_THRESHOLDS):
    """Consider one whole trainer shard group per decision."""
    topo = snapshot.topology
    delta = 1 if direction == "expand_train" else -1
    train = topo.train_replicas + delta
    rollout = topo.rollout_replicas - delta * (topo.shard_group_size // topo.rollout_replica_size)
    moved, donors = select_donor_devices(snapshot, cfg, direction)
    reasons = []
    if not cfg.min_train_replicas <= train <= (cfg.max_train_replicas or topo.total_devices):
        reasons.append("train_replica_bounds")
    if not cfg.min_rollout_replicas <= rollout <= (cfg.max_rollout_replicas or topo.total_devices):
        reasons.append("rollout_replica_bounds")
    if not check_target_batch_constraints(topo, train):
        reasons.append("batch_divisibility_violation")
    if not donors:
        reasons.append("no_eligible_whole_replica")
    if delta > 0 and rollout > 0:
        projected = None
        if measured_supply:
            updates = min(thresholds.horizon_updates, snapshot.trainer.remaining_updates or thresholds.horizon_updates)
            need = max(0, updates - snapshot.dataloader.sampleable_groups / topo.ppo_mini_batch_size)
            duration = (
                updates
                * snapshot.trainer.update_duration_seconds
                * topo.train_replicas
                / (train * thresholds.scaling_efficiency)
            )
            projected = need * measured_supply * topo.rollout_replicas / (rollout * duration)
        if not check_surviving_rollout_capacity(
            snapshot, cfg, donors, reserve=thresholds.min_rollout_headroom_ratio, projected_utilization=projected
        ):
            reasons.append("insufficient_rollout_capacity")
    return (CandidateEvaluation(direction, train, rollout, moved, donors, not reasons, tuple(reasons)),)


def _simulate_equal_work_seconds(
    snapshot, rates, horizon, *, switch=None, post=None, pause=0.0, startup=0.0, supply_during_pause=True, clear=None
):
    """Simulate equal optimizer work with a finite buffer and piecewise rollout startup."""
    train, supply, sync = rates
    topo, dl = snapshot.topology, snapshot.dataloader
    # Express inventory in optimizer batches. Supply switches only after startup.
    cap = (dl.max_outstanding_groups or math.inf) / topo.ppo_mini_batch_size
    buffer = min(cap, dl.sampleable_groups / topo.ppo_mini_batch_size)
    elapsed = remaining = 0.0
    update, interval = train, supply
    for u in range(horizon):
        if u == switch and (clear is None or u < clear):
            elapsed += pause
            if supply_during_pause:
                buffer = min(cap, buffer + pause / supply)
            update, interval = post
            remaining = startup
        if u == clear:
            update = interval = min(train, supply)
            remaining = 0.0
        if buffer < 1:
            before = min(remaining, (1 - buffer) * supply)
            elapsed += before + max(0.0, 1 - buffer - before / supply) * interval
            remaining -= before
            buffer = 1.0
        duration = update + (sync if (u + 1) % topo.parameter_sync_step == 0 else 0.0)
        before = min(remaining, duration)
        remaining -= before
        buffer = min(cap, buffer - 1 + before / supply + (duration - before) / interval)
        elapsed += duration
    return elapsed


def _handoff(direction, history, p):
    prior = history.latest_handoff_costs(direction)
    if prior:
        return prior
    if direction == "expand_train":
        return HandoffCostStats(
            direction,
            p.default_drain_seconds,
            p.default_expand_pause_seconds,
            overlap_credit_seconds=p.default_drain_seconds * p.default_overlap_credit_ratio,
        )
    return HandoffCostStats(direction, 0.0, p.default_shrink_pause_seconds, p.default_rollout_startup_seconds)


def _evaluate_candidate(candidate, snap, history, rates, discount, p):
    if not candidate.feasible:
        return candidate
    topo, tr = snap.topology, snap.trainer
    horizon = min(p.horizon_updates, tr.remaining_updates or p.horizon_updates)
    train, supply, _ = rates
    expand = candidate.direction == "expand_train"
    cost = _handoff(candidate.direction, history, p)
    reverse = _handoff("shrink_train" if expand else "expand_train", history, p).pause_seconds
    target = candidate.target_train_replicas, candidate.target_rollout_replicas
    obs = history.get_allocation_observation(*target)
    cold = history.observation_count(*target) < p.min_observations_for_steady_state
    train_scale = target[0] / topo.train_replicas
    rollout_scale = 1 + (target[1] / topo.rollout_replicas - 1) * (1 if expand else discount)
    train_post = (obs and obs.mean_update_seconds) or train / (train_scale * p.scaling_efficiency)
    supply_post = (obs and obs.mean_supply_seconds) or supply / rollout_scale
    forecast = train_post, supply_post
    if not cold:
        low = train_post * 1.05, supply_post * 1.05
    elif expand:
        low = (
            train * p.low_gain_overhead_factor / (1 + p.low_gain_scale_factor * (train_scale - 1)),
            supply / rollout_scale * p.low_gain_donor_penalty,
        )
    else:
        low = (
            train / train_scale * p.low_gain_donor_penalty,
            supply * p.low_gain_overhead_factor / (1 + p.low_gain_scale_factor * (rollout_scale - 1)),
        )
    early = max(1, round(horizon * p.early_clear_fraction))
    current = _simulate_equal_work_seconds(snap, rates, horizon)
    cleared = _simulate_equal_work_seconds(snap, rates, horizon, clear=early)
    margin = max(p.safety_margin_seconds, p.safety_margin_ratio * current)
    shortage = (
        snap.dataloader.sampleable_groups / topo.ppo_mini_batch_size + horizon * train_post / supply_post < horizon
    )

    def scenarios(option, switch):
        if switch >= horizon:
            return ()
        available = tr.prepared_overlap_seconds if _number(tr.prepared_overlap_seconds) else 0.0
        if switch:
            available += _simulate_equal_work_seconds(snap, rates, switch)
        credit = min(cost.drain_seconds, cost.overlap_credit_seconds, available)

        def estimate(name, post, overlap, back, clear=None):
            baseline = cleared if clear else current
            proposed = _simulate_equal_work_seconds(
                snap,
                rates,
                horizon,
                switch=switch,
                post=post,
                pause=cost.drain_seconds - overlap + cost.pause_seconds,
                startup=cost.startup_seconds,
                supply_during_pause=not (cold and name == "low_gain"),
                clear=clear,
            )
            saving = baseline - proposed - back
            return ScenarioEstimate(name, option, baseline, proposed, back, overlap, saving, saving >= margin)

        return (
            estimate("forecast", forecast, credit, reverse if expand and shortage else 0.0),
            estimate("low_gain", low, 0.0 if cold else credit, reverse),
            estimate(
                "early_clear",
                forecast,
                credit if switch < early else 0.0,
                reverse if switch < early < horizon else 0.0,
                early,
            ),
        )

    immediate = scenarios("switch_next_publication", 0)
    deferred = scenarios("defer_one_cycle", topo.parameter_sync_step)

    def evaluate(estimates):
        fc, pessimistic, ec = estimates
        budget = min(p.trial_budget_seconds, p.trial_budget_ratio * max(0.0, fc.expected_savings_seconds))
        loss = max(0.0, -pessimistic.expected_savings_seconds, -ec.expected_savings_seconds)
        if not fc.passes_margin or (not cold and not all(e.passes_margin for e in estimates)):
            reason = "rejected_safety_margin"
        elif cold and history.sustained_pressure_steps < p.sustained_pressure_steps:
            reason = "rejected_insufficient_pressure"
        elif cold and loss > budget:
            reason = "rejected_trial_budget"
        else:
            reason = "approved_trial_budget" if cold else "approved_steady_state"
        approved = reason.startswith("approved")
        return replace(
            candidate,
            is_untried=cold,
            is_trial=cold and approved,
            selected_timing=fc.timing_option if approved else None,
            switch_next_estimates=immediate,
            defer_one_cycle_estimates=deferred,
            required_margin_seconds=margin,
            trial_budget_seconds=budget,
            worst_case_loss_seconds=loss,
            approved=approved,
            approval_reason=reason,
        )

    best = evaluate(immediate)
    if deferred:
        other = evaluate(deferred)
        if other.approved and (
            not best.approved or deferred[0].expected_savings_seconds > immediate[0].expected_savings_seconds
        ):
            return other
    return best


def decide(
    snapshot: ElasticitySnapshot,
    history: ElasticityHistory,
    config: ElasticityConfig,
    *,
    now=None,
    thresholds=DEFAULT_THRESHOLDS,
):
    """Recommend a resize without modifying either the snapshot or history."""
    topo, tr = snapshot.topology, snapshot.trainer
    decision = ElasticityDecision(
        snapshot.observed_at,
        snapshot.allocation_generation,
        snapshot.weight_version,
        "keep",
        "elasticity_disabled",
        "none",
        telemetry_valid=False,
    )
    if config.mode == "off":
        return decision
    error, missing, age = _observation_error(snapshot, config, snapshot.observed_at if now is None else now)
    if error:
        return replace(
            decision,
            reason=error,
            is_stale=error == "stale_observation",
            observation_age_seconds=age,
            missing_critical_metrics=missing,
        )
    discount = compute_tool_wait_discount(snapshot, thresholds)
    train, supply, sync, measured = estimate_current_rates(snapshot, history)
    bn = detect_bottleneck(snapshot, train, supply, discount)
    optional = collect_missing_optional_metrics(snapshot.dataloader, snapshot.rollout, tr, snapshot.multiturn)
    decision = replace(
        decision,
        telemetry_valid=True,
        bottleneck=bn,
        observation_age_seconds=age,
        tool_wait_discount_factor=discount,
        used_optional_metrics=discount != 1
        or tr.trainer_idle_ratio is not None
        or snapshot.rollout.rollouter_idle_ratio is not None,
        missing_optional_metrics=tuple(sorted(set(optional) | set(snapshot.missing_optional_metrics))),
    )
    if bn in ("none", "tool_bound"):
        return replace(decision, reason="balanced" if bn == "none" else "tool_wait_discounted")
    curr_mem = canonical_membership_identity(snapshot)
    key = snapshot.allocation_generation, topo.train_replicas, topo.rollout_replicas
    if not (
        history.last_decision_step == tr.global_step
        and history.last_allocation_key == key
        and history.last_membership_identity == curr_mem
        and history.sustained_bottleneck == bn
    ):
        history = history.record_snapshot(
            snapshot, bottleneck=bn, measured_supply_time_per_update=supply if measured else None
        )
    direction = "expand_train" if bn == "train" else "shrink_train"
    (raw,) = enumerate_candidate_allocations(
        snapshot, config, direction, measured_supply=supply if measured else None, thresholds=thresholds
    )
    best = _evaluate_candidate(raw, snapshot, history, (train, supply, sync), discount, thresholds)
    decision = replace(
        decision, candidates=(best,), reason=best.approval_reason if best.feasible else best.rejection_reasons[0]
    )
    if not best.approved:
        return decision
    defer = int(best.selected_timing == "defer_one_cycle")
    estimates = best.defer_one_cycle_estimates if defer else best.switch_next_estimates
    plan = AllocationPlan(
        direction,
        snapshot.allocation_generation,
        snapshot.weight_version + defer,
        topo.train_replicas,
        topo.rollout_replicas,
        best.target_train_replicas,
        best.target_rollout_replicas,
        best.moved_devices,
        best.donor_replica_ids,
        tr.optimizer_update + defer * topo.parameter_sync_step,
        defer,
        best.is_trial,
        estimates[0].expected_savings_seconds,
        snapshot.dataloader.sampleable_groups,
        curr_mem,
    )
    return replace(decision, action=best.selected_timing, selected_candidate=best, plan=plan)


def validate_plan_freshness(
    plan: AllocationPlan,
    snapshot: ElasticitySnapshot,
    config: ElasticityConfig,
    *,
    now: float,
    history=None,
    thresholds=DEFAULT_THRESHOLDS,
):
    """Fence a pending plan against versions, membership, lifecycle and current pressure."""
    topo, update = snapshot.topology, snapshot.trainer.optimizer_update

    def cancel(reason):
        return PlanValidationResult(False, "cancel", (reason,))

    def defer(reason):
        return PlanValidationResult(False, "defer", (reason,))

    if config.mode == "off":
        return cancel("elasticity_disabled")
    if plan.expected_allocation_generation != snapshot.allocation_generation:
        return cancel("allocation_generation_mismatch")
    if (plan.current_train_replicas, plan.current_rollout_replicas) != (topo.train_replicas, topo.rollout_replicas):
        return cancel("allocation_topology_changed")
    if plan.expected_membership_identity != canonical_membership_identity(snapshot):
        return cancel("membership_changed")
    early = not _count(update) or update < plan.earliest_commit_update
    if snapshot.weight_version != plan.expected_weight_version and not (
        early and snapshot.weight_version == plan.expected_weight_version - plan.defer_cycles
    ):
        return cancel("weight_version_mismatch")
    if _count(update) and update > plan.earliest_commit_update:
        return cancel("missed_commit_update")
    error, _, _ = _observation_error(snapshot, config, now)
    if error:
        return (
            defer(error)
            if error in ("lifecycle_busy", "missing_critical_metrics", "stale_observation", "input_exhausted")
            else cancel(error)
        )
    train, supply, _, measured = estimate_current_rates(snapshot, history or ElasticityHistory())
    (candidate,) = enumerate_candidate_allocations(
        snapshot, config, plan.direction, measured_supply=supply if measured else None, thresholds=thresholds
    )
    if not candidate.feasible:
        return cancel(candidate.rejection_reasons[0])
    if (candidate.target_train_replicas, candidate.target_rollout_replicas) != (
        plan.target_train_replicas,
        plan.target_rollout_replicas,
    ):
        return cancel("target_changed")
    if (candidate.moved_devices, candidate.donor_replica_ids) != (plan.moved_devices, plan.donor_replica_ids):
        return cancel("donors_changed")
    bn = detect_bottleneck(snapshot, train, supply, compute_tool_wait_discount(snapshot, thresholds))
    expand = plan.direction == "expand_train"
    if bn == "tool_bound" or bn == ("rollout" if expand else "train"):
        return cancel("bottleneck_reversed")
    if expand and snapshot.dataloader.sampleable_groups < min(
        topo.ppo_mini_batch_size, plan.baseline_sampleable_groups // 2
    ):
        return cancel("sample_supply_invalidated")
    if early:
        return defer("before_earliest_commit_update")
    if not measured and (expand or bn != "rollout"):
        return defer("insufficient_supply_evidence")
    return PlanValidationResult(True, "commit")
