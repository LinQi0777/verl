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

import json
import math
from dataclasses import replace
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import ray
from hydra import compose, initialize_config_module
from hydra.utils import instantiate
from omegaconf import OmegaConf

from verl.trainer.config import ElasticityConfig
from verl.trainer.ppo.v1 import elasticity as el
from verl.workers.rollout import llm_server as probe


def _snapshot(train=1, width=1):
    ranks = tuple(range((8 - 2 * train) // width))
    devices = tuple(el.DeviceAssignment(i, "train", i // 2) for i in range(2 * train))
    devices += tuple(el.DeviceAssignment(i, "rollout", (i - 2 * train) // width) for i in range(2 * train, 8))
    topo = el.AllocationTopology(8, 2, width, train, len(ranks), 2, 8, 4, 8, devices=devices)
    dl = el.DataloaderMetrics(
        16, 20, 32, max_outstanding_groups=32, completed_groups_in_window=8, window_duration_seconds=85.2
    )
    ro = el.RolloutPoolMetrics(
        len(ranks),
        len(ranks),
        12,
        ranks,
        tuple((r, 12 // len(ranks)) for r in ranks),
        max_concurrent_requests_per_replica=16,
    )
    tr = el.TrainerMetrics(0, 62.6, 5, 10, 30, 5)
    return el.ElasticitySnapshot(1000, 1, 5, topo, dl, ro, tr)


def _change(snap, **sources):
    return replace(snap, **{name: replace(getattr(snap, name), **values) for name, values in sources.items()})


def test_elasticity_hydra_default_is_off_and_matches_dataclass():
    with initialize_config_module(config_module="verl.trainer.config", version_base=None):
        raw = compose(config_name="ppo_trainer").trainer.v1.separate_async.elasticity
    assert raw.mode == "off" and len(raw) == 11
    assert instantiate(raw, _convert_="partial") == ElasticityConfig()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mode": "resize"},
        {"min_train_replicas": True},
        {"max_rollout_replicas": False},
        {"min_rollout_replicas": 2, "max_rollout_replicas": 1},
        {"min_rollout_replicas": 0},
        {"eligible_devices": [1, 1]},
        {"protected_devices": [-1]},
        {"protected_devices": [0, 0]},
        {"eligible_devices": [True]},
        {"max_observation_age_seconds": float("inf")},
        {"max_observation_age_seconds": float("nan")},
        {"max_observation_age_seconds": False},
    ],
)
def test_elasticity_config_rejects_invalid_bounds_and_types(kwargs):
    with pytest.raises(ValueError):
        ElasticityConfig(**kwargs)


def test_elasticity_history_resets_window_on_alloc_or_membership_change():
    snap = _snapshot()
    h = el.ElasticityHistory().record_snapshot(snap, bottleneck="train", measured_supply_time_per_update=11)
    nxt = _change(snap, trainer={"global_step": 6})
    assert h.record_snapshot(nxt, bottleneck="train").sustained_pressure_steps == 2
    for changed in [replace(nxt, allocation_generation=2), _change(nxt, topology={"devices": ()})]:
        fresh = h.record_snapshot(changed, bottleneck="train")
        assert fresh.sustained_pressure_steps == 1 and not fresh.recent_supply_times_per_update
    assert h.reset_pressure().last_supply_cursor is None
    assert h.observation_count(1, 6) == 1


def test_derive_ray_device_namespace_int_vs_opaque_multinode():
    a, b = (el.PlacementToken("accel", "a", accel_id=str(i)) for i in range(2))
    assert el.derive_ray_device_namespace_and_ids((b, a), 2) == ("int_device_id", {a: 0, b: 1})
    c = replace(a, node_id="b")
    assert el.derive_ray_device_namespace_and_ids((c, a), 2) == ("opaque_ray", {a: 0, c: 1})
    with pytest.raises(ValueError):
        el.derive_ray_device_namespace_and_ids((a, a), 2)


def test_validate_device_map_gates_opaque_ray_node_local_ids():
    snap = _snapshot()
    devices = tuple(
        replace(d, placement=el.PlacementToken("accel", str(i // 2), accel_id=str(i % 2)))
        for i, d in enumerate(snap.topology.devices)
    )
    local = tuple((r, (r % 2,)) for r in range(6))
    snap = _change(snap, rollout={"replica_devices": local})
    assert not el.validate_device_map(snap)
    assert el.validate_device_map(_change(snap, topology={"devices": devices, "device_namespace": "opaque_ray"}))


@pytest.mark.parametrize(
    ("changes", "allowed"),
    [
        ({}, True),
        ({"ulysses_sp_size": 3}, False),
        ({"force_group_size": 3}, False),
        ({"force_group_size": 2, "shuffle": True}, False),
        ({"vpp_divisor": 9}, False),
        ({"use_dynamic_bsz": False, "micro_batch_size_per_gpu": 3}, False),
        ({"use_dynamic_bsz": False, "micro_batch_size_per_gpu": 2, "vpp_divisor": 4}, True),
        ({"mini_batch_mode": "fixed_prompt", "vpp_divisor": 9}, True),
    ],
)
def test_check_target_batch_constraints_matches_balanced_batches(changes, allowed):
    assert el.check_target_batch_constraints(replace(_snapshot().topology, **changes), 2) is allowed


def test_check_step_switch_overlap_rejects_train_and_allows_disjoint():
    snap = _change(_snapshot(), topology={"hybrid_switch_enabled": True})
    cfg = ElasticityConfig(mode="shadow", eligible_devices=[0, 2])
    assert el.check_step_switch_overlap(snap, cfg)
    assert not el.check_step_switch_overlap(snap, replace(cfg, protected_devices=[0]))
    job = {
        "trainer": {"nnodes": 1, "n_gpus_per_node": 2},
        "actor_rollout_ref": {"actor": {}, "rollout": {"nnodes": 1, "n_gpus_per_node": 6}},
    }
    with pytest.raises(ValueError, match="overlaps"):
        el.validate_elasticity_config(job, cfg, {"enable_switch": True}, device_assignments=snap.topology.devices)
    with pytest.raises(ValueError, match="outside"):
        el.validate_elasticity_config(job, replace(cfg, eligible_devices=[8]), {})


def _worker_snapshot(restart=0):
    s = _snapshot()
    slots = tuple(el.PlacementToken("accel", "node", accel_id=str(i)) for i in range(8))
    actors = tuple(el.ActorIncarnation(str(i), restart if i == 2 else 0, i + 18, 1) for i in range(8))
    devices = tuple(replace(d, placement=slots[i], incarnation=actors[i]) for i, d in enumerate(s.topology.devices))
    return _change(
        s,
        topology=dict(devices=devices, device_namespace="int_device_id"),
        rollout=dict(
            replica_placements=tuple((i, (slots[i + 2],)) for i in range(6)),
            replica_actor_incarnations=tuple((i, (actors[i + 2],)) for i in range(6)),
        ),
    )


def test_device_map_cross_checks_rollout_worker_evidence():
    s = _worker_snapshot()
    assert el.validate_device_map(s)
    assert el.validate_device_map(_change(s, rollout={"replica_actor_incarnations": ()}))
    assert not el.validate_device_map(replace(s, rollout=_worker_snapshot(1).rollout))
    slots = s.rollout.replica_placements
    assert not el.validate_device_map(_change(s, rollout={"replica_placements": ((0, slots[1][1]), *slots[1:])}))
    actors = s.rollout.replica_actor_incarnations
    assert not el.validate_device_map(_change(s, rollout={"replica_actor_incarnations": actors[1:]}))


_ACTIVITY = [
    (None, None, (), False),
    (1, 6, (), False),
    (True, 6, (True,) + (False,) * 5, False),
    (1, 6, (True,) * 6, False),
    (6, 6, (1,) * 6, False),
    (6, 6, (), True),
    (6, 6, (True,) * 6, True),
    (5, 6, (False,) + (True,) * 5, True),
]


@pytest.mark.parametrize(("active", "total", "flags", "allowed"), _ACTIVITY)
def test_capacity_uses_verified_activity(active, total, flags, allowed):
    ro = dict(active_replicas=active, total_replicas=total, replica_active=tuple(enumerate(flags)))
    cfg = ElasticityConfig(mode="shadow", min_rollout_replicas=4)
    assert el.check_surviving_rollout_capacity(_change(_snapshot(), rollout=ro), cfg, (0, 1)) is allowed


def test_check_surviving_rollout_capacity_counts_only_active_healthy():
    snap = _snapshot()
    cfg = ElasticityConfig(mode="shadow", min_rollout_replicas=4)
    assert el.check_surviving_rollout_capacity(snap, cfg, (0, 1))
    for key in ("replica_active", "replica_health"):
        changed = _change(snap, rollout={key: ((2, False),)})
        assert not el.check_surviving_rollout_capacity(changed, cfg, (0, 1))
    loaded = _change(snap, rollout={"total_inflight_requests": 55})
    assert not el.check_surviving_rollout_capacity(loaded, cfg, (0, 1))


def test_select_donor_devices_picks_whole_replica_least_inflight():
    snap = _change(_snapshot(width=2), rollout={"inflight_by_replica": ((0, 8), (1, 2), (2, 2))})
    cfg = ElasticityConfig(mode="shadow")
    assert el.select_donor_devices(snap, cfg, "expand_train") == ((4, 5), (1,))
    assert el.select_donor_devices(snap, replace(cfg, protected_devices=[4]), "expand_train") == ((6, 7), (2,))
    assert el.select_donor_devices(_snapshot(train=2), cfg, "shrink_train") == ((2, 3), (1,))


_SHADOW = ElasticityConfig(mode="shadow", min_rollout_replicas=4)


def _prior(snap, bn="train"):
    previous = _change(snap, trainer={"global_step": snap.trainer.global_step - 1})
    return el.ElasticityHistory().record_snapshot(previous, bottleneck=bn)


def _shrink():
    return _change(
        _snapshot(train=2),
        dataloader={"sampleable_groups": 0, "completed_groups_in_window": 2, "window_duration_seconds": 120},
        trainer={"sample_wait_seconds": 20, "update_duration_seconds": 32},
    )


@pytest.mark.parametrize(("active", "total", "flags", "allowed"), _ACTIVITY)
def test_policy_and_freshness_require_consistent_activity(active, total, flags, allowed):
    s = _snapshot()
    plan = el.decide(s, _prior(s), _SHADOW).plan
    ro = dict(active_replicas=active, total_replicas=total, replica_active=tuple(enumerate(flags)))
    current = _change(s, rollout=ro)
    decision = el.decide(current, _prior(s), _SHADOW)
    assert decision.telemetry_valid is allowed and bool(decision.plan) is allowed
    assert el.validate_plan_freshness(plan, current, _SHADOW, now=1000).valid is allowed


def test_freshness_rejects_partial_and_rebuilt_donor_restart():
    s, restarted = _worker_snapshot(), _worker_snapshot(1)
    plan = el.decide(s, _prior(s), _SHADOW).plan
    assert plan.donor_replica_ids == (0, 1)
    assert el.validate_plan_freshness(plan, s, _SHADOW, now=1000).valid
    partial = replace(s, rollout=restarted.rollout)
    for current, reason in [(partial, "invalid_device_mapping"), (restarted, "membership_changed")]:
        assert el.validate_plan_freshness(plan, current, _SHADOW, now=1000) == el.PlanValidationResult(
            False, "cancel", (reason,)
        )


def test_decide_mode_off_and_lifecycle_busy_keep_allocation():
    s = _snapshot()
    assert el.decide(s, _prior(s), ElasticityConfig()).reason == "elasticity_disabled"
    for key in ("validation_in_progress", "checkpoint_in_progress", "recovery_in_progress"):
        d = el.decide(_change(s, trainer={key: True}), _prior(s), _SHADOW)
        assert d.reason == "lifecycle_busy" and not d.telemetry_valid and d.plan is None


@pytest.mark.parametrize("stamp", [969.0, 1000.1, float("nan"), float("inf")])
def test_decide_stale_or_future_skew_observation_fails_closed(stamp):
    s = _change(_snapshot(), rollout={"observed_at": stamp})
    d = el.decide(s, _prior(s), _SHADOW, now=1000.0)
    assert d.is_stale and not d.telemetry_valid and d.action == "keep"


@pytest.mark.parametrize(
    ("source", "key", "value"),
    [
        ("dataloader", "sampleable_groups", None),
        ("rollout", "active_replicas", True),
        ("rollout", "total_inflight_requests", -1),
        ("trainer", "sample_wait_seconds", float("inf")),
        ("trainer", "update_duration_seconds", 0),
        ("trainer", "optimizer_update", None),
    ],
)
def test_decide_missing_or_invalid_critical_metric_refuses_resize(source, key, value):
    s = _change(_snapshot(), **{source: {key: value}})
    d = el.decide(s, _prior(s), _SHADOW)
    assert f"{source}.{key}" in d.missing_critical_metrics and not d.telemetry_valid and not d.plan


def test_decide_missing_optional_metrics_falls_back_to_core():
    s = _snapshot()
    d = el.decide(s, _prior(s), _SHADOW)
    assert d.plan and not d.used_optional_metrics and "multiturn.tool_wait_ratio" in d.missing_optional_metrics
    assert d.tool_wait_discount_factor == 1


def test_estimate_rates_delta_cursor_weighting_and_negative_delta_not_measured():
    s = _change(_snapshot(), dataloader={"completed_groups_in_window": None, "consumed_groups_total": 10})
    h = el.ElasticityHistory().record_snapshot(s, bottleneck="none")
    nxt = _change(
        s, trainer={"optimizer_update": 12}, dataloader={"sampleable_groups": 20, "consumed_groups_total": 18}
    )
    train, supply, sync, measured = el.estimate_current_rates(nxt, h)
    assert measured and supply == pytest.approx((2 * train + sync) * 4 / 12)
    reset = _change(nxt, dataloader={"consumed_groups_total": 9})
    assert not el.estimate_current_rates(reset, h)[3]
    assert not el.estimate_current_rates(replace(nxt, allocation_generation=2), h)[3]


def test_tool_wait_discount_and_zero_execution_slots_block_shrink():
    s = _shrink()
    for fields in [
        {"tool_wait_ratio": 0.9},
        {"tool_wait_seconds": 9, "total_turn_seconds": 10},
        {"available_execution_slots": 0},
    ]:
        blocked = _change(s, multiturn=fields)
        d = el.decide(blocked, _prior(s, "rollout"), _SHADOW)
        assert d.bottleneck == "tool_bound" and d.action == "keep" and d.tool_wait_discount_factor <= 0.11


def test_rfc_9268_eight_device_expand_shrink_and_replay_determinism():
    s = _change(_snapshot(), trainer={"prepared_overlap_seconds": 10})
    for snap, bn, action, target in [
        (s, "train", "expand_train", (2, 4)),
        (_shrink(), "rollout", "shrink_train", (1, 6)),
    ]:
        h = _prior(snap, bn)
        d = el.decide(snap, h, _SHADOW)
        assert d == el.decide(snap, h, _SHADOW)
        assert d.plan and d.plan.direction == action and d.plan.is_trial
        assert (d.plan.target_train_replicas, d.plan.target_rollout_replicas) == target
        assert d.selected_candidate.worst_case_loss_seconds <= d.selected_candidate.trial_budget_seconds
    # Replay a single prior four-device update. The cold-start scaling prior is tested separately.
    measured = _change(_snapshot(train=2), trainer={"update_duration_seconds": 32.465})
    prior = el.ElasticityHistory().record_snapshot(measured, bottleneck="none")
    prior = prior.record_snapshot(_change(s, trainer={"global_step": 4}), bottleneck="train")
    c = el.decide(s, prior, _SHADOW).selected_candidate
    fc = c.switch_next_estimates[0]
    assert fc.current_seconds == pytest.approx(520.8)
    assert fc.proposed_seconds == pytest.approx(298.5, abs=0.1)
    assert c.trial_budget_seconds == pytest.approx(188.9, abs=0.1)
    strict = el.PolicyThresholds(trial_budget_seconds=0, low_gain_overhead_factor=2)
    assert not el.decide(s, _prior(s), _SHADOW, thresholds=strict).plan


@pytest.mark.parametrize("overlap", [0.0, 4.0, 15.0])
def test_immediate_vs_deferred_forecast_duration_independent_check(overlap):
    s = _change(_snapshot(), trainer={"prepared_overlap_seconds": overlap})
    c = el.decide(s, _prior(s), _SHADOW).selected_candidate
    immediate, deferred = c.switch_next_estimates[0], c.defer_one_cycle_estimates[0]
    post = 62.6 / (2 * 0.96)
    assert immediate.proposed_seconds == pytest.approx(max(0, 10 - overlap) + 18.8 + 8 * post + 4 * 5)
    assert deferred.proposed_seconds == pytest.approx(2 * 62.6 + 5 + 18.8 + 6 * post + 3 * 5)
    assert immediate.overlap_credit_seconds == min(10, overlap) and deferred.overlap_credit_seconds == 10


def test_one_update_horizon_early_clear_zero_reverse_cost():
    s = _change(_snapshot(), trainer={"remaining_updates": 1})
    d = el.decide(s, _prior(s), _SHADOW)
    assert d.action == "keep" and not d.candidates[0].defer_one_cycle_estimates
    assert d.candidates[0].switch_next_estimates[2].switch_back_cost_seconds == 0


def test_same_step_history_reuse_requires_matching_alloc_membership_and_bottleneck():
    s = _snapshot()
    h = _prior(s).record_snapshot(s, bottleneck="train")
    assert el.decide(s, h, _SHADOW).plan
    for mismatch in [
        {"last_allocation_key": (9, 1, 6)},
        {"last_membership_identity": ()},
        {"sustained_bottleneck": "rollout"},
    ]:
        d = el.decide(s, replace(h, **mismatch), _SHADOW)
        assert d.plan is None and d.reason == "rejected_insufficient_pressure"


def test_rejected_telemetry_resets_pressure_and_blocks_cold_trial():
    s = _snapshot()
    h = _prior(s)
    assert not el.decide(s, h, _SHADOW, now=1040).telemetry_valid
    assert not el.decide(s, h.reset_pressure(), _SHADOW).plan
    assert not el.decide(_change(s, topology={"placement_invalid": True}), h, _SHADOW).telemetry_valid
    assert not el.decide(_change(s, rollout={"inflight_by_replica": ((0, 12),)}), h, _SHADOW).telemetry_valid


@pytest.mark.parametrize(
    ("update", "version", "expected"),
    [(10, 5, "defer"), (11, 7, "cancel"), (12, 5, "cancel"), (12, 6, "commit"), (13, 6, "cancel")],
)
def test_validate_plan_freshness_commit_defer_and_cancel_matrix(update, version, expected):
    s = _snapshot()
    plan = el.decide(s, _prior(s), _SHADOW, thresholds=el.PolicyThresholds(default_drain_seconds=65)).plan
    assert plan and plan.defer_cycles == 1 and plan.earliest_commit_update == 12
    current = replace(_change(s, trainer={"optimizer_update": update}), weight_version=version)
    result = el.validate_plan_freshness(plan, current, _SHADOW, now=1000)
    assert result.action == expected and result.valid == (expected == "commit")


def test_validate_plan_freshness_rejects_changed_donor_or_membership_identity():
    s = _snapshot()
    plan = el.decide(s, _prior(s), _SHADOW).plan
    assert el.validate_plan_freshness(plan, s, _SHADOW, now=1040).action == "defer"
    assert el.validate_plan_freshness(plan, s, _SHADOW, now=1000).valid
    assert not el.validate_plan_freshness(replace(plan, donor_replica_ids=(3, 4)), s, _SHADOW, now=1000).valid
    actor = el.ActorIncarnation("x", 1, 22, 1001)
    changed = _change(
        s, topology={"devices": (replace(s.topology.devices[0], incarnation=actor), *s.topology.devices[1:])}
    )
    for current in [changed, replace(s, allocation_generation=3), _change(s, topology={"force_group_size": 3})]:
        assert el.validate_plan_freshness(plan, current, _SHADOW, now=1000).action == "cancel"


def _observed_trainer(width=2, shard=2):
    config = OmegaConf.create(
        {
            "data": {"train_batch_size": 8},
            "trainer": {"nnodes": 1, "n_gpus_per_node": width, "v1": {}},
            "actor_rollout_ref": {
                "actor": {
                    "ppo_mini_batch_size": 4,
                    "use_dynamic_bsz": True,
                    "strategy": "fsdp2",
                    "fsdp_config": {"fsdp_size": shard},
                },
                "rollout": {"nnodes": 1, "n_gpus_per_node": 6, "n": 8},
            },
        }
    )
    return SimpleNamespace(
        config=config,
        parameter_sync_step=2,
        global_steps=5,
        total_training_steps=20,
        timing_raw={"update_actor": 125.2, "gen": 0.0, "update_weights": 5.0},
        _elasticity_generation=1,
        hybrid_rollout_config=SimpleNamespace(enable_switch=False),
        _batch_row_constraints=lambda *args: (None, 1),
        resource_pool_manager=SimpleNamespace(resource_pool_dict={}),
        actor_rollout_wg=SimpleNamespace(workers=[]),
    )


def _int_rollout(start=2):
    return replace(_snapshot().rollout, replica_devices=tuple((r, (r + start,)) for r in range(6)))


def test_observer_timestamps_after_reads_and_collects_missing_optional():
    events = []

    def read(*args, **kwargs):
        events.append("loader")
        assert kwargs["consumption_version"] == 6
        return {"observed_at": 998, "sampleable_groups": 1, "consumption_version": 6}

    def pool(name, timeout_seconds):
        events.append("pool")
        assert name == "standalone" and timeout_seconds == 3
        return {"pool_present": True, **vars(_int_rollout())}

    loader = el.StreamingDataloaderObserverAdapter(
        SimpleNamespace(get_elasticity_metrics=read), consumption_version_getter=lambda: 6
    )
    rollout = el.LLMServerManagerObserverAdapter(SimpleNamespace(get_elasticity_metrics=pool), timeout_seconds=3)
    trainer = el.SeparateAsyncTrainerObserverAdapter(_observed_trainer(), clock=lambda: 999)

    def clock():
        events.append("clock")
        return 1000

    s = el.ElasticityObserver(loader, rollout, trainer, clock=clock).observe()
    assert events == ["loader", "pool", "clock"] and s.observed_at == 1000
    assert s.trainer.update_duration_seconds == 62.6 and s.trainer.optimizer_update == 10 and s.weight_version == 5
    assert "multiturn.tool_wait_ratio" in s.missing_optional_metrics and el.validate_device_map(s)


def test_observer_adapter_timeout_cancels_and_prevents_rpc_stacking(monkeypatch):
    ref = object()
    remote = Mock(return_value=ref)
    handle = SimpleNamespace(get_elasticity_metrics=SimpleNamespace(remote=remote))
    get = Mock(side_effect=[ray.exceptions.GetTimeoutError("timeout"), {"sampleable_groups": 4, "observed_at": 1000}])
    wait = Mock(side_effect=[([], [ref]), ([ref], [])])
    cancel = Mock()
    for name, fn in (("get", get), ("wait", wait), ("cancel", cancel)):
        monkeypatch.setattr(ray, name, fn)
    adapter = el.StreamingDataloaderObserverAdapter(handle, timeout_seconds=0.2)
    assert adapter.read_dataloader_metrics().sampleable_groups is None
    cancel.assert_called_once_with(ref, force=False)
    assert adapter.read_dataloader_metrics().sampleable_groups is None
    remote.assert_called_once()
    wait.assert_called_once_with([ref], timeout=0)
    assert adapter.read_dataloader_metrics().sampleable_groups == 4 and remote.call_count == 2


@pytest.mark.parametrize("exc", [TypeError("internal"), ray.exceptions.RayError("unavailable")])
def test_observer_adapter_contains_ray_error_and_skips_blind_typeerror_retry(exc):
    fn = Mock(side_effect=exc)
    handle = SimpleNamespace(get_elasticity_metrics=SimpleNamespace(remote=fn))
    assert el.LLMServerManagerObserverAdapter(handle).read_rollout_metrics() == el.RolloutPoolMetrics()
    fn.assert_called_once_with("standalone", timeout_seconds=5.0)


def test_rollout_adapter_non_pd_fallback_and_pd_no_fallback():
    targets = SimpleNamespace(replica_world_sizes=[2, 2])
    method = Mock(return_value=targets)
    handle = SimpleNamespace(get_pool_weight_transfer_targets=lambda name: method(name))
    for pd in (True, None, False):
        ro = el.LLMServerManagerObserverAdapter(handle, disaggregation_enabled=pd).read_rollout_metrics()
        assert ro.total_replicas == (2 if pd is False else None)
        assert ro.active_replicas is None
    method.assert_called_once_with("standalone")


def _pg_fixture(monkeypatch, t, spec=(("CPU", 1),)):
    t.resource_pool_manager.resource_pool_dict["global_pool"] = SimpleNamespace(pgs=[object()])

    def extract(pool, width):
        return tuple(("pg_bundle", "node", "train", i, None) for i in range(width)), spec

    monkeypatch.setattr(probe, "_extract_pg_bundle_placements", extract)
    tokens = tuple((r, (el.PlacementToken("pg_bundle", "node", "rollout", r),)) for r in range(6))
    return replace(_snapshot().rollout, replica_placements=tokens)


@pytest.mark.parametrize(
    ("train", "rollout", "allowed"),
    [
        ({"CPU": 3, "GPU": 1}, {"CPU": 2, "GPU": 1}, True),
        ({"CPU": 3, "GPU": 1}, {"CPU": 2, "GPU": 2}, False),
        ({"CPU": 3, "GPU": 1}, {"CPU": 2, "NPU": 1}, False),
        ({"CPU": 3, "GPU": 1}, {"CPU": 3}, False),
        ({"CPU": 3}, {"CPU": 2, "GPU": 1}, False),
        ({"CPU": 3}, {"CPU": 2}, False),
        ({"CPU": 3}, {"CPU": 3}, True),
    ],
)
def test_trainer_adapter_compares_resources_across_roles(monkeypatch, train, rollout, allowed):
    t = _observed_trainer()
    ro = _pg_fixture(monkeypatch, t, tuple(train.items()))
    specs = tuple((r, tuple(rollout.items())) for r in ro.replica_ids)
    adapter = el.SeparateAsyncTrainerObserverAdapter(t)
    topo = adapter.read_topology(replace(ro, replica_bundle_resources=specs))
    assert (not topo.placement_invalid) is allowed
    if allowed:
        mixed = ((0, tuple(dict(rollout, CPU=4).items())), *specs[1:])
        assert adapter.read_topology(replace(ro, replica_bundle_resources=mixed)).placement_invalid


def test_trainer_adapter_preserves_multi_shard_group_hsdp_allocations(monkeypatch):
    t = _observed_trainer(8, 4)
    t._elasticity_force_group_size = 2
    t.config.actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size = 2
    ro = _pg_fixture(monkeypatch, t)
    topo = el.SeparateAsyncTrainerObserverAdapter(t).read_topology(ro)
    assert (topo.train_replicas, topo.shard_group_size, topo.total_devices) == (2, 4, 14)
    assert [d.replica_id for d in topo.devices if d.owner == "train"] == [0] * 4 + [1] * 4
    assert topo.force_group_size == topo.ulysses_sp_size == 2
    assert el.validate_device_map(replace(_snapshot(), topology=topo, rollout=ro))


def test_trainer_adapter_rejects_conflicting_ray_evidence_with_int_rollout_map(monkeypatch):
    t = _observed_trainer()
    t.actor_rollout_wg.device_ids = (0, 1)
    adapter = el.SeparateAsyncTrainerObserverAdapter(t)
    assert not adapter.read_topology(_int_rollout()).placement_invalid
    _pg_fixture(monkeypatch, t)
    assert adapter.read_topology(_int_rollout()).placement_invalid


def test_trainer_adapter_shared_deadline_and_blocking_read_stall_guard(monkeypatch):
    t = _observed_trainer()
    ro = _pg_fixture(monkeypatch, t)
    adapter = el.SeparateAsyncTrainerObserverAdapter(t, timeout_seconds=0.25)
    executor = adapter._blocking_exec()
    bounded = Mock(wraps=executor.run_sync)
    monkeypatch.setattr(executor, "run_sync", bounded)
    monkeypatch.setattr(ray, "get", lambda refs, timeout: refs)

    def read(fn):
        return ("node", (), "train")

    workers = [SimpleNamespace(rank=r, __ray_call__=SimpleNamespace(remote=read)) for r in range(2)]
    t.actor_rollout_wg.workers = workers
    monkeypatch.setattr(probe, "_get_live_actor_state", lambda w: (str(w.rank), 0, 42, 5))
    topo = adapter.read_topology(ro)
    assert not topo.placement_invalid and topo.devices[1].incarnation.actor_id == "1"
    assert bounded.call_count == 3 and len({c.args[1] for c in bounded.call_args_list}) == 1
    release = Event()
    stall = Mock(side_effect=lambda w: release.wait(2))
    monkeypatch.setattr(probe, "_get_live_actor_state", stall)
    try:
        assert adapter.read_topology(ro).placement_invalid
        assert adapter.read_topology(ro).placement_invalid
        stall.assert_called_once()
    finally:
        release.set()


def test_trainer_adapter_reads_pr9047_idle_ratio_and_extra_pool_rejection():
    t = _observed_trainer()
    t._pending_sync_metrics = {"separate_async/trainer/idle_ratio": 0.2, "separate_async/rollouter/idle_ratio": 0.7}
    adapter = el.SeparateAsyncTrainerObserverAdapter(t)
    assert adapter.read_trainer_metrics().trainer_idle_ratio == 0.2 and adapter.read_rollouter_idle_ratio() == 0.7
    t.resource_pool_manager.resource_pool_dict["reward_pool"] = object()
    assert adapter.read_topology(_int_rollout()).placement_invalid


def _logged_decision():
    s = _snapshot()
    d = el.decide(s, _prior(s), _SHADOW)
    return s, replace(d, observation_age_seconds=math.nan, plan=replace(d.plan, expected_savings_seconds=math.inf))


def test_format_decision_log_record_sanitizes_non_finite_and_sets_applied_false():
    record = el.format_decision_log_record(*_logged_decision())
    json.dumps(record, allow_nan=False)
    assert record["applied"] is False and record["observation_age_seconds"] is None
    assert record["plan"]["expected_savings_seconds"] is None


def test_shadow_decision_logger_emits_strict_json_and_writes_jsonl(tmp_path, caplog):
    path = tmp_path / "logs" / "decisions.jsonl"
    logger = el.ShadowDecisionLogger(log_path=str(path))
    for _ in range(2):
        logger.emit(*_logged_decision())
    lines = path.read_text().splitlines()
    assert len(lines) == 2 and [json.loads(line) for line in lines] == list(logger.records)
    assert "NaN" not in lines[0] and "Infinity" not in lines[0]
    assert lines[0] in caplog.text


def test_shadow_decision_logger_swallows_oserror_and_bounds_ring_buffer(tmp_path, caplog):
    args = _logged_decision()
    logger = el.ShadowDecisionLogger(log_path=str(tmp_path))
    logger.emit(*args)
    assert "Failed to append" in caplog.text
    quiet = el.ShadowDecisionLogger(enabled=False, log_path=str(tmp_path / "disabled"))
    for version in range(260):
        quiet.emit(args[0], replace(args[1], weight_version=version))
    assert len(quiet.records) == 256 and quiet.records[0]["weight_version"] == 4
    assert not (tmp_path / "disabled").exists()


def test_decision_to_metrics_drops_non_finite_values():
    _, decision = _logged_decision()
    metrics = el.decision_to_metrics(decision)
    assert metrics["separate_async/elasticity/should_resize"] == 1.0
    assert all(math.isfinite(v) for v in metrics.values())
    assert not any(key.endswith(("observation_age_seconds", "expected_savings_seconds")) for key in metrics)


def test_format_decision_log_record_includes_pending_plan_freshness_check():
    args = _logged_decision()
    assert "pending_plan_check" not in el.format_decision_log_record(*args)
    check = el.PlanValidationResult(False, "cancel", ("membership_changed",))
    record = el.format_decision_log_record(*args, pending_plan_check=check)
    assert record["pending_plan_check"] == {"valid": False, "action": "cancel", "reasons": ["membership_changed"]}
