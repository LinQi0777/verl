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

"""Synchronous read-only adapters for the separate_async step boundary."""

import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import fields, replace
from typing import Protocol

import ray

from verl.workers.rollout import llm_server as probe

from .types import (
    ActorIncarnation,
    AllocationTopology,
    DataloaderMetrics,
    DeviceAssignment,
    ElasticitySnapshot,
    MultiTurnMetrics,
    PlacementToken,
    RolloutPoolMetrics,
    TrainerMetrics,
    collect_missing_optional_metrics,
    derive_ray_device_namespace_and_ids,
)


class DataloaderObserverProtocol(Protocol):
    """Cached queue statistics."""

    def read_dataloader_metrics(self) -> DataloaderMetrics: ...


class RolloutPoolObserverProtocol(Protocol):
    """Pool membership and load."""

    def read_rollout_metrics(self) -> RolloutPoolMetrics: ...


class TrainerObserverProtocol(Protocol):
    """Training rates, versions and ownership."""

    def read_trainer_metrics(self) -> TrainerMetrics: ...
    def read_topology(self, rollout: RolloutPoolMetrics) -> AllocationTopology: ...
    def read_generation_and_version(self) -> tuple[int, int]: ...
    def read_rollouter_idle_ratio(self) -> float | None: ...


def _cancel(refs):
    for ref in refs:
        with suppress(ray.exceptions.RayError, ValueError, TypeError):
            ray.cancel(ref, force=False)


class _RemoteReader:
    def __init__(self, source, timeout_seconds):
        self.source = source
        self.timeout = timeout_seconds
        self.pending = None

    def _invoke_maybe_remote(self, method, *args, **kwargs):
        """Do not resubmit after a timeout until the previous call has settled."""
        try:
            if self.pending is not None:
                ready, _ = ray.wait([self.pending], timeout=0)
                if not ready:
                    return None
                self.pending = None
            fn = getattr(self.source, method, None)
            if fn is None:
                return None
            if not hasattr(fn, "remote"):
                return fn(*args, **kwargs)
            self.pending = fn.remote(*args, **kwargs)
            try:
                result = ray.get(self.pending, timeout=self.timeout)
            except (ray.exceptions.GetTimeoutError, TimeoutError):
                _cancel([self.pending])
                return None
            self.pending = None
            return result
        except (ray.exceptions.RayError, TypeError, ValueError, AttributeError):
            return None


class StreamingDataloaderObserverAdapter(_RemoteReader):
    """Read the cached loader snapshot at the version that consumes the next batch."""

    def __init__(self, dataloader, *, consumption_version_getter: Callable[[], int] | None = None, timeout_seconds=5.0):
        super().__init__(dataloader, timeout_seconds)
        self._version = consumption_version_getter

    def read_dataloader_metrics(self):
        """An unavailable loader leaves critical metrics unknown."""
        kwargs = {"consumption_version": self._version()} if self._version else {}
        raw = self._invoke_maybe_remote("get_elasticity_metrics", "train", **kwargs)
        if not isinstance(raw, dict) or raw.get("observed_at") is None:
            return DataloaderMetrics()
        if kwargs and raw.get("consumption_version") != kwargs["consumption_version"]:
            return DataloaderMetrics()
        return DataloaderMetrics(**raw)


class LLMServerManagerObserverAdapter(_RemoteReader):
    """Translate the rollout worker wire format into immutable trainer records."""

    def __init__(self, manager, *, pool_name="standalone", disaggregation_enabled=None, timeout_seconds=5.0):
        super().__init__(manager, timeout_seconds)
        self._pool = pool_name
        self._pd = disaggregation_enabled

    def read_rollout_metrics(self):
        """Older non-PD managers expose replica sizes but cannot establish availability."""
        raw = self._invoke_maybe_remote("get_elasticity_metrics", self._pool, timeout_seconds=self.timeout)
        if raw is None and self._pd is False and self.pending is None:
            targets = self._invoke_maybe_remote("get_pool_weight_transfer_targets", self._pool)
            sizes = tuple(getattr(targets, "replica_world_sizes", ()))
            if sizes:
                return RolloutPoolMetrics(total_replicas=len(sizes), replica_world_sizes=sizes)
        if not isinstance(raw, dict) or not raw.get("pool_present") or raw.get("disaggregation_enabled"):
            return RolloutPoolMetrics()
        data = {f.name: raw[f.name] for f in fields(RolloutPoolMetrics) if f.name in raw}
        for name, cls in (("replica_placements", PlacementToken), ("replica_actor_incarnations", ActorIncarnation)):
            data[name] = tuple((r, tuple(cls(*row) for row in rows)) for r, rows in raw.get(name, ()))
        return RolloutPoolMetrics(**data)


def _device_resources(spec):
    # CPU reservations are role-specific on accelerator pools. CPU-only pools must match exactly.
    return tuple((name, count) for name, count in spec if name != "CPU") or spec


class SeparateAsyncTrainerObserverAdapter:
    """Bind trainer ranks and rollout replicas using one deadline for the placement scan."""

    def __init__(self, trainer, *, clock=time.time, timeout_seconds=5.0):
        self._trainer, self._clock, self._timeout = trainer, clock, timeout_seconds
        self._executor = None
        self._pending_workers = []

    def _blocking_exec(self):
        if self._executor is None:
            self._executor = probe._BoundedBlockingExecutor(prefix="elasticity_trainer")
        return self._executor

    def _passive_metric(self, role):
        metrics = getattr(self._trainer, "_pending_sync_metrics", {})
        value = metrics.get(f"separate_async/{role}/idle_ratio")
        return value if type(value) in (float, int) and 0 <= value <= 1 else None

    def read_rollouter_idle_ratio(self):
        """Consume the rollouter idle ratio only when already reported."""
        return self._passive_metric("rollouter")

    def read_trainer_metrics(self):
        """Normalize accumulated actor time to optimizer updates."""
        t = self._trainer
        step, sync = t.global_steps, t.parameter_sync_step
        duration = t.timing_raw.get("update_actor")
        return TrainerMetrics(
            sample_wait_seconds=getattr(t, "_step_sample_wait_seconds", t.timing_raw.get("gen")),
            update_duration_seconds=duration / sync if type(duration) in (int, float) and sync > 0 else None,
            global_step=step,
            optimizer_update=step * sync,
            remaining_updates=max(0, (t.total_training_steps - step) * sync),
            weight_sync_seconds=t.timing_raw.get("update_weights"),
            prepared_overlap_seconds=getattr(t, "_elasticity_prepared_overlap_seconds", 0.0),
            trainer_idle_ratio=self._passive_metric("trainer"),
            checkpoint_in_progress=getattr(t, "_elasticity_checkpoint_active", False),
            validation_in_progress=getattr(t, "_elasticity_validation_active", False),
            recovery_in_progress=getattr(t, "_elasticity_recovery_active", False),
            observed_at=self._clock(),
        )

    def read_generation_and_version(self):
        """Return the shadow generation and published weight version."""
        return self._trainer._elasticity_generation, self._trainer.global_steps

    def _read_pg_binding(self, pools, train_replicas, shard, deadline):
        width = train_replicas * shard
        bindings = set()
        for pool in pools:
            if getattr(pool, "pgs", None) is not None:
                binding = self._blocking_exec().run_sync(
                    lambda p=pool: probe._extract_pg_bundle_placements(p, width), deadline
                )
                bindings.add(binding)
        if len(bindings) > 1:
            raise ValueError("conflicting trainer placement groups")
        return next(iter(bindings), ((), ()))

    def _read_workers(self, workers, width, slots, spec, eff_dl):
        if not workers:
            return slots, ()
        if len(workers) != width:
            raise ValueError("incomplete trainer group")
        if self._pending_workers:
            _, self._pending_workers = ray.wait(
                self._pending_workers, num_returns=len(self._pending_workers), timeout=0
            )
            if self._pending_workers:
                raise TimeoutError("previous trainer probe in flight")

        def live():
            def states():
                return tuple(probe._get_live_actor_state(w) for w in workers)

            return self._blocking_exec().run_sync(states, eff_dl)

        before = live()
        try:
            for worker in workers:
                if time.monotonic() >= eff_dl:
                    raise TimeoutError("trainer scan deadline")
                self._pending_workers.append(worker.__ray_call__.remote(probe._read_worker_placement_info))
            rows = ray.get(self._pending_workers, timeout=max(0.0, eff_dl - time.monotonic()))
        except Exception:
            _cancel(self._pending_workers)
            raise
        self._pending_workers = []
        if live() != before:
            raise ValueError("trainer incarnation changed")
        tokens = probe._parse_probed_placements(rows, width, slots, spec)
        return tokens, tuple(ActorIncarnation(*row) for row in before)

    def _placements(self, topo, ro, width, single_node):
        t = self._trainer
        pools = getattr(getattr(t, "resource_pool_manager", None), "resource_pool_dict", {})
        if set(pools) - {"global_pool"}:
            raise ValueError("extra resource pools are outside the elasticity map")
        wg = getattr(t, "actor_rollout_wg", None)
        pool_sources = (pools.get("global_pool"), getattr(wg, "resource_pool", None))
        unique = {id(p): p for p in pool_sources if p is not None}
        deadline = time.monotonic() + self._timeout
        slots, spec = self._read_pg_binding(unique.values(), topo.train_replicas, topo.shard_group_size, deadline)
        workers = tuple(getattr(wg, "workers", ()))
        train, inc = self._read_workers(workers, width, slots, spec, deadline)
        if workers != tuple(getattr(wg, "workers", ())) or wg is not getattr(t, "actor_rollout_wg", None):
            raise ValueError("trainer changed during probe")
        rollout_specs = {resources for _, resources in ro.replica_bundle_resources}
        if len(rollout_specs) > 1:
            raise ValueError("inconsistent rollout bundle resources")
        if spec and rollout_specs and _device_resources(spec) != _device_resources(next(iter(rollout_specs))):
            raise ValueError("incompatible bundle resources")
        explicit = {
            tuple(ids)
            for source in (*unique.values(), wg)
            for key in ("device_ids", "accelerator_ids")
            if (ids := getattr(source, key, None)) is not None
        }
        if len(explicit) > 1:
            raise ValueError("conflicting trainer device IDs")
        train_ids = next(iter(explicit), ())
        ro_ids = dict(ro.replica_devices)
        placements = dict(ro.replica_placements)
        ranks = ro.replica_ids
        if len(set(ranks)) != topo.rollout_replicas or len(ranks) != topo.rollout_replicas:
            raise ValueError("invalid rollout ranks")
        if ro.replica_world_sizes and ro.replica_world_sizes != (topo.rollout_replica_size,) * len(ranks):
            raise ValueError("unexpected rollout width")
        if any(
            len(dict(rows)) != len(rows) or not set(dict(rows)).issubset(ranks)
            for rows in (
                ro.replica_placements,
                ro.replica_devices,
                ro.replica_actor_incarnations,
                ro.replica_active,
                ro.replica_health,
                ro.inflight_by_replica,
                ro.replica_capacities,
            )
        ):
            raise ValueError("duplicate or unknown replica")
        if ro.replica_active and (
            len(ro.replica_active) != len(ranks) or sum(dict(ro.replica_active).values()) != ro.active_replicas
        ):
            raise ValueError("inconsistent active replica counts")
        if placements:
            tokens = tuple(token for r in ranks for token in placements[r])
            namespace, ids = derive_ray_device_namespace_and_ids(
                tuple(PlacementToken(*row) for row in train) + tokens, topo.total_devices
            )
            resolved = tuple(ids[PlacementToken(*row)] for row in train)
            if train_ids and (namespace != "int_device_id" or resolved != train_ids):
                raise ValueError("trainer placement mismatch")
            train_ids = resolved
            mapped = {r: tuple(ids[token] for token in placements[r]) for r in ranks}
            if namespace == "int_device_id" and ro_ids and ro_ids != mapped:
                raise ValueError("rollout placement mismatch")
            ro_ids = mapped
        else:
            # A partial Ray map cannot establish that integer IDs are job-wide.
            if train or slots or workers:
                raise ValueError("trainer Ray evidence conflicts with integer-only rollout map")
            namespace = "int_device_id"
            if not train_ids and single_node and topo.train_replicas == 1:
                train_ids = tuple(sorted(set(range(topo.total_devices)) - set().union(*ro_ids.values())))
        if len(train_ids) != width or set(ro_ids) != set(ranks):
            raise ValueError("missing placement evidence")
        devices = [
            DeviceAssignment(
                i,
                "train",
                j // topo.shard_group_size,
                placement=PlacementToken(*train[j]) if train else None,
                incarnation=inc[j] if inc else None,
            )
            for j, i in enumerate(train_ids)
        ]
        health, actors = dict(ro.replica_health), dict(ro.replica_actor_incarnations)
        for r in ranks:
            if len(ro_ids[r]) != topo.rollout_replica_size:
                raise ValueError("incomplete rollout replica")
            for j, i in enumerate(ro_ids[r]):
                devices.append(
                    DeviceAssignment(
                        i,
                        "rollout",
                        r,
                        health.get(r, True),
                        placement=placements[r][j] if placements else None,
                        incarnation=actors[r][j] if r in actors else None,
                    )
                )
        if {d.device_id for d in devices} != set(range(topo.total_devices)):
            raise ValueError("overlapping device assignments")
        actor_ids = [d.incarnation.actor_id for d in devices if d.incarnation]
        if len(set(actor_ids)) != len(actor_ids):
            raise ValueError("duplicate actor")
        return replace(topo, devices=tuple(devices), device_namespace=namespace)

    def read_topology(self, rollout: RolloutPoolMetrics):
        """Resolve physical ownership, preserving one training replica per FSDP shard group."""
        trainer = self._trainer
        cfg = trainer.config
        actor, ro = cfg.actor_rollout_ref.actor, cfg.actor_rollout_ref.rollout
        width = cfg.trainer.nnodes * cfg.trainer.n_gpus_per_node
        rollout_width = ro.nnodes * ro.n_gpus_per_node
        fsdp = actor.get("fsdp_config", {})
        shard = fsdp.get("fsdp_size", -1)
        if shard is None or shard == -1:
            shard = width
        valid = type(shard) is int and shard > 0 and width % shard == 0
        size = (
            ro.get("tensor_model_parallel_size", 1)
            * ro.get("data_parallel_size", 1)
            * ro.get("pipeline_model_parallel_size", 1)
        )
        sp = actor.get("ulysses_sequence_parallel_size", 1)
        micro, vpp = trainer._batch_row_constraints("actor", actor)
        topo = AllocationTopology(
            total_devices=width + rollout_width,
            shard_group_size=shard,
            rollout_replica_size=size,
            train_replicas=width // shard if valid else 0,
            rollout_replicas=rollout_width // size,
            parameter_sync_step=trainer.parameter_sync_step,
            train_batch_size=cfg.data.train_batch_size,
            ppo_mini_batch_size=actor.ppo_mini_batch_size,
            rollout_n=ro.n,
            mini_batch_mode=cfg.trainer.v1.get("mini_batch_mode", "fixed_trajectory"),
            use_dynamic_bsz=actor.use_dynamic_bsz,
            micro_batch_size_per_gpu=micro,
            vpp_divisor=vpp,
            ulysses_sp_size=sp if sp > 1 else fsdp.get("ulysses_sequence_parallel_size", 1),
            force_group_size=getattr(trainer, "_elasticity_force_group_size", 1),
            actor_strategy=actor.strategy,
            shuffle=actor.get("shuffle", False),
            disaggregation_enabled=ro.get("disaggregation", {}).get("enabled", False),
            hybrid_switch_enabled=trainer.hybrid_rollout_config.enable_switch,
        )
        if valid and not rollout.placement_invalid and rollout.total_replicas == topo.rollout_replicas:
            try:
                return self._placements(topo, rollout, width, cfg.trainer.nnodes == ro.nnodes == 1)
            except (ValueError, KeyError, TypeError, IndexError, TimeoutError, ray.exceptions.RayError):
                pass
        return replace(topo, placement_invalid=True)


class ElasticityObserver:
    """Assemble a single immutable observation after all remote reads finish."""

    def __init__(
        self,
        dataloader_adapter: DataloaderObserverProtocol,
        rollout_adapter: RolloutPoolObserverProtocol,
        trainer_adapter: TrainerObserverProtocol,
        *,
        clock=time.time,
    ):
        self._dl, self._ro, self._tr = dataloader_adapter, rollout_adapter, trainer_adapter
        self._clock = clock

    def observe(self) -> ElasticitySnapshot:
        """Use completion time so blocking reads count toward source staleness."""
        dl = self._dl.read_dataloader_metrics()
        ro = self._ro.read_rollout_metrics()
        if ro.rollouter_idle_ratio is None:
            ro = replace(ro, rollouter_idle_ratio=self._tr.read_rollouter_idle_ratio())
        tr = self._tr.read_trainer_metrics()
        topo = self._tr.read_topology(ro)
        generation, version = self._tr.read_generation_and_version()
        missing = collect_missing_optional_metrics(dl, ro, tr, MultiTurnMetrics())
        return ElasticitySnapshot(
            self._clock(), generation, version, topo, dl, ro, tr, missing_optional_metrics=missing
        )
