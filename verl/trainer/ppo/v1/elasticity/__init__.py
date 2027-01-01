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

from .constraints import (
    check_step_switch_overlap,
    check_surviving_rollout_capacity,
    check_target_batch_constraints,
    select_donor_devices,
    validate_device_map,
    validate_elasticity_config,
)
from .observer import (
    DataloaderObserverProtocol,
    ElasticityObserver,
    LLMServerManagerObserverAdapter,
    RolloutPoolObserverProtocol,
    SeparateAsyncTrainerObserverAdapter,
    StreamingDataloaderObserverAdapter,
    TrainerObserverProtocol,
)
from .policy import (
    PolicyThresholds,
    compute_tool_wait_discount,
    decide,
    detect_bottleneck,
    enumerate_candidate_allocations,
    estimate_current_rates,
    validate_plan_freshness,
)
from .shadow import (
    ShadowDecisionLogger,
    decision_to_metrics,
    format_decision_log_record,
)
from .types import (
    ActorIncarnation,
    AllocationObservation,
    AllocationPlan,
    AllocationTopology,
    CandidateEvaluation,
    DataloaderMetrics,
    DeviceAssignment,
    ElasticityDecision,
    ElasticityHistory,
    ElasticitySnapshot,
    HandoffCostStats,
    LastSupplyCursor,
    MultiTurnMetrics,
    PlacementToken,
    PlanValidationResult,
    RolloutPoolMetrics,
    ScenarioEstimate,
    TrainerMetrics,
    canonical_membership_identity,
    collect_missing_optional_metrics,
    derive_ray_device_namespace_and_ids,
)

__all__ = [
    "ActorIncarnation",
    "AllocationObservation",
    "AllocationPlan",
    "AllocationTopology",
    "CandidateEvaluation",
    "DataloaderMetrics",
    "DataloaderObserverProtocol",
    "DeviceAssignment",
    "ElasticityDecision",
    "ElasticityHistory",
    "ElasticityObserver",
    "ElasticitySnapshot",
    "HandoffCostStats",
    "LLMServerManagerObserverAdapter",
    "LastSupplyCursor",
    "MultiTurnMetrics",
    "PlacementToken",
    "PlanValidationResult",
    "PolicyThresholds",
    "RolloutPoolMetrics",
    "RolloutPoolObserverProtocol",
    "ScenarioEstimate",
    "SeparateAsyncTrainerObserverAdapter",
    "ShadowDecisionLogger",
    "StreamingDataloaderObserverAdapter",
    "TrainerMetrics",
    "TrainerObserverProtocol",
    "canonical_membership_identity",
    "check_step_switch_overlap",
    "check_surviving_rollout_capacity",
    "check_target_batch_constraints",
    "collect_missing_optional_metrics",
    "compute_tool_wait_discount",
    "decide",
    "decision_to_metrics",
    "derive_ray_device_namespace_and_ids",
    "detect_bottleneck",
    "enumerate_candidate_allocations",
    "estimate_current_rates",
    "format_decision_log_record",
    "select_donor_devices",
    "validate_device_map",
    "validate_elasticity_config",
    "validate_plan_freshness",
]
