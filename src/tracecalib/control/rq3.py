"""Leakage-safe RQ3 policies, action directives, and paired-rerun planning.

The module is deliberately execution-neutral.  It decides *what* a runner should do and emits a
fully specified directive; agent adapters remain responsible for carrying out that directive and
recording the resulting resource usage.  This separation lets every policy decision be replayed
and audited without opening SWE-bench outcomes during online control.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any

from tracecalib.instrumentation.schema import Stage

POLICY_SCHEMA_VERSION = "rq3-policy-v1"
MANIFEST_SCHEMA_VERSION = "rq3-paired-manifest-v1"
FORBIDDEN_PLANNING_FIELDS = frozenset(
    {
        "resolved",
        "status",
        "final_label",
        "gold_patch",
        "gold_files",
        "gold_changed_files",
        "hidden_tests",
        "hidden_test_outcomes",
        "evaluation",
        "post_intervention_outcome",
        "true_failure_stage",
    }
)


class Partition(StrEnum):
    TRAIN = "train"
    CALIBRATION = "calibration"
    TEST = "test"


class EvaluationPhase(StrEnum):
    ONLINE = "online"
    CALIBRATION = "calibration"
    SEALED_EVALUATION = "sealed_evaluation"


class PolicyName(StrEnum):
    ALWAYS_CONTINUE = "always_continue"
    FIXED_RETRY = "fixed_retry"
    TEST_FAILURE_ONLY_REPAIR = "test_failure_only_repair"
    FINAL_CONFIDENCE_ABSTENTION = "final_confidence_abstention"
    STAGE_BLIND_CONFORMAL = "stage_blind_conformal"
    RANDOM_MATCHED_BUDGET = "random_matched_budget"
    MATCHED_MORE_COMPUTE = "matched_more_compute"
    TRACECALIB_STAGE_AWARE = "tracecalib_stage_aware"
    ORACLE_STAGE_CONTROLLER = "oracle_stage_controller"


class Action(StrEnum):
    CONTINUE = "continue"
    FIXED_RETRY = "fixed_retry"
    TEST_FAILURE_REPAIR = "test_failure_repair"
    ABSTAIN = "abstain"
    GENERIC_RETRY = "generic_retry"
    MORE_COMPUTE = "more_compute"
    CLARIFY_SPECIFICATION = "clarify_specification"
    BROADEN_RETRIEVAL = "broaden_retrieval"
    REPLAN = "replan"
    REGENERATE = "regenerate"
    REEXECUTE = "reexecute"
    TARGETED_REPAIR = "targeted_repair"


@dataclass(frozen=True)
class ActionDirective:
    """Adapter-facing action contract with bounded, auditable semantics."""

    action: Action
    resume_stage: Stage | None
    instruction: str
    requires_test_failure: bool = False
    consumes_additional_model_call: bool = False
    consumes_additional_test: bool = False
    terminal: bool = False


STAGE_ACTIONS: dict[Stage, ActionDirective] = {
    Stage.SPECIFICATION: ActionDirective(
        Action.CLARIFY_SPECIFICATION,
        Stage.SPECIFICATION,
        "Re-read only the observed issue text, enumerate unresolved requirements, and continue "
        "under the selected interpretation without consulting gold or hidden-test information.",
        consumes_additional_model_call=True,
    ),
    Stage.RETRIEVAL: ActionDirective(
        Action.BROADEN_RETRIEVAL,
        Stage.RETRIEVAL,
        "Run one bounded additional repository search using only evidence available in the trace.",
        consumes_additional_model_call=True,
    ),
    Stage.PLANNING: ActionDirective(
        Action.REPLAN,
        Stage.PLANNING,
        "Generate one alternative implementation plan from the observed prefix before editing.",
        consumes_additional_model_call=True,
    ),
    Stage.GENERATION: ActionDirective(
        Action.REGENERATE,
        Stage.GENERATION,
        "Generate one alternative patch from the frozen observed context.",
        consumes_additional_model_call=True,
    ),
    Stage.EXECUTION: ActionDirective(
        Action.REEXECUTE,
        Stage.EXECUTION,
        "Run one additional relevant public test command and expose only its observed output.",
        consumes_additional_test=True,
    ),
    Stage.REPAIR: ActionDirective(
        Action.TARGETED_REPAIR,
        Stage.REPAIR,
        "Perform one bounded repair using only the observed failure signature and trace prefix.",
        consumes_additional_model_call=True,
    ),
    Stage.OTHER: ActionDirective(
        Action.MORE_COMPUTE,
        None,
        "Allocate one stage-blind bounded continuation step.",
        consumes_additional_model_call=True,
    ),
}


def stage_action(stage: Stage | str) -> ActionDirective:
    """Return the complete action-layer mapping for a predicted failure stage."""
    return STAGE_ACTIONS[Stage(stage)]


@dataclass(frozen=True)
class ResourceUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    tests: int = 0
    wall_seconds: float = 0.0
    provider_cost_usd: float = 0.0
    local_gpu_seconds: float = 0.0
    local_cpu_seconds: float = 0.0

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)) or value < 0:
                raise ValueError(f"resource usage {name} must be finite and non-negative")

    def added_over(self, baseline: ResourceUsage) -> ResourceUsage:
        """Compute added resources, rejecting inconsistent cumulative accounting."""
        values: dict[str, float | int] = {}
        for name, value in asdict(self).items():
            delta = value - getattr(baseline, name)
            if delta < -1e-9:
                raise ValueError(f"intervention cumulative {name} is below its paired baseline")
            values[name] = max(0, delta)
        return ResourceUsage(
            input_tokens=int(values["input_tokens"]),
            output_tokens=int(values["output_tokens"]),
            tests=int(values["tests"]),
            wall_seconds=float(values["wall_seconds"]),
            provider_cost_usd=float(values["provider_cost_usd"]),
            local_gpu_seconds=float(values["local_gpu_seconds"]),
            local_cpu_seconds=float(values["local_cpu_seconds"]),
        )


@dataclass(frozen=True)
class CostVector:
    """Frozen linear cost vector; all resource dimensions remain separately reportable."""

    name: str
    input_token_weight: float
    output_token_weight: float
    test_weight: float
    wall_second_weight: float
    provider_usd_weight: float
    local_gpu_second_weight: float
    local_cpu_second_weight: float

    def __post_init__(self) -> None:
        weights = (
            self.input_token_weight,
            self.output_token_weight,
            self.test_weight,
            self.wall_second_weight,
            self.provider_usd_weight,
            self.local_gpu_second_weight,
            self.local_cpu_second_weight,
        )
        if not self.name:
            raise ValueError("cost vector name cannot be empty")
        if any(not math.isfinite(value) or value < 0 for value in weights):
            raise ValueError("cost-vector weights must be finite and non-negative")
        if not any(weights):
            raise ValueError("cost vector must assign positive weight to at least one resource")

    def score(self, usage: ResourceUsage) -> float:
        return float(
            usage.input_tokens * self.input_token_weight
            + usage.output_tokens * self.output_token_weight
            + usage.tests * self.test_weight
            + usage.wall_seconds * self.wall_second_weight
            + usage.provider_cost_usd * self.provider_usd_weight
            + usage.local_gpu_seconds * self.local_gpu_second_weight
            + usage.local_cpu_seconds * self.local_cpu_second_weight
        )


def _canonical_hash(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class FrozenPolicy:
    """A deterministic policy definition frozen before sealed-test evaluation."""

    name: PolicyName
    parameters: dict[str, Any] = field(default_factory=dict)
    tuned_on_partitions: tuple[Partition, ...] = ()
    calibration_artifact_sha256: str | None = None
    version: str = POLICY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if Partition.TEST in self.tuned_on_partitions:
            raise ValueError("sealed-test outcomes cannot tune an RQ3 policy")
        allowed = {Partition.TRAIN, Partition.CALIBRATION}
        if not set(self.tuned_on_partitions).issubset(allowed):
            raise ValueError("policy tuning is restricted to train/calibration partitions")
        if len(set(self.tuned_on_partitions)) != len(self.tuned_on_partitions):
            raise ValueError("tuned_on_partitions contains duplicates")
        if self.calibration_artifact_sha256 is not None:
            digest = self.calibration_artifact_sha256
            if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
                raise ValueError("calibration_artifact_sha256 must be a lowercase SHA-256 digest")
        calibrated = {
            PolicyName.FINAL_CONFIDENCE_ABSTENTION,
            PolicyName.STAGE_BLIND_CONFORMAL,
            PolicyName.RANDOM_MATCHED_BUDGET,
            PolicyName.MATCHED_MORE_COMPUTE,
            PolicyName.TRACECALIB_STAGE_AWARE,
        }
        if self.name in calibrated and (
            not self.tuned_on_partitions or self.calibration_artifact_sha256 is None
        ):
            raise ValueError(
                f"{self.name.value} requires a train/calibration provenance artifact"
            )
        _validate_parameters(self)

    @property
    def policy_id(self) -> str:
        digest = _canonical_hash(
            {
                "version": self.version,
                "name": self.name.value,
                "parameters": self.parameters,
                "tuned_on_partitions": [value.value for value in self.tuned_on_partitions],
                "calibration_artifact_sha256": self.calibration_artifact_sha256,
            }
        )
        return f"{self.name.value}-{digest[:16]}"


def _probability(policy: FrozenPolicy, key: str) -> float:
    value = float(policy.parameters[key])
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{policy.name.value}.{key} must lie in [0, 1]")
    return value


def _validate_parameters(policy: FrozenPolicy) -> None:
    required: dict[PolicyName, set[str]] = {
        PolicyName.ALWAYS_CONTINUE: set(),
        PolicyName.FIXED_RETRY: {"trigger_checkpoint"},
        PolicyName.TEST_FAILURE_ONLY_REPAIR: set(),
        PolicyName.FINAL_CONFIDENCE_ABSTENTION: {"confidence_threshold"},
        PolicyName.STAGE_BLIND_CONFORMAL: {"risk_threshold"},
        PolicyName.RANDOM_MATCHED_BUDGET: {"intervention_rate", "random_seed"},
        PolicyName.MATCHED_MORE_COMPUTE: {"risk_threshold"},
        PolicyName.TRACECALIB_STAGE_AWARE: {"risk_threshold"},
        PolicyName.ORACLE_STAGE_CONTROLLER: set(),
    }
    missing = required[policy.name].difference(policy.parameters)
    if missing:
        raise ValueError(f"{policy.name.value} missing parameters: {sorted(missing)}")
    bounded_parameters = (
        "trigger_checkpoint",
        "confidence_threshold",
        "risk_threshold",
        "intervention_rate",
    )
    for key in bounded_parameters:
        if key in policy.parameters:
            _probability(policy, key)
    if "random_seed" in policy.parameters and not isinstance(policy.parameters["random_seed"], int):
        raise ValueError("random_seed must be an integer")


@dataclass(frozen=True)
class DecisionContext:
    run_id: str
    partition: Partition
    checkpoint: float
    risk_score: float | None = None
    final_confidence: float | None = None
    predicted_stage: Stage | None = None
    observed_test_failure: bool = False
    oracle_stage: Stage | None = None
    phase: EvaluationPhase = EvaluationPhase.ONLINE
    outcomes_unsealed: bool = False

    def __post_init__(self) -> None:
        if not self.run_id:
            raise ValueError("run_id cannot be empty")
        if not math.isfinite(self.checkpoint) or not 0.0 <= self.checkpoint <= 1.0:
            raise ValueError("checkpoint must lie in [0, 1]")
        for name in ("risk_score", "final_confidence"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or not 0.0 <= value <= 1.0):
                raise ValueError(f"{name} must lie in [0, 1]")
        if self.oracle_stage is not None and (
            self.phase is not EvaluationPhase.SEALED_EVALUATION or not self.outcomes_unsealed
        ):
            raise ValueError(
                "oracle stages are available only after explicit sealed-evaluation outcome opening"
            )


@dataclass(frozen=True)
class Decision:
    policy_id: str
    policy_name: PolicyName
    action: Action
    directive: ActionDirective
    eligible: bool
    invoked: bool
    reason: str
    deterministic_key: str


def _directive(action: Action) -> ActionDirective:
    simple = {
        Action.CONTINUE: ActionDirective(Action.CONTINUE, None, "Continue unchanged."),
        Action.FIXED_RETRY: ActionDirective(
            Action.FIXED_RETRY,
            None,
            "Run one frozen stage-blind retry.",
            consumes_additional_model_call=True,
        ),
        Action.TEST_FAILURE_REPAIR: ActionDirective(
            Action.TEST_FAILURE_REPAIR,
            Stage.REPAIR,
            "Repair once using only the observed public-test failure.",
            requires_test_failure=True,
            consumes_additional_model_call=True,
        ),
        Action.ABSTAIN: ActionDirective(
            Action.ABSTAIN, None, "Return no patch for this policy.", terminal=True
        ),
        Action.GENERIC_RETRY: ActionDirective(
            Action.GENERIC_RETRY,
            None,
            "Run one frozen stage-blind retry.",
            consumes_additional_model_call=True,
        ),
        Action.MORE_COMPUTE: STAGE_ACTIONS[Stage.OTHER],
    }
    if action in simple:
        return simple[action]
    return next(value for value in STAGE_ACTIONS.values() if value.action is action)


def _decision(
    policy: FrozenPolicy,
    context: DecisionContext,
    action: Action,
    *,
    eligible: bool,
    reason: str,
) -> Decision:
    return Decision(
        policy_id=policy.policy_id,
        policy_name=policy.name,
        action=action,
        directive=_directive(action),
        eligible=eligible,
        invoked=action not in {Action.CONTINUE},
        reason=reason,
        deterministic_key=_canonical_hash(
            {
                "policy_id": policy.policy_id,
                "run_id": context.run_id,
                "checkpoint": context.checkpoint,
            }
        ),
    )


def _require(value: float | Stage | None, field_name: str, policy: FrozenPolicy) -> Any:
    if value is None:
        raise ValueError(f"{policy.name.value} requires {field_name}")
    return value


def decide(policy: FrozenPolicy, context: DecisionContext) -> Decision:
    """Apply one frozen policy without reading any offline outcome field."""
    name = policy.name
    if name is PolicyName.ALWAYS_CONTINUE:
        return _decision(policy, context, Action.CONTINUE, eligible=True, reason="baseline")
    if name is PolicyName.FIXED_RETRY:
        threshold = _probability(policy, "trigger_checkpoint")
        triggered = context.checkpoint >= threshold
        return _decision(
            policy,
            context,
            Action.FIXED_RETRY if triggered else Action.CONTINUE,
            eligible=triggered,
            reason="fixed checkpoint reached" if triggered else "before fixed checkpoint",
        )
    if name is PolicyName.TEST_FAILURE_ONLY_REPAIR:
        return _decision(
            policy,
            context,
            Action.TEST_FAILURE_REPAIR if context.observed_test_failure else Action.CONTINUE,
            eligible=context.observed_test_failure,
            reason=(
                "observed public-test failure"
                if context.observed_test_failure
                else "no observed test failure"
            ),
        )
    if name is PolicyName.FINAL_CONFIDENCE_ABSTENTION:
        confidence = float(_require(context.final_confidence, "final_confidence", policy))
        final = context.checkpoint == 1.0
        triggered = final and confidence < _probability(policy, "confidence_threshold")
        return _decision(
            policy,
            context,
            Action.ABSTAIN if triggered else Action.CONTINUE,
            eligible=final,
            reason="low final confidence" if triggered else "confidence rule not triggered",
        )
    if name in {
        PolicyName.STAGE_BLIND_CONFORMAL,
        PolicyName.MATCHED_MORE_COMPUTE,
        PolicyName.TRACECALIB_STAGE_AWARE,
    }:
        risk = float(_require(context.risk_score, "risk_score", policy))
        triggered = risk >= _probability(policy, "risk_threshold")
        if not triggered:
            return _decision(
                policy,
                context,
                Action.CONTINUE,
                eligible=True,
                reason="below risk threshold",
            )
        if name is PolicyName.STAGE_BLIND_CONFORMAL:
            action = Action.GENERIC_RETRY
        elif name is PolicyName.MATCHED_MORE_COMPUTE:
            action = Action.MORE_COMPUTE
        else:
            stage = Stage(_require(context.predicted_stage, "predicted_stage", policy))
            action = stage_action(stage).action
        return _decision(policy, context, action, eligible=True, reason="frozen risk threshold met")
    if name is PolicyName.RANDOM_MATCHED_BUDGET:
        seed = int(policy.parameters["random_seed"])
        draw = int(_canonical_hash({"seed": seed, "run": context.run_id})[:16], 16) / float(16**16)
        triggered = draw < _probability(policy, "intervention_rate")
        return _decision(
            policy,
            context,
            Action.GENERIC_RETRY if triggered else Action.CONTINUE,
            eligible=True,
            reason=(
                "deterministic matched-budget draw"
                if triggered
                else "deterministic draw not selected"
            ),
        )
    if name is PolicyName.ORACLE_STAGE_CONTROLLER:
        if context.phase is not EvaluationPhase.SEALED_EVALUATION or not context.outcomes_unsealed:
            raise ValueError(
                "oracle policy is non-deployable and requires unsealed evaluation outcomes"
            )
        if context.oracle_stage is None:
            return _decision(
                policy,
                context,
                Action.CONTINUE,
                eligible=True,
                reason="no oracle failure stage",
            )
        return _decision(
            policy,
            context,
            stage_action(context.oracle_stage).action,
            eligible=True,
            reason="non-deployable oracle headroom",
        )
    raise AssertionError(f"unhandled RQ3 policy: {name}")


def _assert_outcome_blind_row(row: dict[str, Any]) -> None:
    leaked = FORBIDDEN_PLANNING_FIELDS.intersection(str(key).lower() for key in row)
    if leaked:
        raise ValueError(f"paired-rerun planning input contains offline fields: {sorted(leaked)}")


def build_paired_rerun_manifest(
    base_runs: list[dict[str, Any]],
    policies: list[FrozenPolicy],
    *,
    task_partitions: Mapping[str, Partition | str],
    protocol_freeze_id: str,
    source_manifest_sha256: str,
) -> dict[str, Any]:
    """Build deterministic paired reruns without inspecting baseline or test outcomes."""
    if not protocol_freeze_id or len(source_manifest_sha256) != 64:
        raise ValueError("a frozen protocol ID and source-manifest SHA-256 are required")
    if not base_runs or not policies:
        raise ValueError("at least one base run and one policy are required")
    if len({policy.policy_id for policy in policies}) != len(policies):
        raise ValueError("duplicate policy IDs")

    cells: list[dict[str, Any]] = []
    source_ids: set[str] = set()
    for base in base_runs:
        _assert_outcome_blind_row(base)
        source_run_id = str(base.get("run_id") or "")
        task_id = str(base.get("instance_id") or base.get("task_id") or "")
        if not source_run_id or not task_id:
            raise ValueError("every paired source requires run_id and instance_id/task_id")
        if source_run_id in source_ids:
            raise ValueError(f"duplicate paired source run_id: {source_run_id}")
        source_ids.add(source_run_id)
        if task_id not in task_partitions:
            raise ValueError(f"missing frozen partition for {task_id}")
        partition = Partition(task_partitions[task_id])
        for policy in policies:
            pair_digest = _canonical_hash(
                {"source": source_run_id, "policy": policy.policy_id}
            )
            pair_id = f"pair-{pair_digest[:20]}"
            launchable = policy.name not in {
                PolicyName.ALWAYS_CONTINUE,
                PolicyName.ORACLE_STAGE_CONTROLLER,
            }
            cells.append(
                {
                    "pair_id": pair_id,
                    "source_run_id": source_run_id,
                    "intervention_run_id": f"rq3-{pair_id}-{policy.name.value}",
                    "instance_id": task_id,
                    "partition": partition.value,
                    "agent_id": base.get("agent_id"),
                    "model_key": base.get("model_key"),
                    "condition": base.get("condition"),
                    "seed": base.get("seed"),
                    "policy_id": policy.policy_id,
                    "policy_name": policy.name.value,
                    "launchable": launchable,
                    "execution_role": (
                        "offline_oracle_headroom"
                        if policy.name is PolicyName.ORACLE_STAGE_CONTROLLER
                        else "reference_only"
                        if policy.name is PolicyName.ALWAYS_CONTINUE
                        else "paired_intervention"
                    ),
                }
            )
    cells.sort(key=lambda row: (str(row["source_run_id"]), str(row["policy_id"])))
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "status": "CANDIDATE",
        "protocol_freeze_id": protocol_freeze_id,
        "source_manifest_sha256": source_manifest_sha256,
        "sealed_test_outcomes_opened": False,
        "outcome_fields_used_for_planning": [],
        "policy_ids": [policy.policy_id for policy in policies],
        "source_run_count": len(source_ids),
        "paired_cell_count": len(cells),
        "cells": cells,
    }
