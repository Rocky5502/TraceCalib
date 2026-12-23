from __future__ import annotations

import pytest

from tracecalib.control.rq3 import (
    Action,
    DecisionContext,
    EvaluationPhase,
    FrozenPolicy,
    Partition,
    PolicyName,
    build_paired_rerun_manifest,
    decide,
    stage_action,
)
from tracecalib.control.rq3_pro_v2_policy import decide_v2
from tracecalib.instrumentation.schema import Stage


def _policy(name: PolicyName, **parameters: object) -> FrozenPolicy:
    return FrozenPolicy(
        name,
        parameters,
        tuned_on_partitions=(Partition.TRAIN, Partition.CALIBRATION),
        calibration_artifact_sha256="a" * 64,
    )


def test_stage_action_layer_covers_every_stage() -> None:
    actions = {stage: stage_action(stage).action for stage in Stage}

    assert set(actions) == set(Stage)
    assert actions[Stage.SPECIFICATION] is Action.CLARIFY_SPECIFICATION
    assert actions[Stage.RETRIEVAL] is Action.BROADEN_RETRIEVAL
    assert actions[Stage.PLANNING] is Action.REPLAN
    assert actions[Stage.GENERATION] is Action.REGENERATE
    assert actions[Stage.EXECUTION] is Action.REEXECUTE
    assert actions[Stage.REPAIR] is Action.TARGETED_REPAIR
    assert actions[Stage.OTHER] is Action.MORE_COMPUTE


@pytest.mark.parametrize(
    ("policy", "context", "expected"),
    [
        (
            FrozenPolicy(PolicyName.ALWAYS_CONTINUE),
            DecisionContext("run-1", Partition.TEST, 0.5),
            Action.CONTINUE,
        ),
        (
            _policy(PolicyName.FIXED_RETRY, trigger_checkpoint=0.5),
            DecisionContext("run-1", Partition.TEST, 0.5),
            Action.FIXED_RETRY,
        ),
        (
            _policy(PolicyName.TEST_FAILURE_ONLY_REPAIR),
            DecisionContext("run-1", Partition.TEST, 0.5, observed_test_failure=True),
            Action.TEST_FAILURE_REPAIR,
        ),
        (
            _policy(PolicyName.FINAL_CONFIDENCE_ABSTENTION, confidence_threshold=0.4),
            DecisionContext("run-1", Partition.TEST, 1.0, final_confidence=0.3),
            Action.ABSTAIN,
        ),
        (
            _policy(PolicyName.STAGE_BLIND_CONFORMAL, risk_threshold=0.6),
            DecisionContext("run-1", Partition.TEST, 0.5, risk_score=0.8),
            Action.GENERIC_RETRY,
        ),
        (
            _policy(PolicyName.MATCHED_MORE_COMPUTE, risk_threshold=0.6),
            DecisionContext("run-1", Partition.TEST, 0.5, risk_score=0.8),
            Action.MORE_COMPUTE,
        ),
        (
            _policy(PolicyName.TRACECALIB_STAGE_AWARE, risk_threshold=0.6),
            DecisionContext(
                "run-1", Partition.TEST, 0.5, risk_score=0.8, predicted_stage=Stage.RETRIEVAL
            ),
            Action.BROADEN_RETRIEVAL,
        ),
    ],
)
def test_online_policy_actions_are_deterministic(
    policy: FrozenPolicy, context: DecisionContext, expected: Action
) -> None:
    first = decide(policy, context)
    second = decide(policy, context)

    assert first.action is expected
    assert first == second


def test_random_matched_budget_is_stable_per_run() -> None:
    policy = _policy(
        PolicyName.RANDOM_MATCHED_BUDGET,
        intervention_rate=0.5,
        random_seed=20260825,
    )
    context = DecisionContext("stable-run", Partition.TEST, 0.5)

    assert decide(policy, context) == decide(policy, context)


def test_pro_v2_stage_confidence_fallback_uses_its_own_policy_identity() -> None:
    policy = _policy(
        PolicyName.TRACECALIB_STAGE_AWARE, risk_threshold=0.9, stage_confidence_threshold=0.4,
    )
    high_risk = DecisionContext(
        "paired-source", Partition.TEST, 1.0, risk_score=0.95, predicted_stage=Stage.RETRIEVAL,
    )
    fallback = decide_v2(policy, high_risk, stage_confidence=0.39)
    assert fallback.action is Action.GENERIC_RETRY
    assert fallback.policy_id == policy.policy_id
    assert fallback == decide_v2(policy, high_risk, stage_confidence=0.39)
    assert decide_v2(policy, high_risk, stage_confidence=0.4).action is Action.BROADEN_RETRIEVAL
    assert decide(policy, high_risk).action is Action.BROADEN_RETRIEVAL
    with pytest.raises(ValueError, match="requires online stage confidence"):
        decide_v2(policy, high_risk)
    assert decide_v2(policy, DecisionContext(
        "paired-source", Partition.TEST, 1.0, risk_score=0.89,
    )).action is Action.CONTINUE


def test_policy_id_changes_when_a_frozen_parameter_changes() -> None:
    low = _policy(PolicyName.STAGE_BLIND_CONFORMAL, risk_threshold=0.5)
    high = _policy(PolicyName.STAGE_BLIND_CONFORMAL, risk_threshold=0.6)

    assert low.policy_id != high.policy_id
    assert low.policy_id == _policy(
        PolicyName.STAGE_BLIND_CONFORMAL, risk_threshold=0.5
    ).policy_id


def test_test_partition_cannot_be_used_for_tuning() -> None:
    with pytest.raises(ValueError, match="sealed-test outcomes cannot tune"):
        FrozenPolicy(
            PolicyName.STAGE_BLIND_CONFORMAL,
            {"risk_threshold": 0.5},
            tuned_on_partitions=(Partition.TEST,),
        )


def test_calibrated_policy_requires_frozen_provenance() -> None:
    with pytest.raises(ValueError, match="requires a train/calibration provenance artifact"):
        FrozenPolicy(PolicyName.STAGE_BLIND_CONFORMAL, {"risk_threshold": 0.5})


def test_oracle_requires_explicit_outcome_opening() -> None:
    policy = FrozenPolicy(PolicyName.ORACLE_STAGE_CONTROLLER)
    with pytest.raises(ValueError, match="oracle stages are available only"):
        DecisionContext("run-1", Partition.TEST, 1.0, oracle_stage=Stage.REPAIR)

    context = DecisionContext(
        "run-1",
        Partition.TEST,
        1.0,
        oracle_stage=Stage.REPAIR,
        phase=EvaluationPhase.SEALED_EVALUATION,
        outcomes_unsealed=True,
    )
    assert decide(policy, context).action is Action.TARGETED_REPAIR


def test_paired_manifest_is_deterministic_and_marks_nonlaunchable_controls() -> None:
    base = [
        {
            "run_id": "base-1",
            "instance_id": "repo__task-1",
            "agent_id": "agentless",
            "model_key": "qwen",
            "condition": "clean",
            "seed": 1,
        }
    ]
    policies = [
        FrozenPolicy(PolicyName.ALWAYS_CONTINUE),
        FrozenPolicy(PolicyName.ORACLE_STAGE_CONTROLLER),
        _policy(PolicyName.FIXED_RETRY, trigger_checkpoint=0.5),
    ]
    kwargs = {
        "task_partitions": {"repo__task-1": Partition.TEST},
        "protocol_freeze_id": "protocol-v1",
        "source_manifest_sha256": "b" * 64,
    }

    first = build_paired_rerun_manifest(base, policies, **kwargs)
    second = build_paired_rerun_manifest(base, policies, **kwargs)

    assert first == second
    assert first["paired_cell_count"] == 3
    assert first["sealed_test_outcomes_opened"] is False
    roles = {row["policy_name"]: row for row in first["cells"]}
    assert roles["always_continue"]["launchable"] is False
    assert roles["oracle_stage_controller"]["execution_role"] == "offline_oracle_headroom"
    assert roles["fixed_retry"]["launchable"] is True


def test_paired_manifest_rejects_outcome_leakage() -> None:
    base = [{"run_id": "base-1", "instance_id": "task-1", "resolved": True}]
    with pytest.raises(ValueError, match="offline fields"):
        build_paired_rerun_manifest(
            base,
            [FrozenPolicy(PolicyName.ALWAYS_CONTINUE)],
            task_partitions={"task-1": Partition.TEST},
            protocol_freeze_id="protocol-v1",
            source_manifest_sha256="b" * 64,
        )
