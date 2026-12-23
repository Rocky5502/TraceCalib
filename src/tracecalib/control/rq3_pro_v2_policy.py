"""Online stage-confidence fallback for the separate V2 extension."""

from __future__ import annotations

import math
from dataclasses import replace

from tracecalib.control.rq3 import (
    Action,
    Decision,
    DecisionContext,
    FrozenPolicy,
    PolicyName,
    decide,
)
from tracecalib.instrumentation.redaction import sha256_text


def decide_v2(
    policy: FrozenPolicy, context: DecisionContext, *, stage_confidence: float | None = None,
) -> Decision:
    """Use the frozen generic retry when risk triggers and stage confidence is too low."""
    if policy.name is not PolicyName.TRACECALIB_STAGE_AWARE:
        return decide(policy, context)
    threshold = float(policy.parameters["stage_confidence_threshold"])
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("The V2 stage confidence threshold must be a frozen probability")
    risk_threshold = float(policy.parameters["risk_threshold"])
    if context.risk_score is None or context.risk_score < risk_threshold:
        return decide(policy, context)
    if (
        stage_confidence is None or not math.isfinite(stage_confidence)
        or not 0 <= stage_confidence <= 1
    ):
        raise ValueError("A triggered V2 stage-aware decision requires online stage confidence")
    if stage_confidence >= threshold:
        return decide(policy, context)

    control = replace(policy, name=PolicyName.STAGE_BLIND_CONFORMAL)
    generic = decide(control, context)
    if generic.action is not Action.GENERIC_RETRY:
        raise RuntimeError("The frozen stage-blind controller failed to select the generic retry")
    return replace(
        generic,
        policy_id=policy.policy_id,
        policy_name=policy.name,
        reason="frozen risk threshold met with stage confidence below its frozen threshold",
        deterministic_key=sha256_text(f"{policy.policy_id}:{generic.deterministic_key}"),
    )
