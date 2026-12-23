from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

CONDITIONS = ("clean", "ambiguous_specification", "retrieval_degradation")


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def load_condition_manifest(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        raise ValueError(f"Unsupported condition manifest: {path}")
    return value


def apply_condition(
    instance: dict[str, Any], condition: str, manifest: dict[str, Any] | None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply a frozen condition without consulting gold files or tests."""
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition: {condition}")
    conditioned = dict(instance)
    if condition == "clean":
        return conditioned, {"condition": condition}
    if manifest is None:
        raise ValueError(f"Condition {condition} requires a frozen condition manifest")
    entry = next(
        (
            item
            for item in manifest.get("tasks", [])
            if item.get("instance_id") == instance["instance_id"]
        ),
        None,
    )
    if entry is None:
        raise ValueError(f"Condition manifest has no entry for {instance['instance_id']}")
    original = str(instance["problem_statement"])
    if sha256_text(original) != entry.get("clean_problem_sha256"):
        raise ValueError(f"Problem-statement hash mismatch for {instance['instance_id']}")

    if condition == "ambiguous_specification":
        ambiguity = entry["ambiguous_specification"]
        validation = ambiguity.get("human_validation", {})
        if validation.get("status") != "APPROVED" or not validation.get("reviewer"):
            raise ValueError(
                f"Ambiguity candidate for {instance['instance_id']} lacks human approval"
            )
        raw_removals = ambiguity.get("removals")
        if raw_removals is None:
            raw_removals = [
                {
                    "remove_start": ambiguity["remove_start"],
                    "remove_end": ambiguity["remove_end"],
                    "removed_text_sha256": ambiguity["removed_text_sha256"],
                }
            ]
        reviewed_edit = ambiguity["method"] == "reviewed_specification_edit"
        removals = sorted(raw_removals, key=lambda item: int(item["remove_start"]), reverse=True)
        transformed = original
        prior_start = len(original) + 1
        for removal in removals:
            start = int(removal["remove_start"])
            end = int(removal["remove_end"])
            replacement = ""
            if reviewed_edit:
                replacement = removal.get("replacement_text")
                if not isinstance(replacement, str) or sha256_text(replacement) != removal.get(
                    "replacement_text_sha256"
                ):
                    raise ValueError("Reviewed specification replacement hash mismatch")
            if (
                start < 0
                or end < start
                or (end == start and not replacement)
                or end > len(original)
                or end > prior_start
            ):
                raise ValueError(
                    f"Invalid or overlapping ambiguity spans for {instance['instance_id']}"
                )
            removed = original[start:end]
            if sha256_text(removed) != removal["removed_text_sha256"]:
                raise ValueError(f"Ambiguity removal hash mismatch for {instance['instance_id']}")
            transformed = transformed[:start] + replacement + transformed[end:]
            prior_start = start
        if sha256_text(transformed) != ambiguity["transformed_problem_sha256"]:
            raise ValueError(f"Ambiguity result hash mismatch for {instance['instance_id']}")
        conditioned["problem_statement"] = transformed
        return conditioned, {
            "condition": condition,
            "method": ambiguity["method"],
            "transformed_problem_sha256": ambiguity["transformed_problem_sha256"],
            "human_reviewer": validation["reviewer"],
        }

    degradation = entry["retrieval_degradation"]
    return conditioned, {
        "condition": condition,
        "method": degradation["method"],
        "parameters": degradation["agent_parameters"],
    }


def retrieval_parameters(metadata: dict[str, Any], agent_id: str) -> dict[str, Any]:
    if metadata.get("condition") != "retrieval_degradation":
        return {}
    parameters = metadata.get("parameters", {}).get(agent_id)
    if not isinstance(parameters, dict):
        raise ValueError(f"Missing retrieval-degradation parameters for {agent_id}")
    return parameters
