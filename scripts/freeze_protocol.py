from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

FILES = [
    "configs/datasets.yaml",
    "configs/models.yaml",
    "configs/agents.yaml",
    "configs/hardware.yaml",
    "configs/experiments/study.yaml",
    "configs/experiments/api_portability.yaml",
    "configs/experiments/task_selection.yaml",
    "configs/experiments/design_precision.yaml",
    "configs/api_pricing_snapshot.yaml",
    "configs/results.yaml",
    "docs/RESEARCH_QUESTIONS.md",
    "docs/EXPERIMENT_PROTOCOL.md",
    "docs/RQ4_AIDEV_PROTOCOL.md",
    "docs/RQ4_ANNOTATION_CODEBOOK.md",
    "scripts/run_full_study.py",
    "scripts/summarize_full_study.py",
    "scripts/run_scientific_pilot.py",
    "scripts/run_mini_single.py",
    "scripts/run_agentless_single.py",
    "scripts/audit_feature_contract.py",
    "scripts/run_uncertainty_smoke.py",
    "scripts/serve_local_openai.py",
    "scripts/smoke_local_model.py",
    "scripts/build_aidev_review_packets.py",
    "scripts/freeze_aidev_annotations.py",
    "scripts/record_run_evaluation.py",
    "scripts/build_swebench_offline_cache.py",
    "compat/swebench_offline/sitecustomize.py",
    "src/tracecalib/reporting/full_study.py",
    "src/tracecalib/adapters/base.py",
    "src/tracecalib/adapters/agentless.py",
    "src/tracecalib/adapters/mini_swe_agent.py",
    "src/tracecalib/features/prefix.py",
    "src/tracecalib/instrumentation/confidence.py",
    "src/tracecalib/instrumentation/schema.py",
    "src/tracecalib/instrumentation/uncertainty.py",
    "data/features/FEATURE_DICTIONARY.md",
    "data/manifests/downloaded/aidev.json",
    "data/manifests/frozen/aidev_rq4_annotation_sample.json",
    "artifacts/study_task_manifest.candidate.json",
    "artifacts/study_task_manifest.json",
    "artifacts/study_condition_manifest.candidate.json",
    "artifacts/study_condition_manifest.json",
    "artifacts/study_precision_audit.json",
    "artifacts/study_image_feasibility.candidate.json",
    "artifacts/study_image_acquisition.json",
    "artifacts/api_budget_candidate.json",
    "artifacts/api_protocol_candidate.json",
    "artifacts/provider_manifest.json",
    "artifacts/model_access_manifest.json",
    "artifacts/model_download_status.json",
    "artifacts/gemma_smoke.json",
    "artifacts/feature_contract_audit.json",
    "artifacts/frozen/aidev_rq4_cohort_profile.json",
    "artifacts/frozen/aidev_review_packet_plan.json",
]

OPTIONAL_FILES = [
    "artifacts/frozen/aidev_actor_validation_labels.csv",
    "artifacts/frozen/aidev_rq4_annotations.csv",
    "artifacts/frozen/aidev_rq4_validation_annotations.csv",
    "artifacts/frozen/aidev_annotation_manifest.json",
]

SCOPES = ("full", "swebench-core", "rq4")
RQ4_ONLY_FILES = {
    "docs/RQ4_AIDEV_PROTOCOL.md",
    "docs/RQ4_ANNOTATION_CODEBOOK.md",
    "scripts/build_aidev_review_packets.py",
    "scripts/freeze_aidev_annotations.py",
    "data/manifests/downloaded/aidev.json",
    "data/manifests/frozen/aidev_rq4_annotation_sample.json",
    "artifacts/frozen/aidev_rq4_cohort_profile.json",
    "artifacts/frozen/aidev_review_packet_plan.json",
}


def _json(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def candidate_blockers(scope: str = "full") -> list[str]:
    if scope not in SCOPES:
        raise ValueError(f"Unknown protocol scope: {scope}")
    blockers: list[str] = []
    if scope in {"full", "swebench-core"}:
        frozen_conditions = Path("artifacts/study_condition_manifest.json")
        conditions = _json(
            frozen_conditions
            if frozen_conditions.is_file()
            else Path("artifacts/study_condition_manifest.candidate.json")
        )
        tasks = cast(list[dict[str, Any]], conditions.get("tasks") or [])
        pending = sum(
            1
            for task in tasks
            if task["ambiguous_specification"]["human_validation"]["status"] != "APPROVED"
        )
        if pending:
            blockers.append(
                f"{pending} new ambiguity candidates require named human solvability review."
            )

        model = _json(Path("artifacts/model_download_status.json"))
        if model.get("status") != "COMPLETE":
            blockers.append("Gemma exact-revision download and verification are incomplete.")

        gemma_smoke = Path("artifacts/gemma_smoke.json")
        smoke = _json(gemma_smoke) if gemma_smoke.is_file() else {}
        if (
            smoke.get("status") != "PASS"
            or smoke.get("revision") != "96b6f1eccf38110c56df3a15bffe176da04bfd80"
        ):
            blockers.append("Gemma exact-revision local inference smoke is incomplete.")

        feature_audit_path = Path("artifacts/feature_contract_audit.json")
        feature_status = (
            _json(feature_audit_path).get("status")
            if feature_audit_path.is_file()
            else "NOT_AUDITED"
        )
        if feature_status != "READY":
            blockers.append(
                "RQ1/RQ2 uncertainty baseline instrumentation has not passed the "
                "feature-contract audit."
            )

    rq4_manifest = Path("artifacts/frozen/aidev_annotation_manifest.json")
    rq4_status = (
        _json(rq4_manifest).get("status") if rq4_manifest.is_file() else "LABELS_PENDING"
    )
    if scope in {"full", "rq4"} and rq4_status != "HUMAN_LABELS_FROZEN":
        blockers.append("RQ4 actor and uncertainty annotations remain unlabeled.")
    return blockers


def protocol_status(freeze_id: str, blockers: list[str]) -> str:
    if "candidate" in freeze_id.lower():
        return "CANDIDATE_NOT_FROZEN"
    if blockers:
        raise ValueError("Protocol cannot be frozen while candidate blockers remain")
    return "FROZEN"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_sha() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--id", required=True, help="e.g. protocol-v1")
    parser.add_argument("--scope", choices=SCOPES, default="full")
    parser.add_argument("--out", default="artifacts/protocol_freeze.json")
    args = parser.parse_args()
    blockers = candidate_blockers(args.scope)
    try:
        status = protocol_status(args.id, blockers)
    except ValueError as exc:
        raise SystemExit(f"Freeze refused: {exc}: {'; '.join(blockers)}") from exc
    scoped_files = (
        [name for name in FILES if name not in RQ4_ONLY_FILES]
        if args.scope == "swebench-core"
        else FILES
    )
    scoped_optional = OPTIONAL_FILES if args.scope != "swebench-core" else []
    manifest = {
        "freeze_id": args.id,
        "scope": args.scope,
        "status": status,
        "candidate_blockers": blockers if status == "CANDIDATE_NOT_FROZEN" else [],
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "git_commit": git_sha(),
        "files": {
            name: digest(Path(name))
            for name in [
                *scoped_files,
                *(name for name in scoped_optional if Path(name).is_file()),
            ]
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
