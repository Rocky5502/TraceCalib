"""Authorized position-19 offline sanitation on the original pinned image."""

from __future__ import annotations

from pathlib import Path

from scripts import rq3_v2_roster17_sanitation as guard
from scripts import run_rq3_v2_cohort_baseline as base

STEM = "rq3-v2-roster19-untracked-image-file-v1"
CANDIDATE = guard.AMENDMENTS / f"{STEM}.candidate.json"
APPROVAL = guard.AMENDMENTS / f"{STEM}.approved.json"
EXPECTED = "f36f698c4b02575a5df92f790fd8ed59755dc66da8faf71467df4efd88133d4c"
ORIGINAL = Path("artifacts/audits/rq3_v2_roster19_image_gate_stop.json")
PREFLIGHT = Path("artifacts/audits/rq3_v2_roster19_sanitation_preflight.json")
OUT = base.ROOT.parent / "roster19_sanitation_preflight"
sha = guard.sha


def scope() -> tuple[dict, dict, dict]:
    rule, approval, original = (base.read(p) for p in (CANDIDATE, APPROVAL, ORIGINAL))
    if (
        sha(CANDIDATE) != EXPECTED
        or approval["candidate_sha256"] != EXPECTED
        or approval["status"] != "AUTHORIZED_POSITION_19_SANITATION_ONLY"
        or sha(ORIGINAL) != rule["evidence_sha256"]
        or sha(base.FROZEN) != rule["baseline_freeze_sha256"]
        or sha(base.COHORT) != rule["cohort_sha256"]
    ):
        raise ValueError("Exact authorized amendment and frozen inputs required")
    instance = base.read(base.FROZEN)["task_order"][18]
    _, task, prompt = base.exact_inputs(instance, rule["baseline_freeze_sha256"])
    if (
        original["instance_id"] != instance
        or original["status"] != "EXACT_UNTRACKED_AUTH_FILE_OUTSIDE_POSITION17_APPROVAL"
        or original["only_untracked_path"] != "auth.yaml"
        or not original["regular_file"]
        or original["contents_read"]
        or original["model_calls"]
        or original["study_cells"]
        or rule["image"] != f"{base.REPOSITORY}@{task['image_digest']}"
        or rule["base_commit"] != task["base_commit"]
        or sha(prompt) != rule["task_prompt_sha256"]
    ):
        raise ValueError("Position-19 identity or authorization scope changed")
    return rule, approval, task | {"image": rule["image"]}


def preflight() -> dict:
    # Reuse the stable sanitizer and the pinned offline verifier in this process only.
    guard.scope = scope
    guard.EXPECTED, guard.APPROVAL, guard.ORIGINAL = EXPECTED, APPROVAL, ORIGINAL
    guard.OUT, guard.RECEIPT = OUT, PREFLIGHT
    return guard.preflight()


if __name__ == "__main__":
    result = preflight()
    print(result["status"], flush=True)
    raise SystemExit(int(result["status"] != "PASS_SANITIZED_PRISTINE_FULL_CENSUS"))
