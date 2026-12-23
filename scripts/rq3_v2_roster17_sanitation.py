"""Apply the exact authorized sanitation in fresh position-17 capsules."""

from __future__ import annotations

import argparse
import hashlib
from contextlib import ExitStack
from pathlib import Path

from scripts import grade_rq3_v2_candidate as grader
from scripts import run_rq3_v2_cohort_baseline as base
from scripts.preflight_rq3_pro_v2_checkpoint import BASE, docker, start_isolated

STEM = "rq3-v2-roster17-untracked-image-file-v1"
AMENDMENTS = Path("artifacts/protocol_amendments")
CANDIDATE = AMENDMENTS / f"{STEM}.candidate.json"
APPROVAL = AMENDMENTS / f"{STEM}.approved.json"
EXPECTED = "8c5c5f9fabfa837e786eca4b02c79890286a2ba93115509c8fdc679c597cbfc2"
ORIGINAL = Path("artifacts/audits/rq3_v2_roster17_dirty_image_gate.json")
RECEIPT = Path("artifacts/audits/rq3_v2_roster17_sanitation_preflight.json")
OUT = base.ROOT.parent / "roster17_sanitation_preflight"
PRECHECK = """
set -eu
cd /app
test "$(git rev-parse HEAD)" = "$1"
test "$(git status --porcelain=v1 --untracked-files=all)" = "?? auth.yaml"
test -z "$(git ls-files -- auth.yaml)"
test -f /app/auth.yaml
test ! -L /app/auth.yaml
test ! -e /tests/test.sh
test ! -e /solution/gold_patch.diff
unlink /app/auth.yaml
test ! -e /app/auth.yaml
test ! -L /app/auth.yaml
"""


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scope() -> tuple[dict, dict, dict]:
    candidate, approval, original = (base.read(p) for p in (CANDIDATE, APPROVAL, ORIGINAL))
    if (
        sha(CANDIDATE) != EXPECTED
        or approval["candidate_sha256"] != EXPECTED
        or approval["status"] != "AUTHORIZED_POSITION_17_SANITATION_ONLY"
        or approval["approval_quote"] != candidate["approval_phrase"]
        or sha(ORIGINAL) != candidate["evidence_sha256"]
        or sha(base.FROZEN) != candidate["baseline_freeze_sha256"]
        or sha(base.COHORT) != candidate["cohort_sha256"]
    ):
        raise ValueError("Exact authorized amendment, original stop and frozen inputs required")
    instance = base.read(base.FROZEN)["task_order"][16]
    _, task, prompt = base.exact_inputs(instance, candidate["baseline_freeze_sha256"])
    if (
        original["instance_id"] != instance
        or original["only_untracked_path"] != "auth.yaml"
        or original["contents_read"]
        or original["model_calls"] != 0
        or candidate["image"] != f"{base.REPOSITORY}@{task['image_digest']}"
        or candidate["base_commit"] != task["base_commit"]
        or candidate["task_prompt_sha256"] != sha(prompt)
    ):
        raise ValueError("Position-17 identity no longer matches the frozen scope")
    return candidate, approval, task | {"image": candidate["image"]}


def clean(cid: str, image: str, candidate: dict) -> str:
    wanted = docker("image", "inspect", image, "--format", "{{.Id}}")
    if (
        image != candidate["image"]
        or docker("inspect", "--format", "{{.Image}}", cid) != wanted
        or docker(
            "inspect",
            "--format",
            "{{.HostConfig.NetworkMode}} {{len .Mounts}} {{.HostConfig.Privileged}}",
            cid,
        )
        != "none 0 false"
    ):
        raise ValueError("Refusing to sanitize a different or non-isolated image")
    docker("exec", cid, "/bin/bash", "-c", PRECHECK, "tracecalib", candidate["base_commit"])
    checkout = docker("exec", cid, "/bin/bash", "-c", BASE).splitlines()
    if checkout != ["/app", candidate["base_commit"]]:
        raise ValueError("The unchanged full clean-checkout gate failed")
    return wanted


def preflight() -> dict:
    candidate, _, task = scope()
    OUT.mkdir(exist_ok=False)
    patch = OUT / "empty.diff"
    patch.touch(exist_ok=False)
    original = grader.start_isolated
    images = []

    def guarded(stack: ExitStack, image: str) -> str:
        if image != candidate["image"]:
            raise ValueError("The sanitation preflight accepts only the exact image")
        cid = start_isolated(stack, image)
        images.append(clean(cid, image, candidate))
        return cid

    grader.start_isolated = guarded
    entries = base.read(base.VERIFIERS)["entries"][task["instance_id"]]
    result = {
        "status": "HOLD_SANITIZED_PRISTINE_GATE_FAILED",
        "candidate_sha256": EXPECTED,
        "authorization_sha256": sha(APPROVAL),
        "original_hold_sha256": sha(ORIGINAL),
        "image": candidate["image"],
        "base_commit": candidate["base_commit"],
        "checked_at_utc": base.now(),
        "model_calls": 0,
        "study_cells": 0,
    }
    try:
        verdict = grader.grade_candidate(
            task,
            Path("artifacts/private/rq3_v2/cohort_verifiers") / task["instance_id"],
            {name: row["sha256"] for name, row in entries.items()},
            patch,
            sha(patch),
            OUT / "pristine",
        )
        before = images[0]
        if (
            len(images) != 1
            or docker("image", "inspect", task["image"], "--format", "{{.Id}}") != before
        ):
            raise ValueError("Original source image changed")
        result.update(
            status="PASS_SANITIZED_PRISTINE_FULL_CENSUS",
            daemon_image_id=before,
            pristine=verdict,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        grader.start_isolated = original
        with RECEIPT.open("x", encoding="utf-8", newline="\n") as stream:
            import json

            json.dump(result, stream, indent=2)
            stream.write("\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true", required=True)
    parser.parse_args()
    result = preflight()
    print(result["status"], flush=True)
    raise SystemExit(int(not result["status"].startswith("PASS_")))
