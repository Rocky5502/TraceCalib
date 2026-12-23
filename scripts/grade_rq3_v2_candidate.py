"""Grade a patch offline with pinned V2 assets in a pristine disposable container."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path

from preflight_rq3_pro_v2_checkpoint import BASE, IMAGE, docker, start_isolated
from preflight_rq3_pro_v2_verifier import ASSETS, parse_required

VERIFIER_FILES = tuple(name for name in ASSETS if name.startswith("tests/"))
CONTROL_SCOPE = Path("artifacts/protocol_amendments/rq3-swebench-pro-v2-scope-approved.json")
CONTROL_ASSETS = Path("artifacts/audits/rq3_pro_v2_verifier_preflight_20261203.json")
CONTROL_PAIR = Path("artifacts/audits/rq3_pro_v2_structured_live_pair_v1.json")
CONTROL_ROOT = Path("artifacts/private/rq3_v2/structured_live_pair_v1")
RECEIPT = Path("artifacts/audits/rq3_v2_candidate_grader_control.json")
STATUSES = {"PASSED", "FAILED", "ERROR", "SKIPPED"}
DOCKER_INPUTS = (
    Path("scripts/grade_rq3_v2_candidate.py"),
    Path("scripts/preflight_rq3_pro_v2_checkpoint.py"),
    Path("scripts/preflight_rq3_pro_v2_verifier.py"),
)


def digest(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def validate_verdict(config: dict, output: dict, reward: str, log: str) -> dict:
    required = parse_required(config, "fail_to_pass") | parse_required(config, "pass_to_pass")
    if not required or reward not in {"0", "1"}:
        raise ValueError("Verifier record lacks a supported reward or required test list")
    status_by_name = {}
    for row in output["tests"]:
        name, status = row["name"], row["status"]
        if not isinstance(name, str) or not name or status not in STATUSES:
            raise ValueError("Verifier record contains a malformed test row")
        if name in status_by_name and status_by_name[name] != status:
            raise ValueError("Verifier record contains conflicting statuses for one test")
        status_by_name[name] = status
    if not required <= status_by_name.keys():
        raise ValueError("Incomplete required-test census must be reconciled before scoring")
    passed = sum(status_by_name[name] == "PASSED" for name in required)
    resolved = passed == len(required)
    verdicts = re.findall(r"^RESULT: (PASSED|FAILED)\s*$", log, flags=re.MULTILINE)
    if bool(int(reward)) != resolved or verdicts != ["PASSED" if resolved else "FAILED"]:
        raise ValueError("Verifier verdict, required test statuses, and reward disagree")
    return {
        "resolved": resolved,
        "reward": int(reward),
        "parsed_tests": len(status_by_name),
        "required_tests": len(required),
        "required_tests_passed": passed,
    }


def grade_candidate(
    task: dict,
    assets: Path,
    asset_hashes: dict[str, str],
    patch_file: Path,
    patch_sha256: str,
    evidence: Path,
) -> dict:
    """Return a verified reward or retain an unscored attempt for reconciliation."""
    image, base = task["image"], task["base_commit"]
    if not re.fullmatch(IMAGE, image) or not re.fullmatch(r"[0-9a-f]{40}", base):
        raise ValueError("Expected the pinned V2 image digest and pristine base commit")
    patch = patch_file.read_bytes()
    if digest(patch) != patch_sha256:
        raise ValueError("Candidate patch differs from its offline submission receipt")
    files = {name: (assets / name).read_bytes() for name in VERIFIER_FILES}
    if any(digest(body) != asset_hashes[name] for name, body in files.items()):
        raise ValueError("Verifier files differ from their offline receipt")
    evidence.mkdir(parents=True, exist_ok=False)
    config = json.loads(files["tests/config.json"])
    (evidence / "tests").mkdir()
    for name, body in files.items():
        (evidence / name).write_bytes(body)
    (evidence / "candidate.diff").write_bytes(patch)

    with ExitStack() as stack:
        cid = start_isolated(stack, image)
        state = docker("exec", cid, "/bin/bash", "-c", BASE).splitlines()
        if state not in (["/app", base], ["/testbed", base]):
            raise RuntimeError("Verifier checkout differs from the pristine task base")
        docker("exec", cid, "mkdir", "-p", "/logs/verifier")
        if patch.strip():
            docker("cp", str((evidence / "candidate.diff").resolve()), f"{cid}:/tmp/candidate.diff")
            docker("exec", "-w", state[0], cid, "git", "apply", "/tmp/candidate.diff")
        docker("cp", str((evidence / "tests").resolve()), f"{cid}:/tests")
        try:
            docker(
                "exec", cid, "/bin/bash", "-c",
                "/bin/bash /tests/test.sh >/tmp/tracecalib-verifier.log 2>&1; "
                "test -s /logs/verifier/output.json && test -s /logs/verifier/reward.txt",
                timeout=300,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            log = docker("exec", cid, "cat", "/tmp/tracecalib-verifier.log", check=False)
            (evidence / "verifier.log").write_text(log, encoding="utf-8")
            raise RuntimeError("Unscored verifier attempt: required output was incomplete") from exc
        paths = {
            "verifier.log": "/tmp/tracecalib-verifier.log",
            "output.json": "/logs/verifier/output.json",
            "reward.txt": "/logs/verifier/reward.txt",
        }
        raw = {name: docker("exec", cid, "cat", path) for name, path in paths.items()}
        for name, content in raw.items():
            (evidence / name).write_text(content + "\n", encoding="utf-8", newline="\n")

    verdict = validate_verdict(
        config, json.loads(raw["output.json"]), raw["reward.txt"], raw["verifier.log"],
    )
    return verdict | {
        "instance_id": task["instance_id"], "image": image, "base_commit": base,
        "candidate_sha256": patch_sha256,
        "offline_artifact_sha256": {name: digest((evidence / name).read_bytes()) for name in paths},
    }


def verify_excluded_control() -> dict:
    scope, pinned_assets, pair = (
        json.loads(path.read_bytes()) for path in (CONTROL_SCOPE, CONTROL_ASSETS, CONTROL_PAIR)
    )
    task = scope["feasibility_fixture"]
    if (
        not task["exclude_from_study_cohort"]
        or task["instance_id"] != pinned_assets["instance_id"]
        or task["image"] != pinned_assets["image"]
        or scope["harness_revision"] != pinned_assets["harness_revision"]
    ):
        raise ValueError("Offline control must be the same excluded task and verifier")
    previous = next(row for row in pair["arms"] if row["arm"] == "left")
    result = grade_candidate(
        task, CONTROL_ROOT / "verifier", pinned_assets["verifier_asset_sha256"],
        CONTROL_ROOT / "left.diff", previous["patch_sha256"],
        CONTROL_ROOT.parent / "offline_candidate_grader_control",
    )
    if any(result[key] != previous["verifier"][key] for key in ("reward", "parsed_tests")):
        raise ValueError("Excluded control differs from the accepted paired feasibility verdict")
    return result | {
        "status": "PASS_OFFLINE_CANDIDATE_GRADER_EXCLUDED_CONTROL",
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "study_cells": 0,
        "model_calls": 0,
        "input_sha256": {path.as_posix(): digest(path.read_bytes()) for path in (
            CONTROL_SCOPE, CONTROL_ASSETS, CONTROL_PAIR, *DOCKER_INPUTS,
        )},
    }


if __name__ == "__main__":
    if RECEIPT.exists():
        raise SystemExit("Excluded control receipt already exists")
    receipt = verify_excluded_control()
    with RECEIPT.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(receipt, indent=2) + "\n")
    print(receipt["status"])
